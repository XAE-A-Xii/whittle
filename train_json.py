"""Whittle fine-tune for JSON extraction (intake). Usage: modal run --detach train_json.py --base qwen2.5-3b --shards 2
Rows: {"messages": [system,user], "target": gold JSON}; completion-only loss. Train split only (never the eval test sample)."""
import json, time
from pathlib import Path
import modal

MODELS = {"qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B-Instruct", "qwen2.5-3b": "Qwen/Qwen2.5-3B-Instruct"}
app = modal.App("autotune-train-json")
image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch", "transformers>=4.45", "peft>=0.13", "accelerate", "hf_transfer").env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
adapters = modal.Volume.from_name("autotune-adapters", create_if_missing=True)
hf_cache = modal.Volume.from_name("autotune-hf-cache", create_if_missing=True)


@app.function(image=image, gpu="A10G", timeout=40 * 60, volumes={"/adapters": adapters, "/root/.cache/huggingface": hf_cache})
def train(base: str, rows: list[dict], name: str, epochs: int = 2, bs: int = 8, micro: int = 2, max_len: int = 1024) -> dict:
    import random, torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model
    t0 = time.time()
    hf_id = MODELS[base]
    tok = AutoTokenizer.from_pretrained(hf_id)
    model = AutoModelForCausalLM.from_pretrained(hf_id, torch_dtype=torch.bfloat16).cuda()
    model.gradient_checkpointing_enable(); model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    for p in model.parameters():
        if p.requires_grad: p.data = p.data.float()

    def encode(r):
        pi = tok(tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True), add_special_tokens=False).input_ids
        ci = tok(r["target"] + "<|im_end|>", add_special_tokens=False).input_ids
        pi = pi[-(max_len - len(ci)):]
        return pi + ci, [-100] * len(pi) + ci

    data = [encode(r) for r in rows]
    rng = random.Random(0); order = []
    for _ in range(epochs): e = list(range(len(data))); rng.shuffle(e); order += e
    accum, total = bs // micro, len(order) // bs
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, total * 0.05)) * max(0.0, 1 - s / total))
    model.train(); hist = []
    for step in range(total):
        batch = [data[i] for i in order[step * bs:(step + 1) * bs]]; sl = 0.0
        for m in range(accum):
            ch = batch[m * micro:(m + 1) * micro]; L = max(len(x[0]) for x in ch)
            ids = torch.tensor([x[0] + [tok.pad_token_id] * (L - len(x[0])) for x in ch]).cuda()
            lab = torch.tensor([x[1] + [-100] * (L - len(x[1])) for x in ch]).cuda()
            att = torch.tensor([[1] * len(x[0]) + [0] * (L - len(x[0])) for x in ch]).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=ids, attention_mask=att, labels=lab).loss / accum
            loss.backward(); sl += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); opt.zero_grad(); hist.append(sl)
        if step % 5 == 0 or step == total - 1: print(f"step {step+1}/{total} loss {sl:.4f} {time.time()-t0:.0f}s", flush=True)
    out = Path("/adapters") / name
    model.save_pretrained(str(out))
    meta = {"base": base, "n": len(rows), "epochs": epochs, "steps": total, "minutes": round((time.time() - t0) / 60, 2), "final_loss": round(sum(hist[-5:]) / 5, 4)}
    (out / "train_meta.json").write_text(json.dumps(meta)); adapters.commit()
    return {"name": name, **meta}


def build_rows(shards: int):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    import intake
    fs = ["train-00000-of-00004-b4aaeceff1d90ecb.parquet", "train-00001-of-00004-7dbbe248962764c5.parquet",
          "train-00002-of-00004-688fe1305a55e5cc.parquet", "train-00003-of-00004-2d0cd200555ed7fd.parquet"][:shards]
    rows = []
    for f in fs:
        p = hf_hub_download("naver-clova-ix/cord-v2", "data/" + f, repo_type="dataset", cache_dir=str(intake.CORD))
        for g in pq.read_table(p, columns=["ground_truth"]).column("ground_truth").to_pylist():
            gt = json.loads(g); d = intake.to_example(gt)
            rows.append({"messages": intake.msgs(d["text"], [])[:1] + [{"role": "user", "content": d["text"]}], "target": json.dumps(d["gold"])})
    return rows


@app.local_entrypoint()
def main(base: str = "qwen2.5-3b", shards: int = 2, n: int = 1, epochs: int = 2):
    rows = build_rows(shards)
    name = f"{base}-intake-lora-{n}"
    print(f"training {name} on {len(rows)} train receipts")
    print(train.remote(base, rows, name, epochs))
