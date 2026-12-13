"""Modal LoRA fine-tune. Usage: modal run train.py --base qwen2.5-1.5b --n 2000 [--steps N]
Plain transformers+peft loop (no Unsloth/trl: fewer install/API-drift risks); completion-only loss."""
import json, time
from pathlib import Path
import modal

MODELS = {"qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B-Instruct", "qwen2.5-3b": "Qwen/Qwen2.5-3B-Instruct",
          "qwen2.5-7b": "Qwen/Qwen2.5-7B-Instruct"}
SYSTEM = ("You are a contract analyst. Given an NDA excerpt and a hypothesis, answer with exactly one word: "
          "entailment, contradiction, or not_mentioned.")

app = modal.App("autotune-train")
image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch", "transformers>=4.45", "peft>=0.13", "accelerate", "hf_transfer").env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
adapters = modal.Volume.from_name("autotune-adapters", create_if_missing=True)
hf_cache = modal.Volume.from_name("autotune-hf-cache", create_if_missing=True)


@app.function(image=image, gpu="A10G", timeout=40 * 60,
              volumes={"/adapters": adapters, "/root/.cache/huggingface": hf_cache})
def train(base: str, rows: list[dict], steps: int = 0, name: str = "", bs: int = 8, micro: int = 2, max_len: int = 1024,
          r: int = 16, alpha: int = 32, lr: float = 2e-4, epochs: int = 1) -> dict:
    import random, torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model

    t0 = time.time()
    hf_id = MODELS[base]
    tok = AutoTokenizer.from_pretrained(hf_id)
    model = AutoModelForCausalLM.from_pretrained(hf_id, torch_dtype=torch.bfloat16).cuda()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=r, lora_alpha=alpha, lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    for p in model.parameters():  # LoRA weights in fp32 for stable bf16 autocast training
        if p.requires_grad:
            p.data = p.data.float()

    def encode(r):
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"NDA excerpt:\n{r['premise']}\n\nHypothesis: {r['hypothesis']}\n\nAnswer:"}]
        p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        pi = tok(p, add_special_tokens=False).input_ids
        ci = tok(r["label"] + "<|im_end|>", add_special_tokens=False).input_ids
        pi = pi[-(max_len - len(ci)):]  # ponytail: left-truncate premise overflow (rare at <=1500 chars)
        return pi + ci, [-100] * len(pi) + ci

    data = [encode(r) for r in rows]
    random.Random(0).shuffle(data)
    accum = bs // micro
    total = steps or epochs * (len(data) // bs)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, total * 0.05)) * max(0.0, 1 - s / total))
    model.train()
    loss_hist = []
    for step in range(total):
        batch = [data[(step * bs + i) % len(data)] for i in range(bs)]
        step_loss = 0.0
        for m in range(accum):
            chunk = batch[m * micro:(m + 1) * micro]
            L = max(len(x[0]) for x in chunk)
            ids = torch.tensor([x[0] + [tok.pad_token_id] * (L - len(x[0])) for x in chunk]).cuda()
            lab = torch.tensor([x[1] + [-100] * (L - len(x[1])) for x in chunk]).cuda()
            att = torch.tensor([[1] * len(x[0]) + [0] * (L - len(x[0])) for x in chunk]).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=ids, attention_mask=att, labels=lab).loss / accum
            loss.backward()
            step_loss += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad()
        loss_hist.append(step_loss)
        if step % 5 == 0 or step == total - 1:
            print(f"step {step + 1}/{total} loss {step_loss:.4f} elapsed {time.time() - t0:.0f}s", flush=True)

    name = name or f"{base}-lora-{len(rows)}"
    out = Path("/adapters") / name
    model.save_pretrained(str(out))  # adapter_config.json + adapter_model.safetensors
    final = sum(loss_hist[-5:]) / len(loss_hist[-5:])
    meta = {"base": base, "n": len(rows), "steps": total, "minutes": round((time.time() - t0) / 60, 2), "final_loss": round(final, 4), "r": r, "alpha": alpha, "lr": lr, "epochs": epochs}
    (out / "train_meta.json").write_text(json.dumps(meta))
    adapters.commit()
    return {"name": name, **meta}


@app.local_entrypoint()
def main(base: str = "qwen2.5-1.5b", n: int = 2000, steps: int = 0, data: str = "data/train.jsonl", name: str = "", r: int = 16, alpha: int = 32, lr: float = 2e-4, epochs: int = 1):
    rows = [json.loads(l) for l in Path(data).read_text().splitlines() if l.strip()][:n]
    print(f"training {base} on {len(rows)} rows")
    print(train.remote(base, rows, steps, name, r=r, alpha=alpha, lr=lr, epochs=epochs))
