"""Data+recipe sweep: 4 LoRA fine-tunes in parallel on 4 Modal A10Gs, eval all, keep the winner.
Usage: uv run python sweep.py   (needs `modal deploy train.py` first)"""
import json, random, time, urllib.request, urllib.error
from pathlib import Path
import modal
import data, evals

SD, BASE, USD_HR = Path("data/sweep"), "qwen2.5-1.5b", 0.99
RECIPES = {  # name: (data variant, kwargs)
    "A": ("A", {}), "B": ("B", {}), "C": ("B", {"r": 32, "alpha": 64}), "D": ("B", {"lr": 1e-4, "epochs": 2})}
DESC = {"A": "baseline data, r16 lr2e-4", "B": "1/3 hard negatives, r16 lr2e-4",
        "C": "1/3 hard negatives, r32/a64 lr2e-4", "D": "1/3 hard negatives, r16 lr1e-4 2 epochs"}

def hard_train_rows():
    """not_mentioned hypotheses paired with evidence window of a different hypothesis, TRAIN+DEV docs only."""
    out = {}; rng = random.Random(5)
    for split in ("train", "dev"):
        d = json.load(open(f"{data.RAW}/contract-nli/{split}.json"))
        for doc in d["documents"]:
            t, sp = doc["text"], doc["spans"]; ann = doc["annotation_sets"][0]["annotations"]
            ev = [a for a in ann.values() if a["spans"]]
            for k, a in ann.items():
                if a["choice"] != "NotMentioned" or not ev: continue
                o = rng.choice(ev); s = max(0, sp[min(o["spans"])][0] - 400); e = min(len(t), sp[max(o["spans"])][1] + 400, s + 1500)
                out[f"{doc['id']}_{k}"] = t[s:e].strip()
    return out

def build_data():
    SD.mkdir(parents=True, exist_ok=True)
    A = [json.loads(l) for l in open("data/train.jsonl")][:2000]
    hard = hard_train_rows(); rng = random.Random(6)
    nm = [i for i, r in enumerate(A) if r["label"] == "not_mentioned" and r["id"] in hard]
    pick = set(rng.sample(nm, len(nm) // 3))
    B = [{**r, "premise": hard[r["id"]]} if i in pick else r for i, r in enumerate(A)]
    for n, rs in (("A", A), ("B", B)): data.write(SD / f"{n}.jsonl", rs)
    print("hard rows in B:", len(pick)); return {"A": A, "B": B}

def train_all(D):
    f = modal.Function.from_name("autotune-train", "train"); t0 = time.time(); calls = {}
    for k, (dv, kw) in RECIPES.items():
        calls[k] = f.spawn(BASE, D[dv], 0, f"{BASE}-sweep-{k}", **kw)
    res = {}
    for k, c in calls.items():
        try: res[k] = c.get()
        except Exception as e: res[k] = {"error": str(e)[:300]}; print("FAILED", k, e)
    return res, round((time.time() - t0) / 60, 2)

def req(url, body=None):
    r = urllib.request.Request(url, json.dumps(body).encode() if body else None, {"content-type": "application/json"})
    return urllib.request.urlopen(r, timeout=300)

def load(root, name):
    for i in range(12):
        try: req(f"{root}/v1/models"); break
        except Exception: time.sleep(10)
    for i in range(10):
        try: req(f"{root}/v1/load_lora_adapter", {"lora_name": name, "lora_path": f"/adapters/{name}"}); return
        except urllib.error.HTTPError as e:
            if "already" in e.read().decode(errors="ignore").lower(): return
            time.sleep(10)
        except Exception: time.sleep(10)
    raise RuntimeError(f"could not load {name}")

def score(base, name, rows):
    from concurrent.futures import ThreadPoolExecutor
    def one(r):
        for i in range(4):
            try: return evals.ask_qwen(r, base, name)
            except Exception:
                time.sleep(10)
    with ThreadPoolExecutor(16) as ex: p = list(ex.map(one, rows))
    return sum(a == r["label"] for a, r in zip(p, rows)) / len(rows)

def main():
    D = build_data() if not (SD / "res.json").exists() else None
    if D:
        res, wall = train_all(D); (SD / "res.json").write_text(json.dumps({"res": res, "wall": wall}))
    s = json.loads((SD / "res.json").read_text()); res, wall = s["res"], s["wall"]
    time.sleep(30)
    base = json.load(open("runs/endpoints.json"))[BASE]; root = base.rstrip("/").removesuffix("/v1")
    main_, _, hard, _ = evals.build(); out = {}
    for k, r in res.items():
        if "error" in r: continue
        try:
            load(root, r["name"]); out[k] = (score(base, r["name"], main_), score(base, r["name"], hard)); print(k, out[k], flush=True)
        except Exception as e: res[k] = {"error": f"eval: {e}"}
    ref = json.load(open("runs/evals/summary.json")); a0 = (ref["models"]["qwen1.5b-lora"]["acc"], ref["shortcut_control"]["qwen1.5b-lora"]["hard_nm_acc"])
    rows = [{"config": "A0 (morning run)", "metric": a0[0], "note": f"hard look-alike acc {a0[1]:.3f}; baseline data, r16 lr2e-4 (qwen2.5-1.5b-lora-2000)"}]
    cost = {}
    for k, (m, h) in out.items():
        cost[k] = res[k]["minutes"] * USD_HR / 60
        rows.append({"config": f"{k}: {DESC[k]}", "metric": m, "note": f"hard look-alike acc {h:.3f}; {res[k]['minutes']} min, ${cost[k]:.3f}; final_loss {res[k]['final_loss']}"})
    for k, r in res.items():
        if "error" in r: rows.append({"config": f"{k}: {DESC[k]}", "metric": None, "note": "FAILED: " + r["error"]})
    ok = {k: v for k, v in out.items() if v[1] >= .85}
    win = max(ok, key=lambda k: ok[k][0]) if ok else max(out, key=lambda k: sum(out[k]) / 2)
    why = (f"Best held-out accuracy {out[win][0]:.3f} with hard-set accuracy {out[win][1]:.3f} (>=0.85 gate)." if ok else
           f"No run reached 0.85 on hard set; best average ({sum(out[win])/2:.3f}).")
    sum_min = sum(r["minutes"] for r in res.values() if "minutes" in r)
    task = {"task_id": "sweep", "title": "Data + recipe sweep", "user": "ML lead with a GPU budget",
            "pdf_brief": "Inspired by Adaption Labs: co-optimise data and recipe; run 4 fine-tunes in parallel on 4 GPUs",
            "metric_name": "held-out accuracy (500) / hard look-alike accuracy (150)", "dataset": "ContractNLI (Stanford), public", "n": 500,
            "rows": rows, "chosen": f"{win}: {DESC[win]}", "chosen_reason": why,
            "parallel": {"gpus": 4, "wall_clock_min": wall, "sum_gpu_min": round(sum_min, 2)},
            "notes": [f"4 runs in {wall} min on 4 GPUs (sequential would be ~{sum_min:.1f} min).",
                      f"Total GPU cost ${sum_min * USD_HR / 60:.3f} (A10G $0.99/hr x sum of per-run minutes).",
                      "Hard negatives in B/C/D built from train+dev docs only; hard eval set from test docs."]}
    Path("runs/tasks/sweep.json").write_text(json.dumps(task, indent=1)); print(json.dumps(task, indent=1))

if __name__ == "__main__":
    main()
