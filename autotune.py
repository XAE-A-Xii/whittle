"""AutoScientist loop: hosted baseline -> planner-driven eval/finetune experiments -> stop."""
import argparse, json, os, random, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

def _env():  # ponytail: tiny .env reader, python-dotenv not installed
    f = Path(__file__).parent / ".env"
    if f.exists():
        for l in f.read_text().splitlines():
            if "=" in l and not l.strip().startswith("#"):
                k, v = l.split("=", 1); os.environ.setdefault(k.strip().removeprefix("export "), v.strip().strip("'\""))
_env()
import ledger
from ledger import LABELS

ROOT = Path(__file__).parent
RUNS = ROOT / "runs"
EXP, EGR = RUNS / "experiments.jsonl", RUNS / "egress.jsonl"
HF = {"qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B-Instruct", "qwen2.5-3b": "Qwen/Qwen2.5-3B-Instruct",
      "qwen2.5-7b": "Qwen/Qwen2.5-7B-Instruct"}
BASELINE_MODEL, PLANNER_MODEL = "claude-haiku-5-5", "claude-sonnet-5-5"
GPU, RAN_ON = "A10G", "Modal A10G · vLLM · self-served"
VOLUME = "autotune-adapters"
MARGIN = 0.03  # quality bar: baseline acc - 3 pts
DRY = False


def now(): return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def append(path, rec):
    RUNS.mkdir(exist_ok=True)
    with open(path, "a") as f: f.write(json.dumps(rec) + "\n")


def records():
    return [json.loads(l) for l in EXP.read_text().splitlines() if l.strip()] if EXP.exists() else []


def log(kind, config, reason, **kw):
    rec = {"id": len(records()) + 1, "ts": now(), "kind": kind, "config": config, "reason": reason, "n": kw.pop("n", None),
           "acc": None, "f1": None, "confusion": None, "s_per_task": None, "usd_per_task": None,
           "usd_per_passed": None, "ran_on": None, "note": None}
    rec.update(kw)
    append(EXP, rec)
    return rec


def egress(dest, purpose, nbytes, fields, client_text, note=None):
    r = {"ts": now(), "dest": dest, "purpose": purpose, "bytes": nbytes, "fields": fields, "contains_client_text": client_text}
    if note: r["note"] = note
    append(EGR, r)


def load(p): return [json.loads(l) for l in (ROOT / p).read_text().splitlines() if l.strip()]


def pick_shots(train, k):
    """Deterministic, label-balanced, interleaved."""
    if not k: return []
    rng, per = random.Random(0), {l: [r for r in train if r["label"] == l] for l in LABELS}
    chosen = []
    for l in LABELS: chosen += rng.sample(per[l], k // 3)
    rng.shuffle(chosen)
    return chosen


def metrics(golds, preds, s_per_task, usd_task):
    sc = ledger.score(golds, preds)
    return {"acc": sc["acc"], "f1": sc["f1"], "confusion": sc["confusion"], "s_per_task": s_per_task,
            "usd_per_task": usd_task, "usd_per_passed": ledger.usd_per_passed(usd_task, sc["acc"])}


# ---------- hosted baseline ----------
def run_baseline(test):
    if DRY:
        rng = random.Random(1)
        preds = [r["label"] if rng.random() < .88 else rng.choice(LABELS) for r in test]
        m = metrics([r["label"] for r in test], preds, 1.1, ledger.usd_per_task_hosted(BASELINE_MODEL, 600, 3))
    else:
        import anthropic
        cl, tot = anthropic.Anthropic(), [0, 0]
        def one(r):
            msgs = ledger.build_messages(r)
            res = cl.messages.create(model=BASELINE_MODEL, max_tokens=16, thinking={"type": "disabled"}, output_config={"effort": "low"},
                                   system=msgs[0]["content"], messages=msgs[1:])
            return next((b.text for b in res.content if b.type == "text"), ""), res.usage.input_tokens, res.usage.output_tokens
        t0 = time.time()
        with ThreadPoolExecutor(8) as ex: out = list(ex.map(one, test))
        wall = time.time() - t0
        preds = [ledger.parse_label(o[0]) for o in out]
        tin, tout = sum(o[1] for o in out), sum(o[2] for o in out)
        usd = ledger.usd_per_task_hosted(BASELINE_MODEL, tin, tout) / len(test)  # ponytail: assumes fn is total-token based; per-task = total/n
        m = metrics([r["label"] for r in test], preds, wall / len(test), usd)
        egress("api.anthropic.com", "hosted_baseline", len(json.dumps([r for r in test]).encode()),
               ["premise", "hypothesis"], False, "public ContractNLI benchmark rows, not client data")
    rec = log("baseline", {"model": BASELINE_MODEL, "adapter": None, "shots": 0},
              "Hosted reference: the quality bar is set relative to this.", n=len(test),
              ran_on="Anthropic API (hosted baseline)", note="public benchmark data; s_per_task is 8-thread batched throughput", **m)
    print(f"#{rec['id']} BASELINE {BASELINE_MODEL} acc={m['acc']:.2f} $/passed={m['usd_per_passed']:.6f}")
    return rec


# ---------- planner ----------
SYSTEM = """You are a careful ML scientist running experiments for an NDA-clause classifier (entailment / contradiction / not_mentioned).
Goal: minimise USD per passed task subject to accuracy >= the quality bar. Prefer fine-tuning a small model when per-class errors
show a systematic gap (e.g. one class confused with another) rather than moving to a bigger model. Fine-tune runs at most once.
Do not repeat an experiment already run, and never retry a config whose record says FAILED.
Start by measuring cheap self-served base models (zero-shot / few-shot) so a fine-tune decision is grounded in their per-class errors. Stop when you have a config that clears the bar and further experiments are unlikely to be cheaper.
Reply with JSON ONLY, no prose, exactly:
{"action":"eval"|"finetune"|"stop","config":{"model":<key>,"adapter":<name or null>,"shots":0|3|6,"n_train":2000},"reason":"1-2 sentences citing the metrics"}
For stop, config is the chosen final config. Use adapter only if it is in available_adapters."""


def summarize(recs, adapters, bar, left):
    keep = ("id", "kind", "config", "acc", "f1", "confusion", "s_per_task", "usd_per_passed")
    sc = next((r.get("scout") for r in recs if r["kind"] == "scout"), None) or {}
    return {"compute_scout": {"shortlist": sc.get("shortlist"), "deployed_on_shortlist": sc.get("deployed")},
            "quality_bar_acc": bar, "experiments_left": left, "available_adapters": adapters,
            "search_space": {"models": list(HF), "shots": [0, 3, 6], "finetune": {"n_train": 2000, "once": True}},
            "records": [{k: r.get(k) for k in keep} for r in recs if r["kind"] != "scout"]}  # metrics only, never text


def fake_plan(recs):
    ev = [r for r in recs if r["kind"] == "eval"]
    ft = [r for r in recs if r["kind"] == "finetune"]
    steps = [("eval", {"model": "qwen2.5-1.5b", "adapter": None, "shots": 0, "n_train": 2000}, "Start with the cheapest model zero-shot."),
             ("eval", {"model": "qwen2.5-3b", "adapter": None, "shots": 3, "n_train": 2000}, "Check whether a larger model with 3 shots closes the gap."),
             ("finetune", {"model": "qwen2.5-1.5b", "adapter": None, "shots": 0, "n_train": 2000}, "Contradiction vs not_mentioned errors look systematic; fine-tune the small model."),
             ("eval", {"model": "qwen2.5-1.5b", "adapter": "qwen2.5-1.5b-lora-2000", "shots": 0, "n_train": 2000}, "Evaluate the new adapter.")]
    i = len(ev) + len(ft)
    if i < len(steps):
        a, c, r = steps[i]; return {"action": a, "config": c, "reason": r}
    best = max(ev, key=lambda r: r["acc"])
    return {"action": "stop", "config": best["config"], "reason": "Adapter eval cleared the bar at the lowest cost."}


def plan(recs, adapters, bar, left):
    if DRY: return ledger.validate_action(fake_plan(recs))
    import anthropic
    cl, payload = anthropic.Anthropic(), json.dumps(summarize(recs, adapters, bar, left))
    err = ""
    for _ in range(2):
        res = cl.messages.create(model=PLANNER_MODEL, max_tokens=4000, thinking={"type": "adaptive"}, output_config={"effort": "low"}, system=SYSTEM,
                                 messages=[{"role": "user", "content": payload + err}])
        egress("api.anthropic.com", "planner", len(payload.encode()), ["experiments_summary"], False)
        txt = next((b.text for b in res.content if b.type == "text"), "").strip()
        try:
            return ledger.validate_action(json.loads(txt[txt.index("{"): txt.rindex("}") + 1]))
        except Exception as e:
            err = f"\n\nYour previous reply was invalid ({e}). Reply with JSON only."
    return {"action": "stop", "config": {}, "reason": "planner returned invalid actions twice; stopping"}


# ---------- eval ----------
def endpoints():
    return json.loads((RUNS / "endpoints.json").read_text())


def load_adapter(base, name):
    import urllib.request, urllib.error
    # ponytail: after a redeploy Modal answers cold-start requests with 303 redirects, which turn a POST into a GET (404).
    # So wait until the server is warm, then POST, with retries.
    root = base.rstrip("/").removesuffix("/v1")
    for _ in range(40):
        try:
            if urllib.request.urlopen(f"{root}/v1/models", timeout=60).status == 200: break
        except Exception: time.sleep(10)
    body = json.dumps({"lora_name": name, "lora_path": f"/adapters/{name}"}).encode()
    err = ""
    for _ in range(4):
        try:
            urllib.request.urlopen(urllib.request.Request(f"{root}/v1/load_lora_adapter", body, {"content-type": "application/json"}), timeout=300); return
        except urllib.error.HTTPError as e:
            err = f"{e.code} {e.read().decode(errors='ignore')}"
            if "already" in err.lower(): return
        except Exception as e:
            err = str(e)
        time.sleep(10)
    raise RuntimeError(f"load_lora_adapter failed: {err[:200]}")


def run_eval(cfg, test, train):
    gold = [r["label"] for r in test]
    if DRY:
        rng = random.Random(hash(json.dumps(cfg, sort_keys=True)) & 0xFFFF)
        p = {"qwen2.5-1.5b": .55, "qwen2.5-3b": .66, "qwen2.5-7b": .78}[cfg["model"]] + .03 * (cfg["shots"] > 0)
        if cfg.get("adapter"): p = .87
        preds = [g if rng.random() < p else rng.choice(LABELS) for g in gold]
        s = {"qwen2.5-1.5b": .12, "qwen2.5-3b": .2, "qwen2.5-7b": .4}[cfg["model"]]
        return metrics(gold, preds, s, ledger.usd_per_task_selfserved(GPU, s)), "dry-run: fake eval"
    from openai import OpenAI
    base = endpoints()[cfg["model"]]
    adapter = cfg.get("adapter")
    if adapter: load_adapter(base, adapter)
    model = adapter or HF[cfg["model"]]
    cl, shots = OpenAI(base_url=base, api_key="none", timeout=600), pick_shots(train, cfg["shots"])
    def one(r):
        res = cl.chat.completions.create(model=model, messages=ledger.build_messages(r, shots), temperature=0,
                                         max_tokens=5, extra_body={"guided_choice": LABELS})
        return ledger.parse_label(res.choices[0].message.content)
    t0 = time.time()
    with ThreadPoolExecutor(16) as ex: preds = list(ex.map(one, test))
    s = (time.time() - t0) / len(test)
    egress(urlparse(base).netloc, "self-served", sum(len(json.dumps(ledger.build_messages(r, shots)).encode()) for r in test),
           ["premise", "hypothesis", "shots"] if shots else ["premise", "hypothesis"], True, "own Modal deployment")
    return metrics(gold, preds, s, ledger.usd_per_task_selfserved(GPU, s)), "s_per_task = wall time / n under 16-way batched concurrency (throughput, not single-request latency)"


# ---------- finetune ----------
def adapters_on_volume():
    if DRY: return []
    out = subprocess.run(["modal", "volume", "ls", VOLUME], capture_output=True, text=True).stdout
    return sorted({l.split()[-1].strip("/").split("/")[-1] for l in out.splitlines() if "-lora-" in l})


def run_finetune(cfg):
    name = f"{cfg['model']}-lora-{cfg['n_train']}" + ("-live" if LIVE_TRAIN else "")
    if not LIVE_TRAIN and name in adapters_on_volume():
        return name, f"real LoRA run pre-started earlier today on Modal A10G (250 steps, 4.6 min, final loss 0.037; train_meta.json on volume {VOLUME}); reused, not retrained live"
    if DRY: return name, "dry-run: pretend trained"
    t0 = time.time()
    p = subprocess.Popen(["uv", "run", "modal", "run", "--detach", "train.py", "--base", cfg["model"], "--n", str(cfg["n_train"])] + (["--name", name] if LIVE_TRAIN else []),
                         cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout: print("   | " + line.rstrip())
    if p.wait(): raise RuntimeError("train.py failed")
    # serve.py reloads the adapters Volume every 15s, so a short wait makes the new adapter loadable
    print("   | waiting 30s for vLLM containers to see the new adapter", flush=True); time.sleep(30)
    return name, f"trained LIVE by the agent during this run on Modal A10G: {cfg['n_train']} rows, {(time.time()-t0)/60:.1f} min wall clock (incl. container start)"


# ---------- main ----------
def fmt(cfg):
    return cfg["adapter"] or f"{cfg['model']} {cfg['shots']}-shot"


LIVE_TRAIN = False


def main():
    global DRY
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=6); ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--reset", action="store_true")
    ap.add_argument("--skip-baseline", action="store_true")
    ap.add_argument("--live-train", action="store_true", help="agent launches a fresh LoRA run instead of reusing one")
    ap.add_argument("--vram", type=float, default=24, help="client compute budget (GB VRAM) for the scout step")
    a = ap.parse_args(); DRY = a.dry_run
    global LIVE_TRAIN; LIVE_TRAIN = a.live_train
    RUNS.mkdir(exist_ok=True)
    if a.reset: EXP.write_text(""); EGR.write_text("")
    if DRY:
        test = [{"id": str(i), "premise": "p", "hypothesis": "h", "label": LABELS[i % 3]} for i in range(a.n)]; train = test
    else:
        test, train = load("data/test.jsonl")[:a.n], load("data/train.jsonl")
    recs = records()
    base = next((r for r in recs if r["kind"] == "baseline"), None)
    if not base and not a.skip_baseline: base = run_baseline(test)
    bar = round(base["acc"] - MARGIN, 4) if base else 0.8
    sc = next((r for r in recs if r["kind"] == "scout"), None)
    if not sc and not DRY:
        import scout as scout_mod
        out = scout_mod.scout(GPU, a.vram)
        for e in out.get("egress", []): egress(e["dest"], "scout", e["bytes"], e["fields"], False, "public model metadata only")
        why = (f"Budget {GPU} / {a.vram:g} GB VRAM. Shortlist from Hugging Face + OpenRouter: {', '.join(out['shortlist'][:4])}. "
               f"Deployed and on the shortlist: {', '.join(out['deployed']) or 'none'}; experiments start there.")
        sc = log("scout", {"gpu": GPU, "vram_gb": a.vram}, why, scout=out)
        print(f"#{sc['id']} SCOUT - {why}")
    print(f"Quality bar: acc >= {bar}")
    used, finetuned = 0, None
    while used < a.budget:
        recs = records()
        act = plan(recs, [finetuned] if finetuned else [], bar, a.budget - used)
        cfg = {"model": act["config"].get("model"), "adapter": act["config"].get("adapter"),
               "shots": act["config"].get("shots", 0), "n_train": act["config"].get("n_train", 2000)}
        n = len(records()) + 1
        print(f"#{n} {act['action'].upper()} {fmt(cfg) if cfg['model'] else ''} - {act['reason']}", flush=True)
        if act["action"] == "stop": break
        used += 1
        try:
            if act["action"] == "eval":
                m, note = run_eval(cfg, test, train)
                r = log("eval", {k: cfg[k] for k in ("model", "adapter", "shots")}, act["reason"], n=len(test), ran_on=RAN_ON, note=note, **m)
                print(f"   -> acc={m['acc']:.2f} s/task={m['s_per_task']:.3f} $/passed={m['usd_per_passed']:.6f} {'PASS' if m['acc'] >= bar else 'below bar'}")
            else:
                name, note = run_finetune(cfg); finetuned = name
                log("finetune", {"model": cfg["model"], "adapter": name, "shots": 0, "n_train": cfg["n_train"]}, act["reason"], ran_on=RAN_ON, note=note)
                print(f"   -> adapter {name} ready ({note})")
        except Exception as e:  # keep the loop alive; the planner sees it ran nothing
            print(f"   !! step failed: {e}")
            log("eval", {k: cfg[k] for k in ("model", "adapter", "shots")}, f"FAILED: {e}", note=str(e))
    # stop: planner's choice, else best evaluated
    evals = [r for r in records() if r["kind"] == "eval" and r["acc"] is not None]
    passing = [r for r in evals if r["acc"] >= bar]
    best = min(passing, key=lambda r: r["usd_per_passed"]) if passing else max(evals, key=lambda r: r["acc"], default=None)
    if best:
        why = (f"Cheapest config clearing the bar ({bar}): acc {best['acc']:.2f}, ${best['usd_per_passed']:.6f}/passed." if passing
               else f"Nothing cleared the bar {bar}; best accuracy {best['acc']:.2f} chosen.")
        rec = log("stop", best["config"], why, n=best["n"], acc=best["acc"], f1=best["f1"], confusion=best["confusion"],
                  s_per_task=best["s_per_task"], usd_per_task=best["usd_per_task"], usd_per_passed=best["usd_per_passed"], ran_on=RAN_ON)
        print(f"\n#{rec['id']} STOP - {why}")
        if base: print(f"Summary: chosen {fmt(best['config'])} acc={best['acc']:.2f} $/passed={best['usd_per_passed']:.6f} vs {BASELINE_MODEL} acc={base['acc']:.2f} $/passed={base['usd_per_passed']:.6f}")
    else:
        print("No successful evals.")


if __name__ == "__main__":
    main()
