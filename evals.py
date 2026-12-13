"""Stronger evals: 500-item held-out test, CIs, McNemar, hard-not_mentioned shortcut control, 3500-char robustness.
Usage: python3 evals.py [--selfcheck]. Caches predictions in runs/evals/preds.json. stdlib only."""
import json, math, os, random, sys, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).parent
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
import data, ledger
from ledger import LABELS
OUT = ROOT / "runs/evals"; PREDS = OUT / "preds.json"
ADAPTER, HF7 = "qwen2.5-1.5b-lora-2000", "Qwen/Qwen2.5-7B-Instruct"
MODELS = {"haiku": None, "qwen1.5b-base": ("qwen2.5-1.5b", "Qwen/Qwen2.5-1.5B-Instruct"),
          "qwen1.5b-lora": ("qwen2.5-1.5b", ADAPTER), "qwen7b-base": ("qwen2.5-7b", HF7)}

# ---------- stats ----------
def wilson(k, n, z=1.96):
    if not n: return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); w = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - w) / d, (c + w) / d)

def boot(golds, preds, B=2000, seed=0):
    """percentile bootstrap over items: CI for acc and per-class F1"""
    rng, n = random.Random(seed), len(golds); accs, f1s = [], {l: [] for l in LABELS}
    for _ in range(B):
        ix = [rng.randrange(n) for _ in range(n)]
        s = ledger.score([golds[i] for i in ix], [preds[i] for i in ix]); accs.append(s["acc"])
        for l in LABELS: f1s[l].append(s["f1"][l])
    q = lambda v: (sorted(v)[int(.025 * B)], sorted(v)[int(.975 * B) - 1])
    return q(accs), {l: q(f1s[l]) for l in LABELS}

def mcnemar(a_ok, b_ok):
    """exact two-sided McNemar on discordant pairs. a_ok/b_ok: lists of bool correctness."""
    b = sum(x and not y for x, y in zip(a_ok, b_ok)); c = sum(y and not x for x, y in zip(a_ok, b_ok)); n = b + c
    if not n: return {"a_only": b, "b_only": c, "p": 1.0}
    k = min(b, c); p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"a_only": b, "b_only": c, "p": p}

def summarize(golds, preds):
    s = ledger.score(golds, preds); n = len(golds); k = round(s["acc"] * n)
    (alo, ahi), fci = boot(golds, preds)
    return {"acc": s["acc"], "acc_ci95": [alo, ahi], "acc_wilson95": list(wilson(k, n)), "f1": s["f1"],
            "f1_ci95": {l: list(v) for l, v in fci.items()}, "macro_f1": sum(s["f1"].values()) / 3, "n": n, "unparsed": sum(p is None for p in preds)}

# ---------- data ----------
def split_rows(ctx, maxc, seed=1):
    data.CTX, data.MAXC = ctx, maxc
    return list(data.rows("test", random.Random(seed)))

def hard_nm(ctx=400, maxc=1500, seed=2):
    """not_mentioned rows whose premise is centred on evidence for a DIFFERENT hypothesis in the same doc.
    returns [(hard_row, random_window_row)] sharing id/hypothesis, so comparison is paired."""
    d = json.load(open(f"{data.RAW}/contract-nli/test.json")); rng = random.Random(seed); out = []
    rand = {r["id"]: r for r in split_rows(ctx, maxc)}
    for doc in d["documents"]:
        t, sp = doc["text"], doc["spans"]; ann = doc["annotation_sets"][0]["annotations"]
        ev = [(k, a) for k, a in ann.items() if a["spans"]]
        for k, a in ann.items():
            if a["choice"] != "NotMentioned" or not ev: continue
            _, o = rng.choice(ev)
            s = max(0, sp[min(o["spans"])][0] - ctx); e = min(len(t), sp[max(o["spans"])][1] + ctx, s + maxc)
            rid = f"{doc['id']}_{k}"
            out.append(({"id": rid, "premise": t[s:e].strip(), "hypothesis": d["labels"][k]["hypothesis"], "label": "not_mentioned"}, rand[rid]))
    return out

def build():
    dev = {json.loads(l)["id"] for l in open("data/test.jsonl")}
    pool = [r for r in split_rows(data.CTX, data.MAXC) if r["id"] not in dev]
    main = data.balance(pool, 167, random.Random(3))[:500]
    long_ = {r["id"]: r for r in split_rows(1500, 3500) if r["id"] in {m["id"] for m in main}}
    long_rows = [long_[m["id"]] for m in main]
    hard = hard_nm(); rng = random.Random(4); rng.shuffle(hard); hard = hard[:150]
    return main, long_rows, [h for h, _ in hard], [r for _, r in hard]

# ---------- inference ----------
def post(url, body, headers, tries=6):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, json.dumps(body).encode(), {"content-type": "application/json", **headers})
            return json.load(urllib.request.urlopen(req, timeout=300))
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="ignore")
            if e.code in (429, 500, 502, 503, 529) and i < tries - 1: time.sleep(2 ** i); continue
            raise RuntimeError(f"{e.code} {msg[:200]}")
        except Exception:
            if i == tries - 1: raise
            time.sleep(2 ** i)

def env_key():
    for l in (ROOT / ".env").read_text().splitlines():
        if l.strip().startswith(("ANTHROPIC_API_KEY=", "export ANTHROPIC_API_KEY=")): return l.split("=", 1)[1].strip().strip("'\"")

def ask_haiku(r, key):
    m = ledger.build_messages(r)
    body = {"model": "claude-haiku-5-5", "max_tokens": 16, "thinking": {"type": "disabled"}, "system": m[0]["content"], "messages": m[1:]}
    h = {"x-api-key": key, "anthropic-version": "2023-06-01"}
    res = post("https://api.anthropic.com/v1/messages", body, h)
    return ledger.parse_label(next((b["text"] for b in res["content"] if b["type"] == "text"), "")), res["usage"]["input_tokens"], res["usage"]["output_tokens"]

def load_adapter(base):
    root = base.rstrip("/").removesuffix("/v1"); body = json.dumps({"lora_name": ADAPTER, "lora_path": f"/adapters/{ADAPTER}"}).encode()
    for u in (f"{root}/v1/load_lora_adapter", f"{root}/load_lora_adapter"):
        try: urllib.request.urlopen(urllib.request.Request(u, body, {"content-type": "application/json"}), timeout=300); return
        except urllib.error.HTTPError as e:
            if "already" in e.read().decode(errors="ignore").lower(): return

def ask_qwen(r, base, model):
    res = post(base.rstrip("/") + "/chat/completions", {"model": model, "messages": ledger.build_messages(r), "temperature": 0,
               "max_tokens": 5, "guided_choice": LABELS}, {"authorization": "Bearer none"})
    return ledger.parse_label(res["choices"][0]["message"]["content"])

def run(name, rows):
    if name == "haiku":
        key = env_key()
        with ThreadPoolExecutor(12) as ex: out = list(ex.map(lambda r: ask_haiku(r, key), rows))
        return [o[0] for o in out], (sum(o[1] for o in out), sum(o[2] for o in out))
    ep, model = MODELS[name]; base = json.load(open("runs/endpoints.json"))[ep]
    if model == ADAPTER: load_adapter(base)
    def one(r):
        for i in range(4):  # redeploy window: re-load adapter on 404 / cold start, then retry
            try: return ask_qwen(r, base, model)
            except Exception as e:
                if "404" in str(e) and model == ADAPTER: load_adapter(base)
                if i == 3: print("ERR", name, str(e)[:120]); return None
                time.sleep(15)
    with ThreadPoolExecutor(16) as ex: return list(ex.map(one, rows)), None

def cached(sets, names):
    P = json.loads(PREDS.read_text()) if PREDS.exists() else {}
    for sname, rows in sets.items():
        for n in names:
            k = f"{n}|{sname}"
            if k in P: continue
            t0 = time.time(); p, tok = run(n, rows)
            if sum(x is None for x in p) > .02 * len(p): print("TOO MANY FAILURES, not cached:", k); continue
            P[k] = {"preds": p, "tokens": tok, "s": time.time() - t0}
            PREDS.write_text(json.dumps(P)); print(k, round(time.time() - t0), "s", flush=True)
    return P

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    main_, long_, hard, hard_rand = build()
    from collections import Counter
    print("main", len(main_), Counter(r["label"] for r in main_), "hard", len(hard))
    sets = {"main": main_, "long3500": long_, "hard_nm": hard, "hard_nm_randwin": hard_rand}
    names = list(MODELS); P = cached(sets, names)
    assert all(f"{n}|{s}" in P for n in names for s in sets), "missing preds; rerun evals.py"

    g = {s: [r["label"] for r in rows] for s, rows in sets.items()}
    models = {n: summarize(g["main"], P[f"{n}|main"]["preds"]) for n in names}
    ok = {n: [a == b for a, b in zip(g["main"], P[f"{n}|main"]["preds"])] for n in names}
    mc = {f"lora_vs_{o}": mcnemar(ok["qwen1.5b-lora"], ok[o]) for o in ("haiku", "qwen1.5b-base", "qwen7b-base")}
    acc = lambda s, n: sum(a == b for a, b in zip(g[s], P[f"{n}|{s}"]["preds"])) / len(g[s])
    sc = {n: {"hard_nm_acc": acc("hard_nm", n), "same_items_random_window_acc": acc("hard_nm_randwin", n),
              "hard_nm_wilson95": list(wilson(round(acc("hard_nm", n) * len(hard)), len(hard))), "n": len(hard)} for n in names}
    # per-model: how often hard NM is mislabelled as entailment/contradiction
    for n in names: sc[n]["pred_dist"] = dict(Counter(P[f"{n}|hard_nm"]["preds"]))
    lg = {n: {"acc_3500": acc("long3500", n), "acc_main": models[n]["acc"], "wilson95_3500": list(wilson(round(acc("long3500", n) * 500), 500))} for n in names}
    hk = P["haiku|main"]["tokens"]; cost = {"haiku_usd_main": ledger.usd_per_task_hosted("claude-haiku-5-5", *hk), "haiku_usd_per_task": ledger.usd_per_task_hosted("claude-haiku-5-5", *hk) / 500}
    cost["haiku_usd_per_correct"] = cost["haiku_usd_per_task"] / models["haiku"]["acc"]
    summ = {"models": models, "mcnemar": mc, "shortcut_control": sc, "long_context_3500": lg, "cost": cost,
            "notes": "main = 500 stratified (<=167/class) from official test split, excluding the 100 dev-slice ids; docs disjoint from train+dev pool by split. Wilson and percentile-bootstrap(2000) CIs; McNemar exact two-sided; hard_nm = NM hypothesis paired with evidence window of a different hypothesis in same doc."}
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1))

def selfcheck():
    lo, hi = wilson(93, 100); assert abs(lo - .8628) < .002 and abs(hi - .9666) < .002, (lo, hi)
    assert wilson(0, 0) == (0.0, 0.0)
    assert mcnemar([1] * 10 + [0] * 0, [0] * 10)["p"] == 2 / 1024 and mcnemar([1, 0], [1, 0])["p"] == 1.0
    g = ["entailment", "contradiction", "not_mentioned"] * 10
    (lo, hi), f = boot(g, g, B=50); assert lo == hi == 1.0
    s = summarize(g, g); assert s["acc"] == 1 and s["n"] == 30
    print("selfcheck ok")

if __name__ == "__main__":
    selfcheck() if "--selfcheck" in sys.argv else main()
