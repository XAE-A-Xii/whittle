"""Workflow 1: intake to record. CORD v2 receipts -> validated JSON -> human approval -> record.
OCR skipped: input text = ground_truth valid_line words (Docling would replace it).
Usage: uv run python intake.py --n 50 --auto-approve-valid | --approve"""
import argparse, json, os, random, re, sys, time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse


def _env():
    f = Path(__file__).parent / ".env"
    if f.exists():
        for l in f.read_text().splitlines():
            if "=" in l and not l.strip().startswith("#"):
                k, v = l.split("=", 1); os.environ.setdefault(k.strip().removeprefix("export "), v.strip().strip("'\""))
_env()
import ledger

ROOT = Path(__file__).parent
RUNS, CORD = ROOT / "runs", ROOT / "data" / "cord"
OUT, REC, EGR = RUNS / "tasks" / "intake.json", RUNS / "intake_records.jsonl", RUNS / "egress.jsonl"
HF = {"qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B-Instruct", "qwen2.5-7b": "Qwen/Qwen2.5-7B-Instruct"}
HOSTED, GPU, RAN_ON, MARGIN = "claude-haiku-5-5", "A10G", "Modal A10G · vLLM · self-served", 0.03
FIELDS = ["total", "subtotal", "tax", "n_items"]
SCHEMA = {"type": "object", "properties": {"total": {"type": ["string", "null"]}, "subtotal": {"type": ["string", "null"]},
          "tax": {"type": ["string", "null"]}, "n_items": {"type": "integer"}},
          "required": FIELDS, "additionalProperties": False}
SYSTEM = ("You extract a record from receipt text. Reply with JSON only: "
          '{"total": grand total as printed or null, "subtotal": subtotal before tax as printed or null, '
          '"tax": tax amount as printed or null, "n_items": number of distinct line items purchased (integer)}. '
          'Amounts must be JSON strings copied exactly as printed (e.g. "23,000"), never numbers.')


def validate(o):  # ponytail: jsonschema not installed; manual check mirrors SCHEMA
    if not isinstance(o, dict) or set(o) != set(FIELDS): return False
    return all(o[k] is None or isinstance(o[k], str) for k in FIELDS[:3]) and isinstance(o["n_items"], int) and not isinstance(o["n_items"], bool)


def norm(x): return None if x is None else (re.sub(r"\D", "", str(x)) or None)


def match(pred, gold):
    return {k: (pred.get(k) == gold[k]) if k == "n_items" else (norm(pred.get(k)) == norm(gold[k])) for k in FIELDS}


def to_example(gt):
    text = "\n".join(" ".join(w["text"] for w in l["words"]) for l in gt["valid_line"])
    p, menu = gt["gt_parse"], gt["gt_parse"].get("menu", [])
    menu = [menu] if isinstance(menu, dict) else menu
    g = lambda s, k: (p.get(s) or {}).get(k)
    return {"text": text, "gold": {"total": g("total", "total_price"), "subtotal": g("sub_total", "subtotal_price"),
            "tax": g("sub_total", "tax_price"), "n_items": len(menu)}}


def load(n):
    from datasets import load_dataset
    def conv(r): return to_example(json.loads(r["ground_truth"]))
    base = "hf://datasets/naver-clova-ix/cord-v2/data/"  # only the two small parquet files, not train
    f = {"test": base + "test-00000-of-00001-9c204eb3f4e11791.parquet", "validation": base + "validation-00000-of-00001-cc3c5779fe22e8ca.parquet"}
    ds = lambda s: load_dataset("parquet", data_files={s: f[s]}, split=s, cache_dir=str(CORD)).remove_columns("image")
    test, val = ds("test"), ds("validation")
    idx = random.Random(0).sample(range(len(test)), n)
    return [conv(test[i]) for i in idx], [conv(val[i]) for i in range(6)]


def msgs(text, shots):
    m = [{"role": "system", "content": SYSTEM}]
    for s in shots:
        m += [{"role": "user", "content": s["text"]}, {"role": "assistant", "content": json.dumps(s["gold"])}]
    return m + [{"role": "user", "content": text}]


def parse(t):
    try: return json.loads(t[t.index("{"): t.rindex("}") + 1])
    except Exception: return None


def egress(dest, purpose, nbytes, ccl, note):
    RUNS.mkdir(exist_ok=True)
    with open(EGR, "a") as f:
        f.write(json.dumps({"ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "dest": dest, "purpose": purpose, "bytes": nbytes,
                            "fields": ["receipt_text"], "contains_client_text": ccl, "note": note, "task": "intake"}) + "\n")


def run_cfg(model, shots_n, data, shots):
    """returns outputs (dict|None per receipt), s_per_task, usd_per_task"""
    from openai import OpenAI
    sh = shots[:shots_n]
    if model == HOSTED:
        import anthropic
        cl = anthropic.Anthropic()
        def one(r):
            res = cl.messages.create(model=model, max_tokens=300, thinking={"type": "disabled"}, system=SYSTEM, messages=msgs(r["text"], sh)[1:])
            return parse(next((b.text for b in res.content if b.type == "text"), "")), res.usage.input_tokens, res.usage.output_tokens
    else:
        base = json.loads((RUNS / "endpoints.json").read_text())[model]
        cl = OpenAI(base_url=base, api_key="none", timeout=900)
        def one(r):
            res = cl.chat.completions.create(model=HF[model], messages=msgs(r["text"], sh), temperature=0, max_tokens=150,
                                             extra_body={"guided_json": SCHEMA})
            return parse(res.choices[0].message.content), 0, 0
    t0 = time.time()
    with ThreadPoolExecutor(16) as ex: res = list(ex.map(one, data))
    s = (time.time() - t0) / len(data)
    nbytes = sum(len(json.dumps(msgs(r["text"], sh)).encode()) for r in data)
    if model == HOSTED:
        usd = ledger.usd_per_task_hosted(model, sum(r[1] for r in res) / len(data), sum(r[2] for r in res) / len(data))
        egress("api.anthropic.com", "hosted_baseline", nbytes, False, "CORD v2 public benchmark receipts, no client text")
    else:
        usd = ledger.usd_per_task_selfserved(GPU, s)
        egress(urlparse(base).netloc, "self-served", nbytes, True, "own Modal deployment")
    return [r[0] for r in res], s, usd


def evaluate(name, model, shots_n, data, shots):
    outs, s, usd = run_cfg(model, shots_n, data, shots)
    ms = [match(o or {}, d["gold"]) for o, d in zip(outs, data)]
    fl = sum(sum(m.values()) / 4 for m in ms) / len(ms)
    ps = sum(all(m.values()) for m in ms) / len(ms)
    return {"config": name, "metric": round(fl, 4), "receipt_pass": round(ps, 4), "valid_json": round(sum(validate(o) for o in outs) / len(outs), 4),
            "s_per_task": round(s, 4), "usd_per_task": usd, "usd_per_passed": ledger.usd_per_passed(usd, ps), "outs": outs}


def approve(outs, data, auto):
    """human approval gate: only approved records are written"""
    recs = []
    for i, (o, d) in enumerate(zip(outs, data)):
        ok = validate(o)
        if auto: a, by = ok, "auto-demo"
        else:
            print(f"\n[{i}] valid={ok}\n  output: {o}\n  gold:   {d['gold']}")
            a, by = ok and input("  approve? [y/N] ").strip().lower() == "y", "human"
        recs.append({"i": i, "output": o, "gold": d["gold"], "approved": a, "approved_by": by if a else None})
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--approve", action="store_true", help="interactive y/n per record")
    ap.add_argument("--auto-approve-valid", action="store_true")
    a = ap.parse_args()
    data, shots = load(a.n)
    sweep = [("qwen2.5-1.5b 0-shot", "qwen2.5-1.5b", 0), ("qwen2.5-7b 0-shot", "qwen2.5-7b", 0), ("qwen2.5-7b 3-shot", "qwen2.5-7b", 3)]
    results = []
    for name, m, k in sweep + [(HOSTED, HOSTED, 0)]:
        print("running", name, flush=True)
        try: results.append(evaluate(name, m, k, data, shots)); print("  ", {x: v for x, v in results[-1].items() if x != "outs"}, flush=True)
        except Exception as e: print("  FAILED", name, repr(e)[:300], flush=True)
    base = next((r for r in results if r["config"] == HOSTED), None)
    selfs = [r for r in results if r["config"] != HOSTED]
    bar = round(base["metric"] - MARGIN, 4) if base else 0.8
    ok = [r for r in selfs if r["metric"] >= bar]
    chosen = min(ok, key=lambda r: r["usd_per_passed"]) if ok else max(selfs, key=lambda r: r["metric"])
    reason = "cheapest self-served config (usd per passed receipt) clearing the bar" if ok else "no self-served config cleared the bar; best field-level score"
    recs = approve(chosen["outs"], data, not a.approve)
    RUNS.mkdir(exist_ok=True); (RUNS / "tasks").mkdir(exist_ok=True)
    with open(REC, "w") as f:  # ponytail: rewritten each run so reruns don't duplicate; append across runs if audit history is needed
        for r in recs:
            if r["approved"]: f.write(json.dumps({**r, "config": chosen["config"], "ts": datetime.now(timezone.utc).isoformat()}) + "\n")
    strip = lambda r: {k: v for k, v in r.items() if k not in ("outs",)}
    rows = [{**strip(r), "ran_on": RAN_ON, "note": f"receipt pass rate {r['receipt_pass']}, schema-valid {r['valid_json']}"} for r in selfs]
    out = {"task_id": "intake", "title": "Intake to record", "user": "claims / AP ops lead",
           "pdf_brief": "Claims or invoices in, validated JSON out, human approval step before anything is written",
           "dataset": "CORD v2 receipts (public, test split, seed 0)", "n": len(data), "metric_name": "field-level exact match",
           "quality_bar": bar, "rows": rows,
           "hosted_baseline": {**strip(base), "ran_on": "Anthropic API (hosted baseline)"} if base else None,
           "chosen": chosen["config"], "chosen_reason": reason, "client_text_to_third_parties_bytes": 0,
           "egress": [{"dest": "<workspace>--autotune-serve-*.modal.run", "purpose": "self-served", "bytes": None, "contains_client_text": True, "note": "own Modal deployment"},
                      {"dest": "api.anthropic.com", "purpose": "hosted_baseline", "bytes": None, "contains_client_text": False, "note": "public CORD benchmark receipts only"}],
           "examples": [{"input_preview": data[r["i"]]["text"][:300], "output": r["output"], "gold": r["gold"], "approved": r["approved"]} for r in recs[:3]],
           "notes": ["OCR skipped: input text is built from CORD ground_truth valid_line words; Docling would replace it.",
                     "Fields: total, subtotal, tax (money normalised to digits only before compare), n_items (menu entries). Field-level = mean of 4 field matches; receipt pass = all 4.",
                     "Few-shot examples come from the validation split (first 3 or 6 receipts), not the test sample.",
                     "Approval gate: --approve is interactive y/n; the demo run used --auto-approve-valid (schema-valid only, approved_by=auto-demo). This is not human review.",
                     "Self-served s_per_task is wall time / n at 16-way concurrency (throughput); first call may include a Modal cold start.",
                     "Hosted baseline cost uses measured token usage at ledger Haiku pricing; hosted calls used public data only."]}
    OUT.write_text(json.dumps(out, indent=2))
    print(f"\n{'config':22}{'field':>8}{'pass':>7}{'valid':>7}{'s/task':>8}{'$/passed':>12}")
    for r in selfs + ([base] if base else []):
        print(f"{r['config']:22}{r['metric']:8.3f}{r['receipt_pass']:7.2f}{r['valid_json']:7.2f}{r['s_per_task']:8.3f}{r['usd_per_passed']:12.7f}")
    print(f"bar={bar}  chosen={chosen['config']}  approved={sum(r['approved'] for r in recs)}/{len(recs)}  -> {OUT}")


if __name__ == "__main__":
    main()
