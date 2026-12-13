"""Write runs/tasks/contract_triage.json and two_ways.json from the AutoTune run (docs/results is the archived copy)."""
import json, sys
from pathlib import Path

src = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/experiments.jsonl")
recs = [json.loads(l) for l in src.read_text().splitlines() if l.strip()]
base = next(r for r in recs if r["kind"] == "baseline")
stop = next(r for r in recs if r["kind"] == "stop")
evals = [r for r in recs if r["kind"] == "eval" and r.get("acc") is not None]
bar = round(base["acc"] - 0.03, 2)
cfg = lambda c: c.get("adapter") or f'{c["model"]} {c.get("shots", 0)}-shot'
row = lambda r: {"config": cfg(r["config"]), "ran_on": r["ran_on"], "metric": r["acc"], "s_per_task": r["s_per_task"],
                 "usd_per_task": r["usd_per_task"], "usd_per_passed": r["usd_per_passed"], "note": r.get("note")}
hosted = {"config": base["config"]["model"], "metric": base["acc"], "usd_per_task": base["usd_per_task"],
          "usd_per_passed": base["usd_per_passed"], "s_per_task": base["s_per_task"]}
common = {"dataset": "ContractNLI (Stanford), public", "n": base["n"], "quality_bar": bar, "hosted_baseline": hosted,
          "client_text_to_third_parties_bytes": 0, "egress": [], "examples": []}
out = Path("runs/tasks"); out.mkdir(parents=True, exist_ok=True)

(out / "contract_triage.json").write_text(json.dumps({**common,
    "task_id": "contract_triage", "title": "Contract triage", "user": "in-house legal ops lead",
    "pdf_brief": "A local model checks an NDA against a playbook and flags the clauses a lawyer should read",
    "metric_name": "accuracy (entailment / contradiction / not_mentioned)",
    "rows": [row(r) for r in evals], "chosen": cfg(stop["config"]), "chosen_reason": stop["reason"],
    "notes": ["Agent-planned: scout → baselines → fine-tune decision → re-eval → stop (see timeline).",
              "LoRA run pre-started earlier today (4.6 min) and reused live.",
              "not_mentioned excerpts are random windows; possible shortcut."]}, indent=1))

ch = next(r for r in evals if cfg(r["config"]) == cfg(stop["config"]))
k = lambda usd: round(usd * 1000, 4)
(out / "two_ways.json").write_text(json.dumps({**common,
    "task_id": "two_ways", "title": "Same task, two ways", "user": "platform / finance owner deciding where inference runs",
    "pdf_brief": "One workflow on a local and a hosted model: the quality gap, the latency and the cost per 1,000 tasks",
    "metric_name": "accuracy, latency, $ per 1,000 tasks",
    "rows": [row(ch)], "chosen": cfg(ch["config"]),
    "chosen_reason": (f"Quality gap {ch['acc'] - base['acc']:+.2f} (self-served − hosted); "
                      f"{ch['s_per_task']:.3f}s vs {base['s_per_task']:.3f}s per task (batched throughput); "
                      f"${k(ch['usd_per_task'])} vs ${k(base['usd_per_task'])} per 1,000 tasks."),
    "notes": ["Local cost = Modal A10G $0.99/hr × s/task ÷ 3600; hosted = tokens × published Claude Haiku 5.5 price.",
              "Same 100 test examples, same prompt, temperature 0 on both sides.",
              "s/task is batched throughput (16 threads self-served, 8 threads hosted), not single-request latency."]}, indent=1))
print("wrote", *sorted(p.name for p in out.glob("*.json")))
