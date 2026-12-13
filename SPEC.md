# Spec: AutoTune — V1 (hackathon build, submit by 11:30 GMT)

## Objective
An "AutoScientist" agent that finds and **builds** the right self-served model for an enterprise legal task.

- **User:** in-house legal ops lead who needs NDA triage on infrastructure they control.
- **Task:** ContractNLI. Given an NDA passage and a hypothesis ("Receiving party may share info with employees"), label it `entailment` / `contradiction` / `not_mentioned`.
- **Loop:** the agent runs baselines → reads per-class failures → chooses next experiment → **actually fine-tunes a LoRA** → re-evaluates → ships the cheapest model that clears the quality bar.
- **Hero of the demo:** the experiment log, where every step shows *decision → reason → result*.
- **Moat vs OptBench-style pickers:** they choose between hosted models; AutoTune trains the client's own model, and client text never leaves infrastructure we control.

### User stories
1. As the legal ops lead, I set a quality bar (e.g. ≥ hosted-baseline accuracy − 3 pts) and get a recommended model, with the evidence behind it.
2. I can read why the agent chose each experiment.
3. I can see a ledger: accuracy, seconds per task, and cost per *passed* task against Claude.
4. I can see exactly what left our infrastructure.

## Architecture
```
autotune.py (laptop)                      Modal (our deployment, rented GPU)
  planner: Claude via API  ── metrics only ──►  (no client text)
  runner ── eval requests ──────────────────►  serve.py: vLLM + LoRA, OpenAI-compatible
  runner ── finetune job ───────────────────►  train.py: Unsloth LoRA → Modal Volume
  writes runs/experiments.jsonl, runs/egress.jsonl
app.py (Streamlit) reads runs/*.jsonl → log, quality-vs-cost chart, ledger, egress log
```
- **Planner** (hosted Claude is allowed for this; it never sees contract text): receives a JSON summary of past experiments (config, accuracy, per-class F1, confusion matrix, s/task) and returns one action:
  `{"action": "eval"|"finetune"|"stop", "config": {...}, "reason": "..."}`
- **Search space:** base model ∈ {Qwen2.5-1.5B-Instruct, Qwen2.5-3B-Instruct, Qwen2.5-7B-Instruct}, prompt ∈ {zero-shot, k-shot (k=3, 6)}, `finetune(base, n_train)` runs once. The adapter is then a candidate model.
- **Budget:** at most 6 experiments per run, so the demo finishes in minutes.
- **Eval:** fixed 100-example test slice, seed 0, temperature 0, JSON-constrained output (vLLM guided choice). Repeat the winning config 2× to show stability.
- **Hosted baseline:** Claude (Haiku 5.5) on the same 100 examples. These are public dataset examples, which counts as synthetic/non-client data, so the rules allow it.

## Tech Stack
Python 3.11 via `uv`; `modal`, `vllm` (in the Modal image), `unsloth` + `trl` (in the Modal image), `datasets`, `anthropic`, `openai` (client for vLLM), `streamlit`, `pandas`.

## Commands
```
Setup:   uv sync && uv run modal setup
Data:    uv run python data.py            # → data/train.jsonl, data/test.jsonl
Serve:   uv run modal deploy serve.py
Train:   uv run modal run train.py --base qwen2.5-1.5b --n 2000   # pre-run now, ~15 min on A10G
Run:     uv run python autotune.py --budget 6
UI:      uv run streamlit run app.py
Check:   uv run python check.py           # asserts on label parsing + cost formulas
```

## Project Structure
```
data.py        load ContractNLI, truncate premise to the evidence window, write jsonl
serve.py       Modal vLLM app (base models + LoRA adapters from Volume)
train.py       Modal Unsloth LoRA job → Volume "autotune-adapters"
autotune.py    planner + runner loop, writes runs/
ledger.py      cost/latency math (one place)
app.py         Streamlit demo page
check.py       the one runnable check
runs/          experiments.jsonl, egress.jsonl (generated)
docs/ideas/    one-pager
```

## Code Style
Flat scripts, no classes unless needed, stdlib first. One JSON record per experiment:
```python
{"id": 3, "action": "finetune", "config": {"base": "qwen2.5-1.5b", "n_train": 2000},
 "reason": "1.5B confuses contradiction→not_mentioned (F1 0.41); fine-tune on balanced set",
 "acc": 0.84, "f1": {"entailment": .9, "contradiction": .78, "not_mentioned": .83},
 "s_per_task": 0.21, "usd_per_passed": 0.000017, "ran_on": "modal A10G vLLM"}
```

## Ledger (assumptions shown on screen)
- Local/self-served: `usd_per_task = gpu_usd_per_hr × s_per_task ÷ 3600` (Modal's published per-second GPU price; s/task measured under batched concurrency).
- Hosted: `usd_per_task = in_tokens × in_price + out_tokens × out_price` (Anthropic's published prices, token counts from API usage).
- `usd_per_passed = usd_per_task ÷ accuracy`.

## Testing Strategy
`check.py` only: label parser handles messy outputs, ledger math matches a hand-calculated value, and the planner's JSON action validates. The live eval itself is the integration test.

## Boundaries
- **Always:** log every outbound request to `runs/egress.jsonl` (destination, bytes, field names); state assumptions on screen; label anything pre-computed as pre-computed.
- **Ask first:** spending beyond free credits; adding a second task.
- **Never:** send contract text to a hosted API outside the baseline run; fake the wifi-off shot; commit API keys.

## Success Criteria
1. `autotune.py --budget 6` completes end to end live, producing ≥ 4 logged decisions, each with a reason.
2. The fine-tuned adapter beats its own base model by ≥ 10 accuracy points on the 100-example test slice.
3. The ledger shows the chosen model vs Claude: accuracy, s/task, $/passed task, with formulas visible.
4. The egress log shows that only metrics went to the planner.
5. Devpost submitted by 11:30 with title, summary, story (workflow, prototype, how tested), repo and screenshots.

## Out of Scope (Deferred)
- Wifi-off laptop inference (GGUF on M1): only if done by 11:15
- Tasks 2–4 from the brief (intake, redaction, two-ways): harness is task-agnostic, but no time
- Multiple LoRA sweeps / hyperparameter search: one good run beats a half-finished sweep
- Demo video, auth, polished UI

## Open Questions
1. Do you have a Modal account and Anthropic API key on this laptop? (Colab is the training fallback.)
2. Deadline is 11:30 or 12:15? Plan assumes 11:30.
3. Which Devpost track: Client Challenge or "Compute"? Ask Arham.
4. ContractNLI premises are full NDAs (long). V1 truncates to the evidence span ± context so 1.5B fits. OK?
