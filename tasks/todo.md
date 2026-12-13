# AutoTune V1: Tasks

## T0: Contracts and scaffold (me): XS
- Acceptance: `tasks/contracts.md` defines data row, serve API, experiment record, ledger signatures; `uv sync` works; git init.
- Verify: `uv run python -c "import modal, datasets, anthropic, openai, streamlit"`
- Files: `pyproject.toml`, `tasks/contracts.md`, `.gitignore`
- Deps: none

## T1: ContractNLI data (Sonnet): S
- Acceptance: `data/train.jsonl` (≥2000 rows, class-balanced) and `data/test.jsonl` (100 rows, fixed seed, stratified) in contract row format; premise truncated to evidence span ± ~400 chars (≤ ~1500 chars).
- Verify: `uv run python data.py && wc -l data/*.jsonl` plus label counts printed.
- Files: `data.py`
- Deps: T0

## T2: Modal vLLM serving (Sonnet): S
- Acceptance: `modal deploy serve.py` exposes an OpenAI-compatible endpoint serving Qwen2.5-{1.5B,3B,7B}-Instruct; LoRA adapters loaded from Volume `autotune-adapters` by name; supports guided choice.
- Verify: curl `/v1/models` and one chat completion.
- Files: `serve.py`
- Deps: T0

## T3: Modal LoRA training (Sonnet): M
- Acceptance: `modal run train.py --base qwen2.5-1.5b --n 2000` trains a LoRA (Unsloth, A10G, ~15 min), saves to Volume `autotune-adapters/<name>`, prints train loss.
- Verify: Volume listing shows `adapter_config.json`.
- Files: `train.py`
- Deps: T0 (runs after T1)

## T4: Ledger and check (Sonnet): XS
- Acceptance: `ledger.py` implements contract functions; `check.py` asserts parser, ledger math, action schema.
- Verify: `uv run python check.py` exits 0.
- Files: `ledger.py`, `check.py`
- Deps: T0

## T5: Streamlit demo page (Sonnet): S
- Acceptance: `app.py` renders from `runs/experiments.jsonl` and `runs/egress.jsonl`: experiment log (decision → reason → result), quality-vs-cost chart with quality-bar line, ledger table with formulas, egress table; auto-refresh every 2s; ships a sample fixture.
- Verify: `uv run streamlit run app.py` renders the fixture.
- Files: `app.py`, `runs/sample_experiments.jsonl`, `runs/sample_egress.jsonl`
- Deps: T0

## T6: AutoTune loop (Sonnet): M
- Acceptance: `autotune.py --budget N` runs planner (Claude, metrics-only payload) → eval/finetune/stop actions → appends contract records; logs every outbound request to egress; includes the hosted Claude baseline run; treats finetune as "load adapter if present on Volume, else trigger train.py".
- Verify: `--dry-run` with a fake planner and fake eval writes valid records.
- Files: `autotune.py`
- Deps: T0

## Checkpoint A (10:50)
- [ ] check.py passes · [ ] data ready · [ ] app renders fixture

## R1 / R2 / INT (me)
- R1: start training in background · R2: deploy serve · INT: live run, fix seams

## Checkpoint B (11:30)
- [ ] live run completes · [ ] adapter beats base by ≥10 pts

## T7: Devpost story and screenshots (Sonnet): S
- Acceptance: `DEVPOST.md` with title, summary, story (workflow, prototype, how tested), tools credited; screenshots in `docs/shots/`.
- Deps: INT
