# Contracts (frozen; every task codes against these)

Project root: `/Users/prathamarora/projects/fde_hackathon`. Python 3.11 via `uv run`. Deps already installed: modal, datasets, anthropic, openai, streamlit, pandas, altair. Ask before adding more (you may add to your own Modal image freely).

## Labels
`LABELS = ["entailment", "contradiction", "not_mentioned"]` (ContractNLI Entailment / Contradiction / NotMentioned)

## Data row (`data/train.jsonl`, `data/test.jsonl`)
```json
{"id": "doc12_nda-3", "premise": "<NDA excerpt ≤1500 chars>", "hypothesis": "Receiving Party shall not ...", "label": "contradiction"}
```

## Prompt (shared, defined in `ledger.py` as `build_messages(row, shots=[])`)
System: "You are a contract analyst. Given an NDA excerpt and a hypothesis, answer with exactly one word: entailment, contradiction, or not_mentioned."
User: "NDA excerpt:\n{premise}\n\nHypothesis: {hypothesis}\n\nAnswer:"
Few-shot = prior user/assistant message pairs taken from train. Training (T3) uses the SAME format with the label as the assistant turn.

## Model keys
`qwen2.5-1.5b` → `Qwen/Qwen2.5-1.5B-Instruct`, `qwen2.5-3b` → `Qwen/Qwen2.5-3B-Instruct`, `qwen2.5-7b` → `Qwen/Qwen2.5-7B-Instruct`

## Modal
- App names: `autotune-serve` (serve.py), `autotune-train` (train.py)
- Volume `autotune-adapters`: adapters at `/adapters/<adapter_name>/` (PEFT format, `adapter_config.json` + `adapter_model.safetensors`). Adapter name convention: `<model_key>-lora-<n>`, e.g. `qwen2.5-1.5b-lora-2000`.
- Volume `autotune-hf-cache` for HF weights (mounted at `/root/.cache/huggingface`).
- GPU: A10G for serving and training.
- serve.py: one vLLM OpenAI-compatible server per model key (`@modal.web_server`, `--enable-lora`, runtime LoRA loading allowed via `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True`, `--max-lora-rank 64`). After `modal deploy`, base URLs are written to `runs/endpoints.json`: `{"qwen2.5-1.5b": "https://...modal.run/v1", ...}`.
  - Request `model` = the HF id for the base model, or the adapter name for a LoRA (after `POST /v1/load_lora_adapter {"lora_name": name, "lora_path": "/adapters/<name>"}`).
  - Use `extra_body={"guided_choice": LABELS}` for constrained output.

## Ledger API (`ledger.py`)
```python
LABELS: list[str]
GPU_USD_PER_HR: dict[str, float]          # {"A10G": <Modal published>, ...}; cite source URL in a comment
CLAUDE_USD_PER_MTOK: dict[str, tuple[float, float]]  # model id -> (input, output); cite source
def build_messages(row: dict, shots: list[dict] = []) -> list[dict]
def parse_label(text: str) -> str | None   # tolerant: case, punctuation, "Not mentioned", "NotMentioned"
def usd_per_task_selfserved(gpu: str, s_per_task: float) -> float      # GPU_USD_PER_HR[gpu] * s / 3600
def usd_per_task_hosted(model: str, in_tok: int, out_tok: int) -> float
def usd_per_passed(usd_per_task: float, accuracy: float) -> float      # inf if accuracy == 0
def score(golds: list[str], preds: list[str|None]) -> dict             # {"acc", "f1": {label: f}, "confusion": {gold: {pred: n}}}
def validate_action(a: dict) -> dict                                    # raises ValueError on bad shape
```

## Planner action (Claude returns JSON only)
```json
{"action": "eval" | "finetune" | "stop",
 "config": {"model": "qwen2.5-3b", "adapter": null, "shots": 0 | 3 | 6, "n_train": 2000},
 "reason": "one or two sentences citing the metrics"}
```
`stop` config = the chosen final config.

## Experiment record (`runs/experiments.jsonl`, one JSON per line, append-only)
```json
{"id": 3, "ts": "2026-12-13T10:41:02Z", "kind": "baseline"|"eval"|"finetune"|"stop",
 "config": {"model": "qwen2.5-1.5b", "adapter": "qwen2.5-1.5b-lora-2000", "shots": 0},
 "reason": "...", "n": 100,
 "acc": 0.84, "f1": {"entailment": 0.9, "contradiction": 0.78, "not_mentioned": 0.83},
 "confusion": {...}, "s_per_task": 0.21,
 "usd_per_task": 0.000064, "usd_per_passed": 0.000076,
 "ran_on": "Modal A10G · vLLM · self-served" | "Anthropic API (hosted baseline)",
 "note": "optional free text, e.g. 'adapter trained 10:25, 2000 rows, 14 min'"}
```
Metric fields may be null for `finetune`/`stop` records.

## Egress record (`runs/egress.jsonl`)
```json
{"ts": "...", "dest": "api.anthropic.com", "purpose": "planner" | "hosted_baseline" | "modal_eval",
 "bytes": 1834, "fields": ["experiments_summary"], "contains_client_text": false}
```
Rule: planner payload contains only metrics/configs, never premise/hypothesis text. `modal_eval` goes to our own deployment (dest = the modal.run host) and is logged with `contains_client_text: true` and purpose "self-served".

## Multi-workflow results (`runs/tasks/<task_id>.json`), added 10:38
One JSON file per workflow, written by that workflow's script; the dashboard renders a "4 workflows" section from these.
```json
{"task_id": "intake" | "redaction" | "contract_triage" | "two_ways",
 "title": "Intake to record", "user": "claims ops lead", "pdf_brief": "Claims or invoices in as PDFs, validated JSON out, human approval before write",
 "dataset": "CORD v2 receipts (public)", "n": 50, "metric_name": "field-level exact match",
 "quality_bar": 0.80,
 "rows": [{"config": "qwen2.5-7b 0-shot", "ran_on": "Modal A10G · vLLM · self-served", "metric": 0.86,
           "s_per_task": 0.31, "usd_per_task": 0.000085, "usd_per_passed": 0.000099, "note": "..."}],
 "hosted_baseline": {"config": "claude-haiku-5-5", "metric": 0.9, "usd_per_task": ..., "usd_per_passed": ..., "s_per_task": ...},
 "chosen": "qwen2.5-7b 0-shot", "chosen_reason": "cheapest config clearing the bar",
 "client_text_to_third_parties_bytes": 0,
 "egress": [{"dest": "...", "purpose": "...", "bytes": 0, "contains_client_text": false, "note": "..."}],
 "examples": [{"input_preview": "...≤300 chars", "output": {...}, "gold": {...}, "approved": true}],
 "notes": ["honest limitations"]}
```
Endpoints: read `runs/endpoints.json` (qwen2.5-1.5b / 3b / 7b, OpenAI-compatible, use `extra_body={"guided_json": <json schema>}` for structured output or `guided_choice`). Cost: `ledger.usd_per_task_selfserved("A10G", s)`, `ledger.usd_per_task_hosted(model, in_tok, out_tok)`, `ledger.usd_per_passed`. Hosted baseline only on public or synthetic data. ANTHROPIC_API_KEY is in `.env` (parse with stdlib like autotune.py `_env()`).
