# AutoTune: an AutoScientist that builds your sovereign model

Agent that scouts open models for a compute budget, runs experiments, fine-tunes a LoRA, and stops at the cheapest model clearing the quality bar (ContractNLI, public data).

```
uv sync && uv run modal setup            # needs ANTHROPIC_API_KEY exported
uv run python data.py                    # data/train.jsonl, data/test.jsonl (100-example test slice, seed 0)
uv run modal deploy serve.py             # vLLM 0.11 + runtime LoRA on A10G
uv run modal run train.py --base qwen2.5-1.5b --n 2000   # LoRA fine-tune (~5 min on A10G)
uv run python check.py                   # asserts: label parsing, ledger math
uv run python autotune.py --reset --budget 6 --n 100 --vram 24
uv run streamlit run app.py              # experiment log, ledger, egress log
```

Files: `scout.py` shortlist, `autotune.py` planner+runner, `serve.py`/`train.py` Modal, `ledger.py` cost math, `app.py` UI, `runs/` logs (`experiments.jsonl`, `egress.jsonl`).
