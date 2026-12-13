# Implementation Plan: AutoTune V1

Source spec: SPEC.md · Deadline: Devpost 12:15 GMT · Plan written 10:12

## Overview
Agent loop (laptop) plans experiments over self-served models on Modal (vLLM + LoRA), actually fine-tunes one LoRA (Unsloth on Modal), logs every decision, shows log + ledger + egress in Streamlit.

## Architecture Decisions
- **Contracts first (T0), then fan out.** Every parallel task codes against `tasks/contracts.md`, so no task waits on another's code.
- **Each task owns its own files.** No two agents touch the same file.
- **Modal for both training and serving.** One platform, no Colab download step. Colab is the fallback for training only.
- **Long-running jobs start early.** LoRA training (~15–20 min) starts as soon as T1 + T3 land.

## Dependency Graph
```
T0 contracts + scaffold (me)
 ├── T1 data.py ──────────┐
 ├── T3 train.py ─────────┴──► R1 run training on Modal (long, background)
 ├── T2 serve.py ─────────────► R2 deploy vLLM
 ├── T4 ledger.py + check.py
 ├── T5 app.py (against sample fixture)
 └── T6 autotune.py (uses ledger interface + serve URL contract)
                       all ──► INT: integrate + live run (me) ──► T7 Devpost story
```

## Waves
| Wave | Tasks | Who | Parallel? | Target done |
|---|---|---|---|---|
| 0 | T0 | me | — | 10:20 |
| A | T1, T2, T3, T4, T5, T6 | 6 Sonnet subagents | yes (disjoint files) | 10:50 |
| B | R1 train (bg), R2 deploy, INT | me | R1 ∥ R2 | 11:30 |
| C | T7 Devpost + screenshots; stretch: GGUF wifi-off | Sonnet + me | yes | 12:05 |

## Checkpoints
- **10:50:** `uv run python check.py` passes; `data/test.jsonl` has 100 rows; Streamlit renders the sample fixture.
- **11:30:** fine-tuned adapter on Volume; `autotune.py --budget 6` completes live; adapter beats base by ≥10 pts.
- **12:05:** Devpost submitted. Hard stop on features at 11:50.

## Risks and Mitigations
| Risk | Impact | Mitigation |
|---|---|---|
| Unsloth/vLLM image build slow or breaks on Modal | High | Pin versions; T3 also writes a plain `peft`+`trl` fallback path; Colab notebook fallback |
| ContractNLI HF loader/format differs | Med | T1 falls back to the official zip from stanfordnlp.github.io |
| No Anthropic key for planner/baseline | High | Use claimed $50 credit; fallback: rule-based planner with the same JSON actions |
| Fine-tune gain < 10 pts | Med | Train on balanced classes; report the honest delta |
| Modal free credits run out | Low | A10G ≈ $1.10/hr; whole build < $10 |

## Open Questions
- Anthropic API key: export `ANTHROPIC_API_KEY` before INT.
- Credits agent: paused after your interrupt. Resume?
