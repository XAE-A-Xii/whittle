# AutoTune: an AutoScientist for sovereign models (Challenge 1)

## Problem Statement
How might we let an in-house legal ops lead get hosted-API quality on NDA triage from a model they run themselves, at a fraction of the cost per task, without a single clause leaving their machine?

## Recommended Direction
An agent that acts like an ML scientist for the client: given a task + labelled examples, it runs experiments (baseline local models → prompt/few-shot → real LoRA fine-tune), reads the scores, picks the next experiment, and ships the cheapest model that clears the quality bar. Output: a fine-tuned open-weight model running on the laptop with wifi off, plus a ledger vs hosted Claude.

Compliance story: the "scientist" planner (Claude) only ever sees aggregate metrics, never client text. Every byte that leaves the machine is logged and shown.

Hero task: ContractNLI (NDA clause vs hypothesis → entailed / contradicted / not mentioned). Stretch: run the same harness on CORD invoices (intake) and the redaction gateway, in parallel, to show it works on any task.

## Architecture
- **Train:** Colab/Kaggle T4, Unsloth LoRA on Qwen2.5-1.5B-Instruct (ContractNLI train split), export GGUF.
- **Serve:** laptop (M1 8GB) via Ollama/llama.cpp, wifi off. Modal vLLM as the "rented GPU" alternative.
- **Agent loop:** experiment planner → run eval locally → metrics → next experiment. Experiment log = the demo's "lab notebook".
- **Ledger:** accuracy, s/task, cost/task. Local = machine $/hr × s/task ÷ 3600; hosted = tokens × published price.

## Key Assumptions to Validate
- [ ] 1.5B LoRA closes most of the gap to hosted on ContractNLI in <30 min training: check after first Colab run
- [ ] Q4 GGUF runs at usable speed on M1 8GB: time 20 examples
- [ ] Colab T4 is free and available now on both accounts: open both immediately

## MVP Scope (by 12:00)
In: ContractNLI baseline (2 local models + Claude) → 1 LoRA run → local serve wifi off → ledger + experiment log page.
Out: everything below.

## Not Doing (and Why)
- Multiple LoRA sweeps: one good run beats a half-finished sweep
- All 4 PDF tasks at full depth: only as parallel stretch; hero task must work first
- Custom UI framework: one static/Streamlit page is enough for a 3-min demo

## Open Questions
- Which email registered for the hackathon (for credit claims)?
