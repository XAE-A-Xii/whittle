# Whittle: an AI scientist that builds your sovereign model

**Tagline (≤140 chars):** An agent that fine-tunes and picks the cheapest self-served model that clears your quality bar, with the log to prove it.

**Track:** PRINCEPS Sovereign AI & Compute, Challenge 1 (Sovereign Compute for the Enterprise)

**Live dashboard:** https://whittle-five.vercel.app · **Code:** https://github.com/XAE-A-Xii/whittle

## Short summary
Whittle takes a compute budget and a labelled legal task, shortlists open-weight models, runs experiments against a hosted baseline, fine-tunes a LoRA adapter, and stops at the cheapest self-served model that clears the quality bar. Every decision is logged with its reason, and an egress log shows that only metrics reach the planner. Built on public ContractNLI data.

## The problem
A legal ops lead wants NDA triage, but contracts cannot go to someone else's API. Tools that compare hosted APIs can't help here, because the data can't go to a hosted API. Open-weight models are now 72% of OpenRouter top-50 tokens (up from 27% a year earlier), but a small team still has to work out which model fits its GPU, whether prompting is enough, and whether fine-tuning pays for itself. That is the job of an ML engineer. Whittle does it as an agent.

## What it does
1. **Scout:** from a compute budget (here 24 GB VRAM on an A10G) it builds a shortlist from the Hugging Face Hub and OpenRouter.
2. **Hosted baseline:** Claude Haiku 5.5 on the test slice sets the quality bar.
3. **Agent-planned experiments:** the planner reads per-class F1 and confusion matrices and chooses the next step (model, prompt, few-shot, fine-tune).
4. **Real LoRA fine-tune:** a LoRA adapter is trained on Modal, then served and re-evaluated.
5. **Stop** at the cheapest model that clears the bar.

The experiment log is the centrepiece: each row shows decision, reason, result. The egress log lists every outbound request (destination, bytes, field names). The planner sees only metrics, never contract text.

## All four workflows from the Princeps brief

| Workflow | What it does | Result |
|---|---|---|
| **Contract triage** (agent-planned) | NDA excerpt + statement → entailment / contradiction / not_mentioned | Fine-tuned Qwen2.5-1.5B: **0.916** vs Claude Haiku 0.856 on 500 held-out questions (p = 1.8e-4), **3.2× cheaper per correct answer** |
| **Intake to record** | CORD receipt → validated JSON (total, subtotal, tax, items), approval step before writing | Cheapest-first order: few-shot 0.89 (below the 0.91 bar) → **better prompt 0.915 ships, no fine-tune needed** → fine-tuned Qwen 3B 0.955 (2.5 min, ≈$0.05) reported as the stronger, cheaper-per-pass option |
| **Redaction gateway** | Self-served model strips identifiers before text reaches a hosted model; every call logged with a sha256; leaks block the call | Qwen2.5-7B + regex: **100% of PII removed** on 40 synthetic notes, 10/10 hosted calls clean, 0 bytes leaked |
| **Same task, two ways** | Contract triage self-served vs hosted | +0.05 accuracy, same speed (0.067 s per task), **$0.018 vs $0.056 per 1,000 tasks** |
| **Data + recipe sweep** (inspired by Adaption Labs' idea of tuning data and recipe together) | 4 LoRA fine-tunes launched in parallel on 4 Modal A10Gs: baseline data, +hard look-alike negatives, higher rank, lower lr × 2 epochs | **12.3 min wall clock, $0.42 total.** Winner (hard negatives, lr 1e-4, 2 epochs): **0.912 held-out, look-alike clauses 0.79 → 0.88** (Haiku 0.90). The shortcut our evals found is fixed. |

Rule the agent follows everywhere: never ship below the quality bar. Try the cheapest fix first (examples in the prompt, then a better prompt), and fine-tune only when that still misses.

## How we built it
- **Serving:** Modal, vLLM 0.11 on an A10G with runtime LoRA loading, OpenAI-compatible.
- **Training:** LoRA with transformers + peft on an A10G, adapters stored on a Modal Volume.
- **Planner:** Claude Sonnet 5.5, metrics only.
- **Baseline:** Claude Haiku 5.5, run on public dataset examples only.
- **Data:** ContractNLI (Stanford NLP), public.
- **UI:** Streamlit.
- **Ledger (formulas as in the challenge):** local cost per task = GPU $/hr x seconds per task / 3600, with Modal A10G at $0.99/hr (modal.com/pricing). Hosted cost per task = tokens x published price. Cost per passed task = cost per task / accuracy.

## How we tested it

**Fully live run (run 6):** the agent measured base models, decided to fine-tune, launched LoRA training itself on Modal (4.5 min), hot-loaded its own adapter and tested it: **0.91 vs Haiku 0.86** on the 100-question dev slice, $0.020 vs $0.065 per 1,000 correct answers (**3.2× cheaper**). Logs: `docs/results/run6_live.log`. The table below is the earlier run (run 2), whose adapter was pre-trained.

- Fixed 100-example stratified ContractNLI test slice (seed 0), disjoint from the training data.
- Per-class F1 and confusion matrix for every experiment.
- `check.py` asserts label parsing and the ledger math against hand-calculated values.
- Results:

| # | Step | Config | Accuracy | F1 (ent / contra / not_m) | s/task | $ per 1,000 passed | Ran on |
|---|---|---|---|---|---|---|---|
| 1 | baseline | claude-haiku-5-5 0-shot | 0.84 | 0.81 / 0.85 / 0.87 | 0.092 | $0.0667 | Anthropic API (hosted baseline) |
| 3 | eval | qwen2.5-1.5b 0-shot | 0.48 | 0.68 / 0.00 / 0.51 | 0.060 | $0.0346 | Modal A10G · vLLM · self-served |
| 4 | eval | qwen2.5-7b 0-shot | 0.57 | 0.66 / 0.32 / 0.63 | 0.369 | $0.1779 | Modal A10G · vLLM · self-served |
| 6 | eval | qwen2.5-1.5b-lora-2000 | 0.93 | 0.91 / 0.94 / 0.94 | 0.063 | $0.0186 | Modal A10G · vLLM · self-served |

Quality bar = baseline accuracy − 0.03 = 0.81. Chosen: `qwen2.5-1.5b-lora-2000`: 0.93 accuracy vs Claude Haiku 5.5 at 0.84, 72% lower cost per passed task (3.2× cheaper). Contradiction F1 went from 0.00 (base 1.5B) to 0.94 after fine-tuning.

## What was built at the event, and what existed
Built at the event: scout, planner and runner loop, ledger, Modal serving and training scripts, UI. Existing tools and data we used (not built by us): ContractNLI, vLLM, transformers, peft, Modal, Hugging Face Hub, OpenRouter, Anthropic API, Streamlit. Data is public only; no client or confidential data was used.

### Held-out check: 500 fresh questions (evals.py)
500 stratified items from the official ContractNLI test split, disjoint from the 100-item dev slice and from training documents.

| Model | Accuracy | 95% CI | F1 ent / contra / not_m |
|---|---|---|---|
| Claude Haiku 5.5 (hosted) | 0.856 | 0.824–0.886 | 0.85 / 0.87 / 0.85 |
| Qwen2.5-1.5B zero-shot | 0.536 | 0.492–0.578 | 0.74 / 0.02 / 0.58 |
| Qwen2.5-7B zero-shot | 0.628 | 0.588–0.668 | 0.72 / 0.44 / 0.67 |
| **Qwen2.5-1.5B + LoRA (ours)** | **0.916** | **0.890–0.940** | 0.91 / 0.91 / 0.93 |

Paired exact McNemar test on the same items: LoRA vs Haiku, 46 items only LoRA got right vs 16 only Haiku, p = 1.8e-4.

**Where it is weaker (we tested for it):**
- **Shortcut control (now addressed by the sweep: 0.79 → 0.88).** On "hard not_mentioned" items, where the excerpt is centred on evidence for a *different* clause so it looks relevant, LoRA scores 0.79 vs Haiku 0.90. Part of the gain comes from learning that irrelevant-looking text means not_mentioned. The fix is retraining with hard negatives.
- **Longer context.** With 3,500-character excerpts, LoRA drops to 0.852 and Haiku to 0.844, so they are level.

## Honest limitations
- In run 2 the adapter was pre-trained and reused; run 6 removes that: the agent trained its adapter live. The 500-question eval uses the run-2 adapter (same recipe).
- `not_mentioned` premises are random windows, while other labels use windows centred on the evidence. The model may learn that as a shortcut.
- Seconds per task is batched throughput, not single-request latency.
- The scout can only evaluate models already deployed in V1.
- Inference runs on our own rented Modal GPU, not the laptop; the wifi-off laptop demo is not built.

## What's next
- Deploy shortlisted models on demand so the scout evaluates any candidate.
- Export the winning adapter to GGUF for laptop inference with wifi off.
- Make the agent planner drive intake and redaction too (today they run a fixed set of model comparisons with the same scoring and stopping rule).

## Built with
Python, uv, Modal, vLLM 0.11, transformers, peft, Hugging Face Hub, OpenRouter, Anthropic API (Claude Sonnet 5.5, Haiku 5.5), ContractNLI, Streamlit, pandas.
