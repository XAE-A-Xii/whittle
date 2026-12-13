## An AI model is electricity and weights.

Both are becoming abundant. Open weights are free: open models went from 27% to 72% of OpenRouter's top tokens in a year. GPUs are rentable by the minute.

What's scarce is the scientist: the person who turns a free model and a rented GPU into a model that does *your* job, on data that can't leave the building. Today that's ML engineers and weeks. We think it's an agent and minutes.

## Whittle is an AI scientist.

Give it a task, a few thousand labelled examples and a GPU budget. It does what a good ML engineer does:

**Scout** which open models fit the GPU → **measure** them → **diagnose** the mistakes → try the **cheapest fix first** (examples, then a better prompt) → **fine-tune** only if that fails → **gate** against the quality bar → **ship**.

The planner is Claude, and it only ever sees scores. Every model runs on GPUs we rent and control. Every byte that leaves is logged.

## Watch it think

On NDA triage, the small model never said "contradiction": 0 out of 34. The bigger model had the same blind spot. Whittle decided: don't buy a bigger model, teach the small one. It launched a LoRA fine-tune itself. **4.5 minutes. 8 cents.**

| | Accuracy (500 held-out questions) |
|---|---|
| Qwen 1.5B | 0.54 |
| Qwen 7B | 0.63 |
| Claude Haiku | 0.86 |
| **Whittle 1.5B** | **0.92** |

**3.2× cheaper per correct answer. 0 bytes of client text to third parties.** Paired test vs Haiku: p = 0.0002.

## It checks itself

Evals are how you know an agent won't mess up. Ours found a weak spot: look-alike clauses, 0.79. So Whittle tuned the data and the recipe together: **4 fine-tunes at once on 4 GPUs, 12 minutes, $0.42.** Look-alikes went to **0.88**.

## Four workflows, one rule: never ship below the bar

- **Contract triage:** 0.92 vs 0.86, fine-tuned live by the agent.
- **Receipt intake:** few-shot 0.89, rejected. Better prompt 0.92, shipped. No training needed.
- **Redaction gateway:** 100% of personal data removed before any hosted call.
- **Same task, two ways:** $18 vs $56 per million checks.

## Built with

Modal (vLLM serving + LoRA training on A10Gs) · Qwen2.5 · PEFT · Claude Sonnet (planner, scores only) · Claude Haiku (baseline) · ContractNLI · CORD · Vercel. Every adapter is public on Hugging Face, so anyone can check the numbers.

## What's next

Every GPU becomes a model factory. Whittle is the scientist that runs it, and the ledger that proves it does real work. Next: whole-contract review, no-label tasks, and a lender-grade compute ledger per model.

**Dashboard:** whittle-five.vercel.app · **Code:** github.com/XAE-A-Xii/whittle · **Models:** huggingface.co/lollygag
