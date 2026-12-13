# /brag plan: Whittle

**What it is:** an agent that acts like an ML scientist for a client. It scouts open-weight models for their GPU budget, measures them, reads the failures, decides to fine-tune, and ships the cheapest self-served model that clears the quality bar.
**For:** an in-house legal ops lead whose NDAs can't go to someone else's API (the judges are Princeps: compute credit, YC + NVIDIA).
**What sets it apart:** it doesn't just pick a hosted model, it *builds* the client's own model, and only metrics reach the planner.
**Most impressive true claim:** fine-tuned Qwen2.5-1.5B reaches 0.93 accuracy vs Claude Haiku 5.5 at 0.84, 3.2× cheaper per correct answer, with 0 bytes of client text sent to third parties. (docs/results/experiments.jsonl, runs/tasks/*.json)
**Visual hook:** the dashboard's dark lab-notebook look; the agent's own decision line typed out.
**Share caption:** see share-copy.txt.

**Tone:** polished, restrained, credible. **Format:** 1920×1080, 30 fps, 24.5 s. **Music:** 120 BPM (beat = 0.5 s from frame 0), A minor, soft kick + plucks + pad. Every cut lands on a beat.

**Identity (from web/index.html):** bg #0a0c0f, surface #12151a, line #252a33, text #f1f3f5, muted #a3acb9, accent amber #ffb347, eval blue #6aa9ff, scout teal #4fd1c5, good #4ade80, bad #ff7a70. Sans = system (Inter / SF), mono = SF Mono.

**Not shown on purpose:** no wifi-off shot (inference runs on our own Modal A10G, not the laptop). No numbers that aren't in the run data.

## Storyboard

| # | Time | Scene | On screen | Sound |
|---|---|---|---|---|
| 1 | 0–3.0 | Hook | "Your contracts can't leave the building." | heartbeat kick, low bass, whoosh into 3.0 |
| 2 | 3.0–6.5 | Reveal | eyebrow AUTOTUNE · LAB NOTEBOOK; "An AI scientist that builds *your sovereign model.*" | groove starts, low bell on title |
| 3 | 6.5–10.5 | Scout | "1 · Scouts open-weight models for your GPU": budget chip Modal A10G · 24 GB, shortlist rows tick in (Qwen3-4B, Qwen2.5-7B, Qwen2.5-1.5B, Llama-3.1-8B), source: Hugging Face Hub + OpenRouter | soft high plucks per row |
| 4 | 10.5–15.0 | Measure → decide | "2 · Reads the failures": 1.5B 0-shot 0.48 BELOW BAR, contradiction F1 0.00, 7B 0-shot 0.57 BELOW BAR; agent decision types out: "Systematic gap. Fine-tune the cheapest model." | low thud on decision |
| 5 | 15.0–18.5 | Result | "3 · LoRA on Modal A10G · 4.6 min"; 0.93 counts up vs Claude Haiku 0.84; "3.2× cheaper per correct answer" | rising chime |
| 6 | 18.5–22.0 | Trust + breadth | "0 bytes of client text sent to third parties"; 4 chips: Contract triage · Intake to record · Redaction gateway · Same task, two ways ("4 workflows from the Princeps brief") | bell |
| 7 | 22.0–24.5 | Outro | Whittle wordmark, "Ships the cheapest model that clears your quality bar.", github.com/XAE-A-Xii/whittle | warm pad, fade |

Transitions: each scene fades out over its last 0.3 s and the next fades in from the background (a dip, no double exposure).
