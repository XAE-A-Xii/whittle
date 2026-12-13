# /brag plan: Whittle (cold open for the 3-minute live demo)

**What it is:** an AI scientist that scouts open-weight models for your GPU, measures them, reads the failures, fine-tunes the cheapest one, and ships a model you own.
**For:** an in-house legal ops lead whose contracts can't go to someone else's API. Judges: Princeps (compute credit, YC + NVIDIA).
**Tone:** polished, restrained. **Format:** 1920×1080, 30 fps, **22.0 s**. **Music:** 120 BPM (beat = 0.5 s from frame 0), A minor; every cut on a beat.
**Identity:** dashboard palette: bg #0a0c0f, amber #ffb347, good #4ade80, bad #ff7a70; system sans + SF Mono.
**Numbers (final, from the coordinator):** base 1.5B 0.60 / 7B 0.67 below bar; live training 4.5 min, $0.08; 500 held-out questions 0.916 vs Claude Haiku 0.856; 3.2× cheaper per correct answer; 0 bytes client text to third parties; 4 parallel fine-tunes on 4 GPUs, 12 min, $0.42; look-alike blind spot 0.79 → 0.88.
**Dropped on purpose:** the separate 0.91 vs 0.86 beat (the 500-question proof says the same thing more strongly), the scout shortlist table, any wifi-off shot.

| # | Time | On screen | Sound |
|---|---|---|---|
| 1 | 0–2.5 | "Your contracts can't leave the building." | heartbeat kick, low bass, whoosh |
| 2 | 2.5–6.0 | **Whittle**: "An AI model is electricity and weights. Own both." | groove in, low bell |
| 3 | 6.0–10.0 | "The agent scouts models for a 24 GB GPU": 1.5B base 0.60, 7B base 0.67 (BELOW BAR); decision types out: "Systematic gap. Fine-tune the cheapest model." | thud on decision |
| 4 | 10.0–13.5 | "Trains itself, live." LoRA · 4.5 min · $0.08; 0.916 counts up vs 0.856 Claude Haiku 5.5, 500 held-out questions | chime on number |
| 5 | 13.5–16.5 | Tiles: **3.2×** cheaper per correct answer · **0 bytes** of client text to third parties | bell |
| 6 | 16.5–19.5 | "4 fine-tunes in parallel." 4 GPUs · 12 min · $0.42; 0.79 → 0.88 look-alike blind spot, fixed | ticks + chime |
| 7 | 19.5–22.0 | "Every GPU becomes a model factory." whittle-five.vercel.app · github.com/XAE-A-Xii/whittle | warm pad, fade |

Poster / frame 0: t = 12.6 s (0.916 vs 0.856).
