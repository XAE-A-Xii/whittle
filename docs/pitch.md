# Whittle: 3-minute pitch (first-principles, futurist style)

Style rules: short sentences. Start from physics/economics, not features. Big claim, then one hard number. Pause after numbers. No jargon unless you explain it in five words.

---

## 0:00 – The first principle (30s)

> Let's start from first principles.
>
> An AI model is just two things: electricity and weights.
>
> Right now, almost every company rents both from three labs. And they send their most sensitive data, their contracts, their claims, their customers, to someone else's computer to do it.
>
> That's not going to last. Open models now carry 72% of the top tokens on OpenRouter. A year ago it was 27%.
>
> So the question isn't *whether* companies will run their own models. It's: who does the work of making a small model good enough?
>
> Today that's a team of ML engineers and weeks of work. We think it should be an agent and an afternoon. Actually, minutes.

## 0:30 – What we built (30s)

> This is Whittle. It's an AI scientist.
>
> You give it three things: a task, a few thousand labelled examples, and how much compute you have. Say, one 24-gigabyte GPU.
>
> It does what a good ML engineer would do. It scouts which open models fit your hardware. It measures them. It reads the mistakes. It decides whether to fine-tune. It trains. It re-tests. And it stops at the cheapest model that clears your quality bar.

## 1:00 – Demo: watch it think (60s)

*(Press ▶ Replay run, then space to step.)*

> Here's a legal ops team. The task: read an NDA clause and say whether a statement is supported, contradicted, or not mentioned.
>
> Step one, it scouts. Qwen, Llama: what fits in 24 gigs.
>
> Step two, Claude Haiku sets the bar. 0.84.
>
> Step three, the small model. 0.48. And look at this, the agent notices it *never* says "contradiction". Zero out of 34.
>
> It tries the bigger model. 0.57. Same failure. Bigger brain, same blind spot.
>
> Now the interesting part. The agent decides: this is systematic. Don't buy a bigger model, teach the small one.
>
> It fine-tunes. 2,000 examples. **Four and a half minutes. Eight cents.**
>
> Result: **0.93** on the dev set. Contradiction goes from zero to 0.94.
>
> Then we checked ourselves. 500 fresh questions: **0.916 vs Haiku's 0.856.** And we found where it's still weak, look-alike clauses, so that's the next training run. That's what a scientist does.

## 2:00 – Why this matters (40s)

> Three numbers.
>
> **0.916 against 0.856** on 500 questions it had never seen. Statistically significant.
>
> **3.2× cheaper** per correct answer.
>
> **Zero bytes** of contract text sent to any third party. The planner, Claude, only ever sees scores. Every byte that leaves is logged.
>
> And it's not one trick. We ran the same harness on all four workflows in the Princeps brief: contract triage, receipt intake, a redaction gateway, and local-versus-hosted. Where the hosted model is still better, receipts, the system says so.

## 2:40 – The future (20s)

> Here's where this goes.
>
> Millions of companies. Millions of small, specialised models. Each one running on compute the company owns or rents, each one tuned by an agent, not a team.
>
> When that happens, every GPU becomes a model factory. And the thing that makes a GPU worth lending against is that it produces models that do real work, with a ledger that proves it.
>
> That's Whittle. Thank you.

---

## Don't say
- "It beats Claude at everything." Say: "On 500 held-out NDA questions it beats Haiku, 0.916 vs 0.856, p = 0.0002. Haiku still wins on hard look-alike clauses (0.90 vs 0.79), and that's the next training run."
- "Runs on my laptop with wifi off." It runs on a GPU we rent and control.
- Anything about Adaption's AutoScientist being worse. Say "same idea, but on compute you control, with an egress log."

## If you get a hard question
Open the explainer: https://claude.ai/artifact/YDYuKTP3GdoMzK89ySYBX7 (section 9).
