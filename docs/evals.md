# Evals: what we do, weaknesses, upgrades

Reproduce: `python3 evals.py` (self-check: `python3 evals.py --selfcheck`). Raw predictions: `runs/evals/preds.json`; numbers: `runs/evals/summary.json`.

## Research notes (sources)
- ContractNLI (Koreeda & Manning, Findings of EMNLP 2021, https://aclanthology.org/2021.findings-emnlp.164.pdf): per document-level hypothesis, 3-way NLI (Entailment/Contradiction/NotMentioned) plus evidence-span identification. Reported metrics: accuracy, F1 for Contradiction and Entailment (micro over documents, macro over labels), and for evidence mAP and precision@recall-80. Official test: 123 contracts, 2,091 judgments (968 E / 220 C / 903 NM). Official task is full-document; we use a windowed premise (our task is clause triage), so our numbers are NOT comparable to the paper's leaderboard. We do not evaluate evidence identification.
- LegalBench (Guha et al. 2023, arXiv 2308.11462) includes `contract_nli_*` tasks as per-hypothesis Yes/No classification over an NDA clause. Cited from memory, not re-fetched this session.
- Small-test-set practice (standard statistics, not LLM-specific): Wilson interval for a binomial accuracy; percentile bootstrap over items for F1; exact McNemar test for two models scored on the same items (only discordant pairs matter).

## What we did before
100 stratified test items (34/34/34), single point estimates (Haiku 0.84, 1.5B 0.48, 7B 0.57, LoRA 0.93), no intervals, no paired test.

## Weaknesses (adversarial)
1. n=100: the LoRA 0.93 has a Wilson 95% CI of about [0.86, 0.97]; the Haiku 0.84 CI is [0.76, 0.90]. They overlap, so "beats Haiku" was not supported.
2. not_mentioned premises are random windows; evidence-centred windows are relevant-looking. A model could learn "irrelevant text => not_mentioned". Tested below: it partly did.
3. Adapter trained on train+dev pooled; test docs are disjoint by official split (verified by construction: test.json only), but we did not check near-duplicate NDA templates across splits (ContractNLI NDAs share boilerplate). Residual contamination risk.
4. Windowed premises are easier than the official full-document task; absolute accuracy is not leaderboard-comparable.
5. Single prompt, single seed, temperature 0; no variance estimate. Haiku is zero-shot with our terse prompt, not tuned, so "LoRA beats Haiku" is vs. an untuned baseline.
6. Evidence identification not measured (the paper's second task).

## Results (500 items, official test split, disjoint from the 100 dev slice; 166-167 per class)
| model | acc | acc 95% CI (bootstrap) | F1 E / C / NM | macro-F1 |
|---|---|---|---|---|
| Claude Haiku | 0.856 | 0.824-0.886 | 0.85 / 0.87 / 0.85 | 0.86 |
| Qwen2.5-1.5B zero-shot | 0.536 | 0.492-0.578 | 0.74 / 0.02 / 0.58 | 0.45 |
| Qwen2.5-7B zero-shot | 0.628 | 0.588-0.668 | 0.72 / 0.44 / 0.67 | 0.61 |
| **1.5B LoRA (2000 ex.)** | **0.916** | 0.890-0.940 | 0.91 / 0.91 / 0.93 | 0.92 |

Per-class F1 CIs are in summary.json (LoRA: all three classes 0.87-0.96). Wilson CIs match the bootstrap to within 0.003.

Paired exact McNemar (same 500 items):
| comparison | LoRA-only correct | other-only correct | p |
|---|---|---|---|
| LoRA vs Haiku | 46 | 16 | 1.8e-4 |
| LoRA vs 1.5B base | 204 | 14 | 2e-44 |
| LoRA vs 7B base | 162 | 18 | 4e-30 |

Cost: Haiku on 500 items cost $0.028 ($5.6e-5/task, $6.5e-5 per correct answer).

### Shortcut control (150 not_mentioned items; premise centred on evidence for a *different* hypothesis in the same doc, compared with the same items under the standard random window)
| model | hard NM acc (Wilson 95%) | same items, random window |
|---|---|---|
| Haiku | 0.900 (0.84-0.94) | 0.920 |
| 1.5B base | 0.873 | 0.840 |
| 7B base | 0.933 | 0.940 |
| **1.5B LoRA** | **0.793 (0.72-0.85)** | 0.920 |

Finding: the shortcut is real but modest. LoRA drops 12.7 points on relevant-looking not_mentioned text (it then over-predicts contradiction/entailment: 31 of 150), while Haiku drops 2 and the 7B base about 1. Base models score high here mainly because they default to not_mentioned. LoRA is still mid-0.9s overall, but it is weaker than Haiku on hard negatives; this should be disclosed.

### Longer context (3500-char windows, same 500 items)
Haiku 0.844 (vs 0.856), 1.5B base 0.498, 7B base 0.532, **LoRA 0.852** (vs 0.916; Wilson 0.82-0.88). The LoRA, trained at 1500 chars, loses 6 points at 2.3x the length and is then roughly level with Haiku (0.852 vs 0.844).

## Verdict
Does 0.93 hold up? Slightly lower but yes: 0.916 on 500 fresh items (CI 0.89-0.94), significantly above Haiku 0.856 (McNemar p=2e-4). Caveats: loses to Haiku-level robustness on hard not_mentioned (0.79 vs 0.90) and degrades at 3500 chars. Honest claim: "matches or beats an untuned Haiku on in-distribution windows, with a measurable shortcut/length penalty".

## Ranked upgrades (value for judges / minutes)
| # | upgrade | min | status |
|---|---|---|---|
| 1 | Bigger test (500) + Wilson/bootstrap CIs | 10 | done |
| 2 | Paired McNemar vs Haiku and base | 5 | done |
| 3 | Hard-not_mentioned shortcut control | 10 | done |
| 4 | Longer-context robustness | 5 | done |
| 5 | Train the next adapter with hard-negative not_mentioned windows (fixes the 0.79) | 15 | todo, highest-value follow-up |
| 6 | Few-shot / tuned-prompt Haiku, to make the baseline fair | 10 | todo |
| 7 | Near-duplicate/template overlap check train vs test (n-gram Jaccard on premises) | 15 | todo |
| 8 | Multiple seeds / prompt paraphrases for variance | 15 | todo |
| 9 | Evidence-span identification (P@R80 as in the paper) | 60+ | skip |
| 10 | Full-document evaluation (official setting) | 60+ | skip |
