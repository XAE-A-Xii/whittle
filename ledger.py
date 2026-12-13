"""Cost/quality ledger for AutoTune. stdlib only."""
import re

LABELS = ["entailment", "contradiction", "not_mentioned"]

# Source: https://modal.com/pricing (fetched 2026-12-13), per-second rate * 3600.
# Modal lists "Nvidia A10" ($0.000275/s); A10G is served under that tier.
GPU_USD_PER_HR = {
    "A10G": round(0.000275 * 3600, 4),      # 0.99
    "L4": round(0.000206 * 3600, 4),        # 0.7416
    "A100-40GB": round(0.000608 * 3600, 4), # 2.1888
    "A100": round(0.000747 * 3600, 4),      # 2.6892 (80 GB)
    "H100": round(0.001192 * 3600, 4),      # 4.2912
}

# Source: Anthropic model/pricing table via claude-api skill (cached 2026-11-03),
# https://docs.claude.com/en/docs/about-claude/pricing ; checked 2026-12-13. (input, output) USD per 1M tokens.
CLAUDE_USD_PER_MTOK = {
    "claude-haiku-5-5": (0.10, 0.50),   # prompts <=100K tokens
    "claude-sonnet-5-5": (2.00, 10.00),
}

SYSTEM = ("You are a contract analyst. Given an NDA excerpt and a hypothesis, answer with exactly one word: "
          "entailment, contradiction, or not_mentioned.")


def _user(row):
    return f"NDA excerpt:\n{row['premise']}\n\nHypothesis: {row['hypothesis']}\n\nAnswer:"


def build_messages(row, shots=[]):
    msgs = [{"role": "system", "content": SYSTEM}]
    for s in shots:
        msgs += [{"role": "user", "content": _user(s)}, {"role": "assistant", "content": s["label"]}]
    msgs.append({"role": "user", "content": _user(row)})
    return msgs


def parse_label(text):
    if not isinstance(text, str):
        return None
    t = re.sub(r"[^a-z]+", "_", text.lower()).strip("_")
    if t in LABELS:
        return t
    t = t.replace("_", "")
    for l in LABELS:
        if t == l.replace("_", ""):
            return l
    return None


def usd_per_task_selfserved(gpu, s_per_task):
    return GPU_USD_PER_HR[gpu] * s_per_task / 3600


def usd_per_task_hosted(model, in_tok, out_tok):
    i, o = CLAUDE_USD_PER_MTOK[model]
    return (in_tok * i + out_tok * o) / 1e6


def usd_per_passed(usd_per_task, accuracy):
    return float("inf") if accuracy == 0 else usd_per_task / accuracy


def score(golds, preds):
    n = len(golds)
    acc = sum(g == p for g, p in zip(golds, preds)) / n if n else 0.0
    conf = {g: {p: 0 for p in LABELS + [None]} for g in LABELS}
    for g, p in zip(golds, preds):
        conf.setdefault(g, {})
        conf[g][p] = conf[g].get(p, 0) + 1
    f1 = {}
    for l in LABELS:
        tp = sum(g == l and p == l for g, p in zip(golds, preds))
        fp = sum(g != l and p == l for g, p in zip(golds, preds))
        fn = sum(g == l and p != l for g, p in zip(golds, preds))
        f1[l] = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    # drop zero-count None column for cleanliness; keep None if used
    for g in conf:
        if not conf[g].get(None):
            conf[g].pop(None, None)
    return {"acc": acc, "f1": f1, "confusion": conf}


def validate_action(a):
    if not isinstance(a, dict):
        raise ValueError("action must be a dict")
    if a.get("action") not in ("eval", "finetune", "stop"):
        raise ValueError(f"bad action: {a.get('action')!r}")
    c = a.get("config")
    if not isinstance(c, dict):
        raise ValueError("config must be a dict")
    if c.get("model") not in ("qwen2.5-1.5b", "qwen2.5-3b", "qwen2.5-7b"):
        raise ValueError(f"bad model: {c.get('model')!r}")
    if c.get("adapter") is not None and not isinstance(c["adapter"], str):
        raise ValueError("adapter must be str or null")
    if c.get("shots", 0) not in (0, 3, 6):
        raise ValueError("shots must be 0, 3 or 6")
    n = c.get("n_train", 2000)
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise ValueError("n_train must be a positive int")
    if not isinstance(a.get("reason"), str) or not a["reason"].strip():
        raise ValueError("reason must be a non-empty string")
    return a
