import math
from ledger import *

for s, want in [("Entailment.", "entailment"), (" NOT_MENTIONED", "not_mentioned"), ("Not mentioned", "not_mentioned"),
                ("NotMentioned", "not_mentioned"), ("contradiction\n", "contradiction"), ("maybe", None), ("", None)]:
    assert parse_label(s) == want, (s, parse_label(s))

# 0.5 s on A10G: 0.99/3600*0.5 ; haiku 1000 in + 10 out: (1000*0.1+10*0.5)/1e6
assert math.isclose(usd_per_task_selfserved("A10G", 0.5), 0.99 * 0.5 / 3600)
assert math.isclose(usd_per_task_hosted("claude-haiku-5-5", 1000, 10), 1.05e-4)
assert usd_per_passed(0.01, 0) == math.inf
assert math.isclose(usd_per_passed(0.01, 0.5), 0.02)

g = ["entailment", "entailment", "contradiction", "not_mentioned"]
p = ["entailment", "contradiction", "contradiction", None]
r = score(g, p)
assert r["acc"] == 0.5 and r["f1"]["entailment"] == 2 / 3 and r["f1"]["not_mentioned"] == 0.0
assert r["confusion"]["entailment"]["contradiction"] == 1 and r["confusion"]["not_mentioned"][None] == 1

m = build_messages({"premise": "P", "hypothesis": "H"}, [{"premise": "p", "hypothesis": "h", "label": "entailment"}])
assert [x["role"] for x in m] == ["system", "user", "assistant", "user"] and m[-1]["content"].endswith("Answer:")

good = {"action": "eval", "config": {"model": "qwen2.5-3b", "adapter": None, "shots": 3, "n_train": 2000}, "reason": "ok"}
assert validate_action(good) is good
for bad in [{"action": "nope", "config": good["config"], "reason": "x"},
            {"action": "eval", "config": {"model": "gpt", "shots": 0}, "reason": "x"},
            {"action": "eval", "config": {"model": "qwen2.5-3b", "shots": 5}, "reason": "x"}]:
    try:
        validate_action(bad)
        raise SystemExit("should reject")
    except ValueError:
        pass
print("check ok")
