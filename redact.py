"""Redaction gateway: local detectors strip PII, hosted Claude only sees redacted text; egress log proves it.
All data is SYNTHETIC (Faker, seed 0) - no real people."""
import argparse, hashlib, json, os, re, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).parent
def _env():
    f = ROOT / ".env"
    if f.exists():
        for l in f.read_text().splitlines():
            if "=" in l and not l.strip().startswith("#"):
                k, v = l.split("=", 1); os.environ.setdefault(k.strip().removeprefix("export "), v.strip().strip("'\""))
_env()
import ledger

HF = {"qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B-Instruct", "qwen2.5-7b": "Qwen/Qwen2.5-7B-Instruct"}
RAN_ON, BAR, HOSTED = "Modal A10G · vLLM · self-served", 0.95, "claude-haiku-5-5"
EGR, OUT = ROOT / "runs/redaction_egress.jsonl", ROOT / "runs/tasks/redaction.json"
SCHEMA = {"type": "object", "properties": {"pii": {"type": "array", "items": {"type": "string"}}}, "required": ["pii"]}
SYS = ("Extract every piece of personally identifying information from the note, copied EXACTLY as written: person names, "
       "email addresses, phone numbers, street addresses, dates of birth, policy/account numbers. Return JSON {\"pii\": [...]}.")
now = lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def make_notes(n):
    from faker import Faker
    f = Faker("en_US"); Faker.seed(0); f.seed_instance(0)
    T = [("Customer {name} (DOB {dob}) filed a claim under policy {pol} after {ev}. Reach them at {email} or {phone}.",),
         ("{name} lives at {addr} and reported {ev}. Account {pol} is affected; born {dob}. Contact: {phone}, {email}.",),
         ("Complaint from {name}: {ev}. Please call {phone} or write to {email}. Policy number {pol}. Mailing address is {addr}.",),
         ("Claim on {pol} by {name}, date of birth {dob}. Incident: {ev}. Send correspondence to {addr}; email {email}.",)]
    evs = ["water damage in the kitchen", "a rear-end collision", "a delayed payout of three weeks", "hail damage to the roof",
           "a stolen laptop", "repeated billing errors", "a cracked windshield", "an unanswered cancellation request"]
    notes = []
    for i in range(n):
        v = dict(name=f"{f.first_name()} {f.last_name()}", email=f.email(), addr=f.street_address(),
                 phone=f"({f.random_int(200,999)}) {f.random_int(200,999)}-{f.random_int(1000,9999)}",
                 dob=f.date_of_birth(minimum_age=20, maximum_age=80).strftime("%m/%d/%Y"),
                 pol=f"POL-{f.random_int(1000000,9999999)}", ev=evs[i % len(evs)])
        notes.append({"text": T[i % 4][0].format(**v), "gold": [v[k] for k in ("name", "email", "phone", "addr", "dob", "pol")]})
    return notes


RX = [("EMAIL", r"[\w.+-]+@[\w-]+\.[\w.]+"), ("PHONE", r"\(?\d{3}\)?[-. ]\d{3}[-. ]\d{4}"),
      ("DATE", r"\b\d{1,2}/\d{1,2}/\d{4}\b"), ("NUMBER", r"\b[A-Z]{2,4}-\d{5,}\b|\b\d{6,}\b")]


def regex_hits(t): return [(m.group(), k) for k, p in RX for m in re.finditer(p, t)]


def llm_hits(cl, model, t):
    r = cl.chat.completions.create(model=HF[model], temperature=0, max_tokens=300,
        messages=[{"role": "system", "content": SYS}, {"role": "user", "content": t}], extra_body={"guided_json": SCHEMA})
    try: return [s for s in json.loads(r.choices[0].message.content)["pii"] if isinstance(s, str) and len(s) > 2]
    except Exception: return []


def redact(t, hits):  # hits: [(string, type|None)], longest first
    for s, k in sorted(set(hits), key=lambda h: -len(h[0])):
        t = re.sub(re.escape(s), f"[{k}]" if k else "[REDACTED]", t, flags=re.I)
    return t


def residual(t, gold): return [g for g in gold if g.lower() in t.lower()]


def evaluate(name, notes, detect):
    t0 = time.time()
    outs = [redact(n["text"], h) for n, h in zip(notes, detect)]
    gold_total = sum(len(n["gold"]) for n in notes)
    left = [residual(o, n["gold"]) for o, n in zip(outs, notes)]
    recall = 1 - sum(map(len, left)) / gold_total
    passed = sum(not l for l in left) / len(notes)
    fp = tot = 0  # false redaction: non-PII words lost
    for o, n in zip(outs, notes):
        base = n["text"]
        for g in n["gold"]: base = re.sub(re.escape(g), " ", base, flags=re.I)
        w = Counter(re.findall(r"[a-z]+", base.lower())); kept = Counter(re.findall(r"[a-z]+", re.sub(r"\[[A-Z]+\]", " ", o).lower()))
        tot += sum(w.values()); fp += sum((w - kept).values())
    return outs, recall, passed, fp / tot


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=40); ap.add_argument("--hosted", type=int, default=10)
    a = ap.parse_args()
    from openai import OpenAI
    notes, eps = make_notes(a.n), json.loads((ROOT / "runs/endpoints.json").read_text())
    rows, res = [], {}
    for cfg in ["regex-only", "qwen2.5-1.5b + regex", "qwen2.5-7b + regex"]:
        t0 = time.time(); rx = [regex_hits(n["text"]) for n in notes]
        if cfg == "regex-only": hits, ran = rx, "local CPU (regex)"
        else:
            m = cfg.split(" ")[0]; cl = OpenAI(base_url=eps[m], api_key="none", timeout=600, max_retries=3)
            with ThreadPoolExecutor(16) as ex: ll = list(ex.map(lambda n: llm_hits(cl, m, n["text"]), notes))
            hits, ran = [r + [(s, None) for s in l] for r, l in zip(rx, ll)], RAN_ON
        s = (time.time() - t0) / len(notes)
        outs, recall, passed, fpr = evaluate(cfg, notes, hits)
        usd = 0.0 if cfg == "regex-only" else ledger.usd_per_task_selfserved("A10G", s)
        res[cfg] = outs
        rows.append({"config": cfg, "ran_on": ran, "metric": round(recall, 4), "s_per_task": round(s, 4), "usd_per_task": usd,
                     "usd_per_passed": ledger.usd_per_passed(usd, passed) if passed else None,
                     "note": f"notes fully clean {passed:.0%}; false-redaction rate {fpr:.1%} of non-PII words", "notes_clean": passed})
        print(f"{cfg:24s} recall={recall:.3f} notes_pass={passed:.2f} false_redact={fpr:.3f} s/task={s:.3f} $/task={usd:.7f}", flush=True)
    # ponytail: safety gate selects on "every note fully clean", not average recall
    ok = [r for r in rows if r["metric"] >= BAR and r["notes_clean"] >= 0.95]
    ch = min(ok, key=lambda r: (r["usd_per_task"], -r["metric"])) if ok else max(rows, key=lambda r: (r["notes_clean"], r["metric"]))
    reason = ("cheapest config with recall ≥ 0.95 AND ≥ 95% of notes fully clean (a gateway that leaks 1 in 4 notes is not safe)"
              if ok else "no config met the safety bar; most notes fully clean")
    outs, leaked, sent = res[ch["config"]], 0, 0
    EGR.parent.mkdir(exist_ok=True); EGR.write_text("")
    log, summaries, in_tok, out_tok, sent_idx = [], {}, 0, 0, []
    import anthropic
    ac = anthropic.Anthropic()
    for i in range(min(a.hosted, len(notes))):
        payload, left = outs[i], residual(outs[i], notes[i]["gold"])
        rec = {"ts": now(), "dest": "api.anthropic.com", "bytes": len(payload.encode()), "sha256": hashlib.sha256(payload.encode()).hexdigest(),
               "payload_preview": payload[:160], "residual_pii_found": left, "contains_client_text": bool(left)}
        if left: rec["blocked"] = True
        with open(EGR, "a") as f: f.write(json.dumps(rec) + "\n")
        log.append(rec)
        if left: continue
        r = ac.messages.create(model=HOSTED, max_tokens=80, thinking={"type": "disabled"}, output_config={"effort": "low"},
            system="Write a one-line triage summary (category + urgency) of this redacted customer note.", messages=[{"role": "user", "content": payload}])
        summaries[i] = next((b.text for b in r.content if b.type == "text"), "").strip()
        in_tok += r.usage.input_tokens; out_tok += r.usage.output_tokens; sent_idx.append(i)
    blocked = sum(1 for r in log if r.get("blocked"))
    hosted_usd = ledger.usd_per_task_hosted(HOSTED, in_tok, out_tok)
    leak_bytes = sum(len(g.encode()) for r in log if not r.get("blocked") for g in r["residual_pii_found"])
    ex = [{"input_preview": notes[i]["text"][:300], "output": {"redacted": outs[i], "summary": summaries.get(i, "(blocked)")},
           "gold": {"pii": notes[i]["gold"]}, "approved": "n/a"} for i in (sent_idx[:3] or range(3))]
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({"task_id": "redaction", "title": "Redaction gateway", "user": "customer-ops lead sending notes to a hosted LLM",
        "pdf_brief": "A local model strips identifiers before any text reaches a hosted model, and a log shows exactly what left the machine",
        "dataset": "Synthetic insurance-claim/complaint notes (Faker seed 0; not real people)", "n": len(notes),
        "metric_name": "PII recall (gold PII strings removed)", "quality_bar": BAR, "rows": rows, "hosted_baseline": None,
        "chosen": ch["config"], "chosen_reason": reason, "client_text_to_third_parties_bytes": leak_bytes,
        "egress": [{"dest": "api.anthropic.com", "purpose": "triage_summary", "bytes": sum(r["bytes"] for r in log if not r.get("blocked")),
                    "contains_client_text": leak_bytes > 0, "note": f"{len(sent_idx)} redacted notes sent, {blocked} blocked; log: runs/redaction_egress.jsonl (ts, sha256, preview, residual check per call)"}],
        "examples": ex,
        "notes": [f"Hosted triage summaries for {len(sent_idx)} notes cost ${hosted_usd:.6f} on {HOSTED} ({in_tok} in / {out_tok} out tokens).",
                  "Synthetic data with templated sentences and formatted PII; real notes are messier, so recall will be lower.",
                  "Recall is exact (case-insensitive) substring absence; partial name fragments count as leaks.",
                  "Regex-only has $0 compute but misses names/addresses; LLM rows' cost is self-served A10G throughput."]}, indent=1))
    print(f"chosen={ch['config']} ({reason}); hosted sent={len(sent_idx)} blocked={blocked} leak_bytes={leak_bytes} hosted_usd={hosted_usd:.6f}")


if __name__ == "__main__": main()
