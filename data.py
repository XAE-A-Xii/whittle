"""ContractNLI -> data/train.jsonl (balanced) + data/test.jsonl (100 stratified). Source: official contract-nli.zip."""
import json, os, random, urllib.request, zipfile
from collections import Counter

URL = "https://stanfordnlp.github.io/contract-nli/resources/contract-nli.zip"
RAW, MAXC, CTX = "data/raw", 1500, 400
LAB = {"Entailment": "entailment", "Contradiction": "contradiction", "NotMentioned": "not_mentioned"}

def rows(split, rng):
    d = json.load(open(f"{RAW}/contract-nli/{split}.json"))
    for doc in d["documents"]:
        t, sp = doc["text"], doc["spans"]
        for nda, a in doc["annotation_sets"][0]["annotations"].items():
            lab = LAB[a["choice"]]
            if a["spans"]:
                s = max(0, sp[min(a["spans"])][0] - CTX)
                e = min(len(t), sp[max(a["spans"])][1] + CTX)
                e = min(e, s + MAXC)  # ponytail: very long evidence gets truncated at 1500
            else:  # seeded random window
                s = rng.randrange(max(1, len(t) - MAXC)); e = s + MAXC
            yield {"id": f"{doc['id']}_{nda}", "premise": t[s:e].strip(), "hypothesis": d["labels"][nda]["hypothesis"], "label": lab}

def balance(rs, n_per, rng):
    by = {l: [r for r in rs if r["label"] == l] for l in LAB.values()}
    out = [r for l in by for r in rng.sample(by[l], min(n_per, len(by[l])))]
    rng.shuffle(out); return out

def write(path, rs):
    open(path, "w").write("".join(json.dumps(r) + "\n" for r in rs))

if __name__ == "__main__":
    os.makedirs(RAW, exist_ok=True)
    if not os.path.exists(f"{RAW}/contract-nli/train.json"):
        urllib.request.urlretrieve(URL, f"{RAW}/c.zip"); zipfile.ZipFile(f"{RAW}/c.zip").extractall(RAW)
    rng = random.Random(0)
    # train+dev pooled: train alone has too few contradictions for a balanced 2000+; dev is disjoint from test
    pool = list(rows("train", rng)) + list(rows("dev", rng))
    print("pool", Counter(r["label"] for r in pool))
    train = balance(pool, min(Counter(r["label"] for r in pool).values()), rng)
    test = balance(list(rows("test", rng)), 34, rng)[:100]  # 34/34/34 then cut to 100
    write("data/train.jsonl", train); write("data/test.jsonl", test)
    for n, rs in (("train", train), ("test", test)):
        print(n, len(rs), Counter(r["label"] for r in rs), "avg premise", sum(len(r["premise"]) for r in rs) // len(rs))
