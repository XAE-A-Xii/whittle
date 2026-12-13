"""Scout open-weight models that fit a GPU budget. Only public metadata is fetched; no client text leaves."""
import argparse, hashlib, json, os, re, concurrent.futures as cf, urllib.request, urllib.parse

CACHE = "runs/scout_cache"
HF = "https://huggingface.co/api/models"
OR = "https://openrouter.ai/api/v1/models"
SEARCHES = ["Instruct", "qwen2.5", "llama-3.2", "gemma", "phi", "mistral"]
DEPLOYED = {"qwen2.5-1.5b": 1.5, "qwen2.5-3b": 3.0, "qwen2.5-7b": 7.6}
HF_OF = {"qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B-Instruct", "qwen2.5-3b": "Qwen/Qwen2.5-3B-Instruct", "qwen2.5-7b": "Qwen/Qwen2.5-7B-Instruct"}
OPEN = ("apache-2.0", "mit", "llama", "gemma", "qwen", "openrail")
ORGS = {"Qwen", "meta-llama", "google", "microsoft", "mistralai", "ibm-granite", "allenai", "HuggingFaceTB"}
BAD = re.compile(r"coder|math|smol|awq|gptq|gguf|fp8|bnb|mlx|int[48]|4bit|8bit|onnx|base$|-base|eagle|draft|guard|vision|-vl|embed|reward", re.I)
egress = []; sources = []

def get(url):
    """GET json with disk cache; logs egress (URL only, never client text)."""
    os.makedirs(CACHE, exist_ok=True)
    f = f"{CACHE}/{hashlib.md5(url.encode()).hexdigest()}.json"
    sources.append(url)
    host = urllib.parse.urlparse(url).netloc
    egress.append({"dest": host, "bytes": len(url), "fields": ["url_query_only"], "contains_client_text": False})
    if os.path.exists(f):  # cached: response replayed from disk, request originally logged above
        return json.load(open(f))
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "autotune-scout"}), timeout=20) as r:
        raw = r.read()
    open(f, "wb").write(raw)
    return json.loads(raw)

def params_from_name(n):
    m = re.search(r"(\d+(?:\.\d+)?)\s*[bB]\b", n.split("/")[-1].replace("-", " ").replace("_", " "))
    return float(m.group(1)) if m else None

def detail(mid):
    try:
        d = get(f"{HF}/{mid}"); tot = (d.get("safetensors") or {}).get("total")
        return (tot / 1e9 if tot else params_from_name(mid)), d
    except Exception:
        return params_from_name(mid), {}

def lic(tags):
    return next((t[8:] for t in tags if t.startswith("license:")), "unknown")

def norm(s): return re.sub(r"[^a-z0-9.]", "", s.lower().replace("-instruct", "").replace("-it", ""))

def scout(gpu="A10G", vram_gb=24, task="NDA clause classification (ContractNLI)", k=6):
    egress.clear(); sources.clear()
    listed = {}
    for q in SEARCHES:
        try:
            for m in get(f"{HF}?filter=text-generation&sort=downloads&limit=50&search={q}"):
                listed[m["id"]] = m
        except Exception as e:
            print("HF search failed:", q, e)
    pool = [m for m in listed.values() if not BAD.search(m["id"]) and m["id"].split("/")[0] in ORGS
            and re.search(r"instruct|-it$|chat", m["id"], re.I)]
    pool = [m for m in pool if lic(m.get("tags", [])).startswith(OPEN)]
    pool = sorted(pool, key=lambda m: -m["downloads"])[:40]
    with cf.ThreadPoolExecutor(8) as ex:
        det = list(ex.map(detail, [m["id"] for m in pool]))
    try:
        orm = {norm(m["id"].split("/", 1)[1].split(":")[0]): m for m in get(OR)["data"] if ":" not in m["id"]}
    except Exception:
        orm = {}
    cands = []
    for m, (p, _) in zip(pool, det):
        if not p: continue
        est = round(p * 2 * 1.2, 1)
        o = orm.get(norm(m["id"].split("/")[1]))
        price = round((float(o["pricing"]["prompt"]) + float(o["pricing"]["completion"])) / 2 * 1e6, 3) if o else None
        recent = m.get("createdAt", "")[:4] >= "2025"
        cands.append({"hf_id": m["id"], "params_b": round(p, 2), "fits": est <= vram_gb, "est_vram_gb": est,
                      "downloads": m["downloads"], "license": lic(m["tags"]), "openrouter_usd_per_mtok": price,
                      "_rank": m["downloads"] * (1 if recent else 0.4),
                      "why": f"{m['downloads']/1e6:.1f}M downloads, {'2025+' if recent else 'older'} family, "
                             + (f"needs ~{est} GB of {vram_gb:g}" if est <= vram_gb else f"too big: ~{est} GB > {vram_gb:g}")})
    cands.sort(key=lambda c: (not c["fits"], -c["_rank"]))
    for c in cands: c.pop("_rank")
    fit = [c for c in cands if c["fits"]]
    short = [c["hf_id"] for c in fit[:k]]
    # deployed: keys in shortlist, else nearest-size deployed key that fits
    dep = [key for key, hf in HF_OF.items() if hf in short]
    if not dep:
        ok = [key for key, p in DEPLOYED.items() if p * 2.4 <= vram_gb]
        dep = ok[-1:] or []
    return {"vram_gb": vram_gb, "gpu": gpu, "task": task, "candidates": cands[:max(k * 2, 12)], "shortlist": short,
            "deployed": dep,
            "note": "V1 can only evaluate pre-deployed models (qwen2.5-1.5b/3b/7b). Any other shortlisted model needs a `modal deploy` (~3-5 min cold start).",
            "sources": sorted(set(sources)), "egress": list(egress)}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--vram", type=float, default=24); ap.add_argument("--gpu", default="A10G"); ap.add_argument("--k", type=int, default=6)
    a = ap.parse_args(); r = scout(a.gpu, a.vram, k=a.k)
    print(f"{r['gpu']} {r['vram_gb']:g} GB\n{'model':45}{'B':>6}{'fits':>6}{'VRAM':>7}{'downloads':>12}{'OR $/Mtok':>11}")
    for c in r["candidates"]:
        print(f"{c['hf_id']:45}{c['params_b']:6.1f}{'yes' if c['fits'] else 'no':>6}{c['est_vram_gb']:7.1f}{c['downloads']:12,}{(c['openrouter_usd_per_mtok'] if c['openrouter_usd_per_mtok'] is not None else '-'):>11}")
    print("shortlist:", r["shortlist"], "\ndeployed:", r["deployed"], "\n" + r["note"])
    os.makedirs("runs", exist_ok=True); json.dump(r, open("runs/scout.json", "w"), indent=1)
