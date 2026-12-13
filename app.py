import json, os
import altair as alt, pandas as pd, streamlit as st

st.set_page_config(page_title="AutoTune", layout="wide")
st.markdown("""<style>html,body,[class*=css]{font-size:18px}
.card{border:2px solid #ccc;border-radius:8px;padding:12px 16px;margin:8px 0;background:#fff;color:#111}
.card.ft{border-color:#6a1b9a;background:#f6eefb}.card.scout{border-color:#00796b;background:#e6f4f2}.card.stop{border-color:#1b7f3b;background:#eaf7ee}
.badge{display:inline-block;padding:2px 10px;border-radius:12px;color:#fff;font-weight:700;font-size:14px;margin:0 8px}
.reason{font-size:24px;line-height:1.35;margin:8px 0;font-weight:500}.cfg{font-family:monospace;color:#444}
.met{font-size:17px;font-weight:600}.ok{color:#1b7f3b;font-size:34px;font-weight:800}</style>""", unsafe_allow_html=True)
COL = {"baseline": "#555", "eval": "#1565c0", "finetune": "#6a1b9a", "stop": "#1b7f3b", "scout": "#00796b"}

def load(name):
    p = f"runs/{name}.jsonl"; sample = False
    if not os.path.exists(p) or os.path.getsize(p) == 0:
        p, sample = f"runs/sample_{name}.jsonl", True
    rows = []
    for l in open(p):
        try: rows.append(json.loads(l))
        except ValueError: pass  # partial line mid-write
    return rows, sample

def cfgstr(c):
    if "gpu" in c: return f"{c['gpu']} · {c['vram_gb']:g} GB VRAM budget"
    s = c.get("model", "?") + (f" + LoRA {c['adapter']}" if c.get("adapter") else f", {c.get('shots', 0)}-shot")
    return s

def key(c): return (c.get("model"), c.get("adapter"), c.get("shots"))

st.title("AutoTune — an AutoScientist that builds your sovereign model")

@st.fragment(run_every=2)
def page():
    ex, s1 = load("experiments"); eg, s2 = load("egress")
    if s1 or s2: st.caption("SAMPLE DATA (runs/*.jsonl not found)")
    base = next((r for r in ex if r["kind"] == "baseline" and r.get("acc") is not None), None)
    bacc = base["acc"] if base else 0.88
    bar = st.session_state.get("bar", round(bacc - 0.03, 2))
    ran = ex[-1].get("ran_on", "—") if ex else "—"
    st.markdown(f"**Task:** ContractNLI NDA triage (100 test examples) &nbsp;·&nbsp; **User:** in-house legal ops lead  \n"
                f"**Inference runs on:** {ran} &nbsp;·&nbsp; **Quality bar:** {bar:.2f} accuracy")

    st.header("Experiment log")
    for r in ex:
        k = r["kind"]
        if k == "scout":
            sc = r.get("scout") or {}
            st.markdown(f"""<div class="card scout"><b>#{r['id']}</b><span class=badge style="background:{COL['scout']}">SCOUT</span>
<span class=cfg>{cfgstr(r['config'])}</span><div class=reason>{r['reason']}</div></div>""", unsafe_allow_html=True)
            cs = sc.get("candidates", [])
            if cs:
                sl = sc.get("shortlist", [])
                st.dataframe(pd.DataFrame([{"model": c["hf_id"], "shortlist": "yes" if c["hf_id"] in sl else "", "params (B)": c["params_b"],
                    "fits": "yes" if c["fits"] else "no", "est VRAM (GB)": c["est_vram_gb"], "downloads": c["downloads"],
                    "OpenRouter $/Mtok": c.get("openrouter_usd_per_mtok")} for c in cs]), hide_index=True, use_container_width=True)
                st.caption(f"Deployed and evaluable now: {', '.join(sc.get('deployed') or []) or 'none'}. {sc.get('note', '')} "
                           f"VRAM est = params x 2 GB (bf16) x 1.2. OpenRouter = average of input/output price, hosted-cost signal.")
            continue
        cls = "ft" if k == "finetune" else "stop" if k == "stop" else ""
        m = ""
        if r.get("acc") is not None:
            f1 = r.get("f1") or {}
            m = (f"acc <b>{r['acc']:.2f}</b> · F1 " + " / ".join(f"{n[:4]} {v:.2f}" for n, v in f1.items())
                 + f" · {r['s_per_task']:.2f} s/task · ${r['usd_per_passed']:.6f}/passed task")
        note = f"<div class=cfg>{r['note']}</div>" if r.get("note") else ""
        st.markdown(f"""<div class="card {cls}"><b>#{r['id']}</b><span class=badge style="background:{COL.get(k,'#333')}">{k.upper()}</span>
<span class=cfg>{cfgstr(r['config'])}</span><div class=reason>{r['reason']}</div><div class=met>{m or 'Result: see next record'}</div>{note}</div>""", unsafe_allow_html=True)

    # resolve chosen model's metrics (stop record may carry nulls)
    stop = next((r for r in reversed(ex) if r["kind"] == "stop"), None)
    ev = [r for r in ex if r.get("acc") is not None]
    chosen = None
    if stop:
        chosen = stop if stop.get("acc") is not None else next((r for r in reversed(ev) if key(r["config"]) == key(stop["config"])), None)

    st.header("Quality vs cost")
    if ev:
        df = pd.DataFrame([{"label": cfgstr(r["config"]), "acc": r["acc"], "k": r["usd_per_passed"] * 1000,
                            "kind": "hosted baseline" if r["kind"] == "baseline" else "self-served"} for r in ev])
        pts = alt.Chart(df).mark_point(size=160, filled=True).encode(
            x=alt.X("k:Q", scale=alt.Scale(type="log"), title="$ per 1,000 passed tasks (log)"),
            y=alt.Y("acc:Q", scale=alt.Scale(domain=[0.4, 1]), title="accuracy"),
            color=alt.Color("kind:N", scale=alt.Scale(domain=["hosted baseline", "self-served"], range=["#d84315", "#1565c0"])),
            shape=alt.Shape("kind:N", scale=alt.Scale(domain=["hosted baseline", "self-served"], range=["square", "circle"])),
            tooltip=["label", "acc", "k"])  # shape + color: identity never color-alone
        txt = pts.mark_text(align="left", dx=10, dy=-8, fontSize=13).encode(text="label:N")
        rule = alt.Chart(pd.DataFrame({"y": [bar]})).mark_rule(strokeDash=[6, 4], color="#222").encode(y="y:Q")
        layers = pts + txt + rule
        if chosen:
            cd = pd.DataFrame([{"acc": chosen["acc"], "k": chosen["usd_per_passed"] * 1000, "s": "★"}])
            layers += alt.Chart(cd).mark_text(fontSize=36, color="#1b7f3b", dy=1).encode(x="k:Q", y="acc:Q", text="s:N")
        st.altair_chart(layers.properties(height=380), use_container_width=True)
        st.caption("Dashed line = quality bar. ★ = chosen model.")

    st.header("Ledger: chosen model vs Claude")
    if chosen and base:
        def row(n, r): return {"model": n, "accuracy": r["acc"], "s/task": r["s_per_task"], "$/task": r["usd_per_task"],
                               "$/passed task": r["usd_per_passed"], "$ per 1,000 passed": r["usd_per_passed"] * 1000}
        t = pd.DataFrame([row("Claude (hosted baseline)", base), row("Chosen: " + cfgstr(chosen["config"]), chosen)])
        sav = 1 - chosen["usd_per_passed"] / base["usd_per_passed"]
        t["savings vs Claude"] = ["—", f"{sav:.0%}"]
        st.dataframe(t, hide_index=True, use_container_width=True)
        st.caption("local $/task = GPU $/hr × s/task ÷ 3600 · hosted $/task = tokens × published price · $/passed task = $/task ÷ accuracy")
    else:
        st.info("Waiting for baseline and stop record.")

    st.header("Egress log")
    mod = lambda x: x["dest"].endswith("modal.run")
    leaked = sum(x["bytes"] for x in eg if x.get("contains_client_text") and not mod(x) and x["purpose"] != "hosted_baseline")
    st.markdown(f"<div class=ok>Client text sent to third parties: {leaked} bytes</div>", unsafe_allow_html=True)
    st.caption("Excludes our own Modal deployment. hosted_baseline traffic is public benchmark data, not client data.")
    if eg:
        df = pd.DataFrame(eg)
        df["note"] = [("public benchmark data, not client data" if x["purpose"] == "hosted_baseline"
                       else "own deployment" if mod(x) else "metrics only") for x in eg]
        df["fields"] = df["fields"].map(", ".join)
        st.dataframe(df, hide_index=True, use_container_width=True)

st.sidebar.header("Settings")
_b = next((r for r in load("experiments")[0] if r["kind"] == "baseline" and r.get("acc") is not None), None)
st.sidebar.slider("Quality bar (accuracy)", 0.0, 1.0, round((_b["acc"] if _b else 0.88) - 0.03, 2), 0.01, key="bar",
                  help="Default = hosted baseline accuracy − 0.03")
page()
