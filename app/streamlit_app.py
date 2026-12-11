"""
Examiner demo: upload documents, ask unseen questions, inspect evidence, compare retrieval strategies.
Run:  streamlit run app/streamlit_app.py
"""
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from investigator.pipeline import Investigator  # noqa: E402
from investigator.retrieval.engine import STRATEGIES  # noqa: E402

st.set_page_config(page_title="Multi-Document Investigator", layout="wide")


@st.cache_resource(show_spinner="Loading indexes and models (first time: a few minutes)...")
def get_investigator():
    return Investigator()


inv = get_investigator()
LABEL_TEXT = {"genuine_contradiction": "Genuine contradiction", "different_period": "Different reporting period",
              "different_entity": "Different company", "different_scope": "Different scope / segment",
              "different_terminology": "Different terminology (GAAP vs non-GAAP)"}

# ---------------- sidebar ----------------
with st.sidebar:
    st.header("Add documents")
    files = st.file_uploader("HTML, PDF, JSON, TXT", accept_multiple_files=True,
                             type=["html", "htm", "pdf", "json", "txt", "md"])
    if files and st.button("Ingest"):
        up = ROOT / "data" / "raw" / "uploads"
        up.mkdir(parents=True, exist_ok=True)
        for f in files:
            path = up / f.name
            path.write_bytes(f.getbuffer())
            with st.spinner(f"Processing {f.name} (classify, chunk, dedup, NER)..."):
                res = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_index.py"), "--file", str(path)],
                                     capture_output=True, text=True, cwd=ROOT)
            st.code((res.stdout or res.stderr)[-1500:])
        get_investigator.clear()            # reload engine: only the new chunks get embedded
        st.success("Added incrementally - indexes updated without a rebuild.")
        st.rerun()

    st.header("Settings")
    strategy = st.selectbox("Retrieval strategy", STRATEGIES, index=0,
                            help="auto = router picks / weights the approaches from the question")
    k = st.slider("Evidence passages (top-k)", 3, 20, inv.cfg["retrieval"]["top_k"])
    use_dec = st.checkbox("Decompose complex questions", True)
    use_ver = st.checkbox("Verify claims (NLI + numbers)", True)
    st.caption(f"Chunks indexed: {len(inv.engine.meta):,}")
    st.caption(f"NLI model: {inv.nli.name if inv.nli else 'none (lexical fallback)'}")
    st.caption(f"LLM: {inv.llm.model if getattr(inv.llm, 'available', False) else 'none (extractive answers)'}")

# ---------------- main ----------------
st.title("Multi-Document Investigation System")
st.caption("SEC filings of NVIDIA, AMD, Intel, Microsoft and Apple - facts, conflicts, inferences and gaps, with sources.")
examples = ["Did NVIDIA or AMD grow revenue faster in fiscal 2025?",
            "Who does NVIDIA name as competitors?",
            "What risks does Intel report about its foundry business?",
            "What was Apple's revenue in fiscal 2031?"]
ex = st.selectbox("Example questions", [""] + examples)
question = st.text_input("Question", value=ex)

if question:
    with st.spinner("Decomposing, retrieving, checking contradictions, generating, verifying..."):
        r = inv.ask(question, strategy, k, use_dec, use_ver)
    a = r["answer"]
    tabs = st.tabs(["Answer", f"Evidence ({len(r['evidence'])})", f"Conflicts ({len(r['conflicts'])})",
                    "Verification", "Compare strategies", "Pipeline"])

    def cite(srcs):
        return " ".join(f"`{s}`" for s in srcs)

    with tabs[0]:
        if r["abstained"]:
            st.warning("Not enough verified evidence: the system ABSTAINS from a full answer. "
                       "Only verified statements are shown below.")
        st.subheader("Supported facts")
        for f in a["facts"] or [{"claim": "_none verified_", "sources": []}]:
            st.markdown(f"- {f['claim']} {cite(f['sources'])}")
        st.subheader("Inferences (combine several sources)")
        for f in a["inferences"] or [{"claim": "_none verified_", "sources": []}]:
            st.markdown(f"- {f['claim']} {cite(f['sources'])}")
        st.subheader("Conflicting evidence")
        genuine = [c for c in r["conflicts"] if c["label"] == "genuine_contradiction"]
        st.markdown(f"{len(genuine)} genuine contradiction(s), {len(r['conflicts']) - len(genuine)} explained "
                    "difference(s) - see the *Conflicts* tab.")
        st.subheader("Missing information")
        for m in a["missing"] or ["nothing reported missing"]:
            st.markdown(f"- {m}")
        st.subheader("Uncertainty")
        st.write(a.get("uncertainty") or "-")
        if a.get("unverified"):
            with st.expander(f"{len(a['unverified'])} claim(s) removed by the verifier"):
                for u in a["unverified"]:
                    st.markdown(f"- ~~{u['claim']}~~ - *{u['status']}: {u['reason']}*")

    with tabs[1]:
        for i, e in enumerate(r["evidence"], 1):
            with st.expander(f"E{i} - {e['ticker']} {e['form']} {e['report_date']} | {e['section'][:50]} | score {e['score']}"):
                st.write(e["text"])
                st.caption(f"Source: {e['url'] or e['source_path']}  |  sub-question(s): {'; '.join(e['subqueries'])}")
                if e["also_in"]:
                    st.caption(f"Near-duplicate text also in {len(e['also_in'])} other chunk(s)")

    with tabs[2]:
        if not r["conflicts"]:
            st.info("No conflicting statements found in the retrieved evidence.")
        for c in r["conflicts"]:
            st.markdown(f"**{LABEL_TEXT[c['label']]}** - metric: *{c['metric']}*  "
                        f"(NLI contradiction: {c['nli_contradiction']}, numbers differ: {c['numbers_differ']})")
            col1, col2 = st.columns(2)
            for col, side in ((col1, "a"), (col2, "b")):
                s = c[side]
                col.markdown(f"> {s['sentence']}")
                col.caption(f"{s['entity']} | period {s['period']} | scope {s['scope']} | {s['basis']} | {s['chunk_id']}")
            st.divider()

    with tabs[3]:
        v = r["verification"]
        if v:
            st.metric("Supported claims", f"{v['supported_ratio']:.0%}", help="share of generated claims entailed by their cited evidence")
            st.write(f"Retried with more evidence: **{r['retried']}** - Abstained: **{r['abstained']}**")
            st.dataframe(pd.DataFrame(v["claims"]), width="stretch")
            st.dataframe(pd.DataFrame(v["coverage"]), width="stretch")
        else:
            st.info("Verifier switched off.")

    with tabs[4]:
        st.write("Top results of every retrieval strategy for the same question:")
        cols = st.columns(len(STRATEGIES))
        for col, s in zip(cols, STRATEGIES):
            hits, plan = inv.engine.search(question, s, 5)
            col.markdown(f"**{s}**")
            for h in hits:
                col.caption(f"{h['ticker']} {h['form']} {h['report_date']}")
                col.write(h["text"][:160] + "...")
        st.markdown("**Router decision (auto):**")
        for reason in r["plan"]["reasons"]:
            st.markdown(f"- {reason}")

    with tabs[5]:
        st.write("Sub-questions:", [s["text"] for s in r["subqueries"]])
        st.write("Router:", {k_: r["plan"][k_] for k_ in ("intent", "weights", "years", "entities", "relations")})
        st.write("Timings (s):", r["timings"])
        st.write("Models:", {"NLI": r["nli_model"], "LLM": r["llm_model"]})
