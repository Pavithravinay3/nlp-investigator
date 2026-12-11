"""
Examiner demo (requirement: upload documents, ask unseen queries, inspect evidence,
compare retrieval strategies). Run:  streamlit run app/streamlit_app.py

TODO (Sat): wire to investigator.pipeline once modules exist.
"""
import streamlit as st

st.set_page_config(page_title="Multi-Document Investigator", layout="wide")
st.title("Multi-Document Investigation System")

with st.sidebar:
    st.header("Add documents")
    uploads = st.file_uploader("HTML, PDF, JSON, TXT", accept_multiple_files=True,
                               type=["html", "htm", "pdf", "json", "txt", "md"])
    if uploads and st.button("Ingest"):
        st.info("TODO: save to data/raw/uploads, run loaders → dedup → NER → incremental index add")

    st.header("Retrieval strategy")
    strategy = st.radio("Strategy", ["auto (router)", "bm25", "dense", "hybrid (RRF)", "graph"])
    compare = st.checkbox("Compare all strategies side by side")

query = st.text_input("Question", placeholder="e.g. How did NVIDIA's data-center revenue change between fiscal 2024 and 2025, and does AMD report a similar trend?")

if query:
    tabs = st.tabs(["Answer", "Evidence", "Contradictions", "Verification", "Strategy comparison"])
    with tabs[0]:
        st.subheader("Supported facts"); st.write("TODO")
        st.subheader("Inferences"); st.write("TODO")
        st.subheader("Missing information / uncertainty"); st.write("TODO")
    with tabs[1]:
        st.write("TODO: retrieved chunks with doc name, form, date, score, highlighted text")
    with tabs[2]:
        st.write("TODO: conflicting statement pairs + label (genuine / period / entity / scope / terminology)")
    with tabs[3]:
        st.write("TODO: each claim → supported / unsupported / no evidence, retries, abstention decision")
    with tabs[4]:
        st.write("TODO: top-k per strategy in columns + router decision explained")
