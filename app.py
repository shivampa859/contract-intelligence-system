"""Streamlit UI for the AI-Powered Contract Intelligence System."""

import streamlit as st

from config.settings import LEGAL_DISCLAIMER, PROCESSED_DIR, UPLOADS_DIR
from embeddings.embedding_generator import embed_texts
from ingestion.chunking import chunk_pages
from ingestion.document_loader import load_pdf_pages
from ingestion.preprocessing import preprocess_pages
from rag.rag_pipeline import answer_question
from services.contract_comparison import compare_contracts
from services.information_extraction import extract_contract_info
from services.summarization import summarize_contract
from utils.helpers import format_citation, save_uploaded_pdf
from vectorstore.chroma_store import (
    add_chunks,
    delete_document,
    document_exists,
    list_documents,
)

st.set_page_config(page_title="Contract Intelligence System", layout="wide")
st.title("AI-Powered Contract Intelligence & Legal Document Analysis")
st.caption(LEGAL_DISCLAIMER)


def _ingest_pdf(uploaded_file) -> str:
    """Save, extract, preprocess, chunk, embed, and index an uploaded PDF."""
    file_bytes = uploaded_file.getvalue()
    doc_id, pdf_path = save_uploaded_pdf(file_bytes, uploaded_file.name, UPLOADS_DIR)

    if document_exists(doc_id):
        return f"Already indexed: {uploaded_file.name}"

    pages = load_pdf_pages(pdf_path, doc_id=doc_id, document_name=uploaded_file.name)
    cleaned_pages = preprocess_pages(pages, save_path=PROCESSED_DIR / f"{doc_id}.json")
    chunks = chunk_pages(cleaned_pages)
    if not chunks:
        return f"No extractable text found in {uploaded_file.name}"

    embeddings = embed_texts([c["text"] for c in chunks])
    count = add_chunks(chunks, embeddings)
    return f"Indexed {uploaded_file.name} ({count} chunks)"


with st.sidebar:
    st.header("Upload Contracts")
    uploaded_files = st.file_uploader(
        "Upload one or more contract PDFs",
        type=["pdf"],
        accept_multiple_files=True,
    )
    if uploaded_files and st.button("Process & Index PDFs", type="primary"):
        for file in uploaded_files:
            with st.spinner(f"Processing {file.name}..."):
                msg = _ingest_pdf(file)
                st.success(msg)

    st.divider()
    st.header("Indexed Contracts")
    docs = list_documents()
    doc_options = {d["document_name"]: d["doc_id"] for d in docs}

    if not docs:
        st.info("No contracts indexed yet.")
        sidebar_selected_name = None
    else:
        sidebar_selected_name = st.selectbox(
            "Choose a contract",
            options=list(doc_options.keys()),
            key="sidebar_selected_doc",
        )
        selected_doc = next(d for d in docs if d["document_name"] == sidebar_selected_name)
        st.caption(f"Pages: {selected_doc['total_pages']} | ID: `{selected_doc['doc_id']}`")
        if st.button("Delete Selected Contract", key="delete_selected_doc"):
            removed_chunks = delete_document(selected_doc["doc_id"])
            st.success(f"Permanently deleted {sidebar_selected_name} ({removed_chunks} vectors).")
            st.rerun()

tab_qa, tab_summary, tab_compare = st.tabs(
    ["Contract Q&A (RAG)", "Summary & Key Info", "Contract Comparison"]
)

with tab_qa:
    st.subheader("Ask Questions About Your Contracts")
    scope_names = st.multiselect(
        "Filter by contract (leave empty to search all)",
        options=list(doc_options.keys()),
    )
    question = st.text_input("Enter your question (e.g., What are the termination conditions?)")
    if st.button("Ask", type="primary", disabled=not (question and docs)):
        selected_ids = [doc_options[n] for n in scope_names] or None
        with st.spinner("Searching contracts and generating answer..."):
            result = answer_question(question, doc_ids=selected_ids)
        st.markdown(result["answer"])
        if result["sources"]:
            with st.expander("Retrieved Source Chunks"):
                for src in result["sources"]:
                    meta = src["metadata"]
                    st.markdown(
                        f"**{format_citation(meta['document_name'], meta['page_number'])}** "
                        f"(score: {src['score']})"
                    )
                    st.write(src["text"])
                    st.divider()

with tab_summary:
    st.subheader("Contract Summarization & Information Extraction")
    if not docs:
        st.info("Upload and index a contract in the sidebar first.")
    else:
        selected_name = st.selectbox("Select a contract", options=list(doc_options.keys()))
        selected_id = doc_options[selected_name]
        col_a, col_b = st.columns(2)

        if col_a.button("Generate Summary", type="primary"):
            with st.spinner("Generating summary..."):
                res = summarize_contract(selected_id, selected_name)
            st.markdown("### Executive Summary")
            st.markdown(res["summary"])

        if col_b.button("Extract Key Information"):
            with st.spinner("Extracting key contract fields..."):
                res = extract_contract_info(selected_id, selected_name)
            st.markdown("### Extracted Contract Information")
            if res["data"]:
                for field, value in res["data"].items():
                    label = field.replace("_", " ").title()
                    details = value.get("details", "Not specified") if isinstance(value, dict) else value
                    pages_ref = value.get("page_references", []) if isinstance(value, dict) else []
                    st.markdown(f"**{label}** (Pages: {pages_ref or 'N/A'})")
                    st.write(details)
            else:
                st.markdown(res["raw"])

with tab_compare:
    st.subheader("Compare Two Contracts")
    if len(docs) < 2:
        st.info("Upload and index at least two contracts to compare them.")
    else:
        names = list(doc_options.keys())
        col1, col2 = st.columns(2)
        name_a = col1.selectbox("Contract A", options=names, index=0)
        name_b = col2.selectbox("Contract B", options=names, index=1)

        if st.button("Compare Contracts", type="primary"):
            if name_a == name_b:
                st.warning("Please select two different contracts.")
            else:
                with st.spinner("Comparing contracts..."):
                    res = compare_contracts(doc_options[name_a], doc_options[name_b])
                st.markdown(res["comparison"])
