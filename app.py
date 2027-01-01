"""Streamlit UI for the AI-Powered Contract Intelligence System."""

import streamlit as st

from config.settings import LEGAL_DISCLAIMER, PROCESSED_DIR, UPLOADS_DIR
from embeddings.embedding_generator import embed_texts
from ingestion.chunking import chunk_pages
from ingestion.document_loader import load_pdf_pages
from ingestion.preprocessing import preprocess_pages
from rag.rag_pipeline import (
    answer_question,
    get_chat_size_stats,
    summarize_chat_for_branch,
)
from services.chat_memory import (
    append_message,
    branch_conversation_with_summary,
    create_conversation,
    delete_conversation,
    format_doc_prefix,
    generate_short_title,
    get_conversation,
    get_messages,
    get_next_sequential_title,
    list_conversations,
    rename_conversation,
    short_doc_name,
)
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


def _render_sources(sources: list[dict]) -> None:
    """Render retrieved source chunks inside an expander."""
    if not sources:
        return
    with st.expander("Retrieved Source Chunks"):
        for src in sources:
            meta = src.get("metadata", {})
            st.markdown(
                f"**{format_citation(meta.get('document_name', 'Unknown'), meta.get('page_number', 0))}** "
                f"(score: {src.get('score', 'N/A')})"
            )
            st.write(src.get("text", ""))
            st.divider()


with st.sidebar:
    st.header("Chat History")
    st.session_state.setdefault("active_chat_id", None)
    st.session_state.setdefault("summary_chat_map", {})
    if st.button("New Chat", type="primary", use_container_width=True):
        st.session_state["active_chat_id"] = None
        st.session_state["summary_chat_map"] = {}
        st.rerun()

    filter_map = {
        "All": None,
        "Q&A": "qa",
        "Summaries": "summary",
        "Comparisons": "comparison",
    }
    selected_filter_label = st.segmented_control(
        "Filter",
        options=list(filter_map.keys()),
        default="All",
        label_visibility="collapsed",
        key="chat_type_filter",
    )
    selected_filter = filter_map.get(selected_filter_label or "All")

    all_conversations = list_conversations()
    all_conv_ids = [c["id"] for c in all_conversations]
    if st.session_state["active_chat_id"] not in all_conv_ids:
        st.session_state["active_chat_id"] = None

    conversations = list_conversations(chat_type=selected_filter)
    if not conversations:
        st.caption("No saved chats yet.")

    for conv in conversations:
        cid = conv["id"]
        title = conv["title"]
        is_active = cid == st.session_state["active_chat_id"]
        col_title, col_menu = st.columns([0.82, 0.18])

        with col_title:
            if st.button(
                title,
                key=f"select_chat_{cid}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                st.session_state["active_chat_id"] = cid
                st.rerun()

        with col_menu:
            with st.popover("⋮", use_container_width=True):
                new_title = st.text_input("Rename", value=title, key=f"rename_input_{cid}")
                if st.button("Save", key=f"rename_save_{cid}", use_container_width=True):
                    rename_conversation(cid, new_title)
                    st.rerun()
                if st.button("Delete", key=f"delete_chat_{cid}", use_container_width=True):
                    delete_conversation(cid)
                    if st.session_state.get("active_chat_id") == cid:
                        st.session_state["active_chat_id"] = None
                    st.rerun()

    st.divider()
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

    active_chat_id = st.session_state.get("active_chat_id")
    history = get_messages(active_chat_id) if active_chat_id else []
    for msg in history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                _render_sources(msg.get("sources", []))

    if active_chat_id and get_chat_size_stats(history)["near_limit"]:
        with st.container(border=True):
            col_warn, col_branch = st.columns([0.72, 0.28])
            col_warn.warning("Chat is getting long — Create New Branch?")
            if col_branch.button("Create New Branch", type="primary", use_container_width=True):
                with st.spinner("Summarizing conversation for new branch..."):
                    branch_summary = summarize_chat_for_branch(history)
                    new_branch_id = branch_conversation_with_summary(active_chat_id, branch_summary)
                st.session_state["active_chat_id"] = new_branch_id
                st.rerun()

    prompt = st.chat_input(
        "Ask a question about your contracts (e.g., What are the termination conditions?)",
        disabled=not docs,
    )
    if prompt:
        if active_chat_id is None:
            doc_prefix = format_doc_prefix(scope_names)
            short_prompt = (
                generate_short_title(prompt, max_words=4, max_chars=24)
                if doc_prefix
                else generate_short_title(prompt)
            )
            chat_title = f"{doc_prefix} · {short_prompt}" if doc_prefix else short_prompt
            active_chat_id = create_conversation(title=chat_title, chat_type="qa")
            st.session_state["active_chat_id"] = active_chat_id
            prior_history = []
        else:
            prior_history = get_messages(active_chat_id)

        append_message(active_chat_id, "user", prompt)
        with st.chat_message("user"):
            st.markdown(prompt)

        selected_ids = [doc_options[n] for n in scope_names] or None
        with st.chat_message("assistant"):
            with st.spinner("Searching contracts and generating answer..."):
                result = answer_question(
                    prompt,
                    doc_ids=selected_ids,
                    chat_history=prior_history,
                )
            st.markdown(result["answer"])
            _render_sources(result["sources"])
        append_message(active_chat_id, "assistant", result["answer"], sources=result["sources"])
        st.rerun()

def _get_or_create_summary_chat(contract_id: str, contract_name: str) -> str:
    """Return the shared summary conversation ID for a contract, creating one if needed."""
    summary_map: dict[str, str] = st.session_state.setdefault("summary_chat_map", {})
    existing_id = summary_map.get(contract_id)
    if existing_id and get_conversation(existing_id):
        return existing_id
    base_title = f"Summary · {short_doc_name(contract_name)}"
    new_id = create_conversation(
        title=get_next_sequential_title(base_title),
        chat_type="summary",
    )
    summary_map[contract_id] = new_id
    return new_id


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
            summary_cid = _get_or_create_summary_chat(selected_id, selected_name)
            append_message(summary_cid, "user", f"Generate Summary: {selected_name}")
            append_message(summary_cid, "assistant", f"### Executive Summary\n\n{res['summary']}")
            st.session_state["active_chat_id"] = summary_cid
            st.rerun()

        if col_b.button("Extract Key Information"):
            with st.spinner("Extracting key contract fields..."):
                res = extract_contract_info(selected_id, selected_name)
            lines = ["### Extracted Contract Information"]
            if res["data"]:
                for field, value in res["data"].items():
                    label = field.replace("_", " ").title()
                    details = value.get("details", "Not specified") if isinstance(value, dict) else value
                    pages_ref = value.get("page_references", []) if isinstance(value, dict) else []
                    lines.append(f"**{label}** (Pages: {pages_ref or 'N/A'})\n\n{details}")
            else:
                lines.append(res["raw"])
            formatted_info = "\n\n".join(lines)
            summary_cid = _get_or_create_summary_chat(selected_id, selected_name)
            append_message(summary_cid, "user", f"Extract Key Information: {selected_name}")
            append_message(summary_cid, "assistant", formatted_info)
            st.session_state["active_chat_id"] = summary_cid
            st.rerun()

        mapped_cid = st.session_state.get("summary_chat_map", {}).get(selected_id)
        if mapped_cid:
            for msg in get_messages(mapped_cid):
                if msg["role"] == "assistant":
                    st.markdown(msg["content"])
                    st.divider()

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
                comp_base = f"Compare · {format_doc_prefix([name_a, name_b], comparison=True)}"
                comp_cid = create_conversation(
                    title=get_next_sequential_title(comp_base),
                    chat_type="comparison",
                )
                append_message(comp_cid, "user", f"Compare {name_a} vs {name_b}")
                append_message(comp_cid, "assistant", res["comparison"])
                st.session_state["active_chat_id"] = comp_cid
                st.rerun()

        active_conv = (
            get_conversation(st.session_state["active_chat_id"])
            if st.session_state.get("active_chat_id")
            else None
        )
        if active_conv and active_conv.get("chat_type") == "comparison":
            for msg in get_messages(active_conv["id"]):
                if msg["role"] == "assistant":
                    st.markdown(msg["content"])
