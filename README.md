# AI-Powered Contract Intelligence & Legal Document Analysis System

A modular Python & Streamlit application using **PyMuPDF**, **LangChain**, **Sentence Transformers (`BAAI/bge-small-en-v1.5`)**, **ChromaDB**, **SQLite**, and **Google Gemini** for contract ingestion, grounded Q&A (RAG), summarization, key-information extraction, and contract comparison.

> **Disclaimer:** This application is intended to assist with contract understanding and information retrieval. It does not constitute legal advice and should not replace professional legal review.

## Features

- **PDF Ingestion & Page-Level Citations:** Extracts text page-by-page with PyMuPDF (`pymupdf`), normalizes line breaks, chunks with `RecursiveCharacterTextSplitter`, and preserves `[Source: <document_name> | Page <page_number>]` citations.
- **Grounded RAG Q&A:** Embeds chunks locally with `BAAI/bge-small-en-v1.5`, stores vectors in persistent ChromaDB (`hnsw:space: cosine`), supports multi-contract filtering, and displays retrieved source chunks with similarity scores.
- **Summary & Key Info Extraction (Grouped per Contract):** Generates executive summaries and structured JSON key-field extraction (`parties_involved`, `effective_dates`, `payment_terms`, `contract_duration`, `termination_conditions`, `obligations_and_responsibilities`) grouped into one shared `Summary · <ShortDoc>` thread per contract.
- **Contract Comparison:** Compares two uploaded contracts across key dimensions in a clean markdown table (with `<br>` sanitization) and saves each run as a `Compare · <Doc1> vs <Doc2>` thread.
- **Unified SQLite Chat History (`data/chat_history.db`):**
  - Sidebar filter pills (`All`, `Q&A`, `Summaries`, `Comparisons`), clickable short document-prefixed titles, and inline `⋮` **Rename** / **Delete** controls.
  - Empty-chat prevention (conversations are only persisted when the first prompt is submitted).
  - Full-thread redacted RAG context (bounded to a safe character budget) and a **Create New Branch** handoff popup when a conversation grows long.
- **Security & Privacy Guardrails:**
  - In-memory PII detection and masking (`[EMAIL_1]`, `[PHONE_1]`, `[PAN_1]`, `[SSN_1]`, `[BANK_ACCOUNT_1]`) before Gemini calls and before persisting chat messages.
  - Pre-LLM prompt-injection / jailbreak screening, `<contract_excerpt>` untrusted-data delimiters, and output guardrail checks.

## Tech Stack

- **UI:** Streamlit
- **PDF & Text:** PyMuPDF, LangChain Text Splitters
- **Embeddings & Vector Store:** Sentence Transformers (`BAAI/bge-small-en-v1.5`), ChromaDB
- **LLM & Orchestration:** Google Gemini (`langchain-google-genai`, `google-genai`), LangChain Core
- **Persistence:** SQLite (`sqlite3`)

## Setup & Quickstart

1. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   *(If PowerShell execution policy blocks `Activate.ps1`, invoke `.\.venv\Scripts\pip.exe` and `.\.venv\Scripts\streamlit.exe` directly.)*

2. Install dependencies:
   ```powershell
   .\.venv\Scripts\pip.exe install -r requirements.txt
   ```

3. Configure environment variables:
   ```powershell
   copy .env.example .env
   ```
   Set `GEMINI_API_KEY` in `.env`.

4. Run the Streamlit app:
   ```powershell
   .\.venv\Scripts\streamlit.exe run app.py
   ```

## CI/CD

- GitHub Actions workflow in [.github/workflows/ci.yml](.github/workflows/ci.yml) runs on `push` and `pull_request` to `main` (Python 3.13, dependency install, `compileall`, and import smoke check).

## Contributors

- Built and hardened collaboratively by the `contract-intelligence-system` contributors.
