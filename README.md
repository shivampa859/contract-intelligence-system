# AI-Powered Contract Intelligence & Legal Document Analysis System

A modular Python & Streamlit application using **PyMuPDF**, **LangChain**, **Sentence Transformers (BGE)**, **ChromaDB**, and **Google Gemini** for contract ingestion, grounded Q&A (RAG), summarization, key-information extraction, and two-contract comparison.

> **Disclaimer:** This application is intended to assist with contract understanding and information retrieval. It does not provide legal advice or replace professional legal review.

## Setup

1. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Configure environment variables:
   ```bash
   copy .env.example .env
   ```
   Set `GEMINI_API_KEY` in `.env`.

4. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```
