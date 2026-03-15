# 🏥 Medical RAG Chatbot

An advanced **Retrieval-Augmented Generation (RAG)** chatbot built with **Streamlit**, **LangChain**, and **Groq**, designed for querying medical documents.

## ✨ Features

- **Hybrid Search** — Combines FAISS (semantic/dense) + BM25 (keyword/sparse) for best-of-both-worlds retrieval
- **Cross-Encoder Reranking** — FlashRank reranker scores and selects the most relevant chunks
- **Chat Memory** — Maintains conversation history (last 5 turns) for natural follow-up questions
- **Optimized Chunking** — 500-character chunks with medical-specific separators for precise retrieval
- **Source Attribution** — View the exact source documents and relevance scores for every answer

## 🏗️ Architecture

```
User Query
    │
    ├── FAISS Retriever (semantic, top 10)
    │         │
    ├── BM25 Retriever (keyword, top 10)
    │         │
    ├── Merge & Deduplicate
    │         │
    ├── FlashRank Reranker (top 5)
    │         │
    ├── Chat History Injection
    │         │
    └── Groq LLM (llama-3.1-8b-instant)
              │
          ✅ Answer + Sources
```

## 🚀 Setup

### 1. Clone & Install
```bash
git clone https://github.com/ThavasiMoorthy/Medical-RAG-Chatbot.git
cd Medical-RAG-Chatbot
python -m venv venv
venv\Scripts\activate       # Windows
pip install -r requirements.txt
```

### 2. Add Your Documents
Place your PDF/CSV files in the project root and update the file list in `ingest.py`:
```python
PDF_FILES = [
    "guideline.pdf",
    "standard-treatment-guidelines (1).pdf",
    "tripura_gov.pdf",
    "train.csv",
]
```

### 3. Run Ingestion (one time)
```bash
python ingest.py
```

### 4. Configure Secrets
Create `.streamlit/secrets.toml`:
```toml
GROQ_API_KEY = "your_groq_api_key_here"
```

### 5. Run the App
```bash
streamlit run app.py
```

## 📁 Project Structure

```
├── app.py                 # Streamlit chat UI with hybrid search + reranking
├── ingest.py              # Document ingestion pipeline
├── requirements.txt       # Python dependencies
├── vectorstore/
│   ├── db_faiss/          # FAISS vector index
│   └── chunks.pkl         # Serialized chunks for BM25
├── .gitignore
└── README.md
```

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| **Frontend** | Streamlit |
| **LLM** | Groq (llama-3.1-8b-instant) |
| **Embeddings** | HuggingFace (all-MiniLM-L6-v2) |
| **Vector DB** | FAISS |
| **Keyword Search** | BM25 |
| **Reranker** | FlashRank |
| **Framework** | LangChain |
