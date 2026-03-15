import os
import pickle
from langchain_community.document_loaders import PyPDFLoader, CSVLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# ==========================================
# 🛑 CONFIGURATION: UPDATE YOUR FILES HERE 🛑
# ==========================================
PDF_FILES = [
    "guideline.pdf",
    "standard-treatment-guidelines (1).pdf",
    "tripura_gov.pdf",
    "train.csv",
]

DB_FAISS_PATH = "vectorstore/db_faiss"
CHUNKS_PICKLE_PATH = "vectorstore/chunks.pkl"

def create_vector_db():
    print("=" * 60)
    print("  Medical RAG — Document Ingestion Pipeline")
    print("=" * 60)
    
    documents = []
    
    # ────────────────────────────────────────────
    # 1. Load Documents
    # ────────────────────────────────────────────
    print("\n📂 Step 1: Loading documents...")
    for f in PDF_FILES:
        if os.path.exists(f):
            print(f"  ✓ Loading {f}...")
            try:
                if f.lower().endswith(".csv"):
                    loader = CSVLoader(file_path=f, encoding="utf-8")
                else:
                    loader = PyPDFLoader(f)
                documents.extend(loader.load())
            except Exception as e:
                print(f"  ✗ Error loading {f}: {e}")
        else:
            print(f"  ⚠ File '{f}' not found! Skipping...")

    if not documents:
        print("\n❌ No documents loaded. Please check your file paths.")
        return

    print(f"\n  Total pages/rows loaded: {len(documents)}")

    # ────────────────────────────────────────────
    # 2. Better Chunking
    # ────────────────────────────────────────────
    print("\n✂️  Step 2: Splitting text with improved chunking strategy...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,           # Smaller chunks → more precise retrieval
        chunk_overlap=100,        # Decent overlap to avoid losing context
        separators=[
            "\n\n",              # Paragraph breaks
            "\n",                # Line breaks
            ". ",                # Sentence endings
            "; ",                # Semi-colon separated lists (common in medical docs)
            ", ",                # Comma separated items
            " ",                 # Word boundaries
            "",                  # Character level fallback
        ],
        length_function=len,
        add_start_index=True,
    )
    chunks = text_splitter.split_documents(documents)
    print(f"  Generated {len(chunks)} chunks (chunk_size=500, overlap=100)")

    # ────────────────────────────────────────────
    # 3. Save chunks as pickle (for BM25 at runtime)
    # ────────────────────────────────────────────
    print("\n💾 Step 3: Saving chunks for hybrid search (BM25)...")
    os.makedirs("vectorstore", exist_ok=True)
    with open(CHUNKS_PICKLE_PATH, "wb") as f:
        pickle.dump(chunks, f)
    print(f"  Saved {len(chunks)} chunks to '{CHUNKS_PICKLE_PATH}'")

    # ────────────────────────────────────────────
    # 4. Create Embeddings & FAISS Vector Store
    # ────────────────────────────────────────────
    print("\n🧠 Step 4: Creating embeddings with HuggingFace model...")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    print("\n📦 Step 5: Building FAISS vector database...")
    db = FAISS.from_documents(chunks, embeddings)
    db.save_local(DB_FAISS_PATH)
    print(f"  Saved FAISS index to '{DB_FAISS_PATH}'")

    print("\n" + "=" * 60)
    print(f"  ✅ Ingestion complete!")
    print(f"     • {len(documents)} pages/rows loaded")
    print(f"     • {len(chunks)} chunks created")
    print(f"     • FAISS index saved to '{DB_FAISS_PATH}'")
    print(f"     • Chunks pickle saved to '{CHUNKS_PICKLE_PATH}'")
    print(f"\n  Run: streamlit run app.py")
    print("=" * 60)

if __name__ == "__main__":
    create_vector_db()
