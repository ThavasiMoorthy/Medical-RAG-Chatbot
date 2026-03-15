import os
import pickle
import streamlit as st
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from flashrank import Ranker, RerankRequest

# ==========================================
# 🛑 CONFIGURATION
# ==========================================
GROQ_API_KEY = st.secrets["GROQ_API_KEY"]
MODEL_NAME = "llama-3.1-8b-instant"

os.environ["GROQ_API_KEY"] = GROQ_API_KEY
DB_FAISS_PATH = "vectorstore/db_faiss"
CHUNKS_PICKLE_PATH = "vectorstore/chunks.pkl"
CHAT_HISTORY_LIMIT = 5

# ==========================================
# PAGE CONFIG
# ==========================================
st.set_page_config(page_title="Medical RAG Chatbot", page_icon="🏥", layout="wide")
st.title("🏥 Medical RAG Chatbot")


# ==========================================
# SIDEBAR
# ==========================================
with st.sidebar:
    st.header("⚙️ System Info")
    st.markdown(f"**Model:** `{MODEL_NAME}`")
    st.markdown(f"**Vector DB:** FAISS")
    st.markdown(f"**Search:** Hybrid (FAISS + BM25)")
    st.markdown(f"**Reranker:** FlashRank")
    st.markdown(f"**Memory:** Last {CHAT_HISTORY_LIMIT} turns")
    st.markdown("---")
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

# ==========================================
# SESSION STATE
# ==========================================
if "messages" not in st.session_state:
    st.session_state.messages = []

# ==========================================
# CUSTOM HYBRID RETRIEVAL + RERANKING
# ==========================================
def hybrid_retrieve_and_rerank(query, faiss_retriever, bm25_retriever, ranker, top_n=5):
    """
    1) Retrieve from FAISS (semantic) and BM25 (keyword)
    2) Merge & deduplicate
    3) Rerank with FlashRank cross-encoder
    4) Return top_n results
    """
    # Get candidates from both retrievers
    faiss_docs = faiss_retriever.invoke(query)
    bm25_docs = bm25_retriever.invoke(query)

    # Merge and deduplicate (by page_content)
    seen = set()
    merged_docs = []
    for doc in faiss_docs + bm25_docs:
        content_hash = hash(doc.page_content)
        if content_hash not in seen:
            seen.add(content_hash)
            merged_docs.append(doc)

    if not merged_docs:
        return []

    # Rerank with FlashRank
    rerank_passages = [
        {"id": i, "text": doc.page_content, "meta": doc.metadata}
        for i, doc in enumerate(merged_docs)
    ]
    rerank_request = RerankRequest(query=query, passages=rerank_passages)
    rerank_results = ranker.rerank(rerank_request)

    # Map back to LangChain Document objects with relevance scores
    reranked_docs = []
    for result in rerank_results[:top_n]:
        idx = result["id"]
        doc = merged_docs[idx]
        doc.metadata["relevance_score"] = result["score"]
        reranked_docs.append(doc)

    return reranked_docs

# ==========================================
# LOAD RAG COMPONENTS (cached)
# ==========================================
@st.cache_resource(show_spinner="🔄 Loading knowledge base, embeddings & reranker...")
def load_rag_components():
    try:
        if not os.path.exists(DB_FAISS_PATH) or not os.path.exists(CHUNKS_PICKLE_PATH):
            return None, None, None, None, None

        # 1. Load embeddings & FAISS
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        vectorstore = FAISS.load_local(DB_FAISS_PATH, embeddings, allow_dangerous_deserialization=True)
        faiss_retriever = vectorstore.as_retriever(search_kwargs={"k": 10})

        # 2. Load chunks for BM25
        with open(CHUNKS_PICKLE_PATH, "rb") as f:
            chunks = pickle.load(f)
        bm25_retriever = BM25Retriever.from_documents(chunks)
        bm25_retriever.k = 10

        # 3. FlashRank reranker
        ranker = Ranker(model_name="ms-marco-MultiBERT-L-12", cache_dir="./flashrank_cache")

        # 4. LLM
        llm = ChatGroq(model_name=MODEL_NAME, temperature=0.1)

        return faiss_retriever, bm25_retriever, ranker, llm, len(chunks)

    except Exception as e:
        st.error(f"Error loading system: {e}")
        return None, None, None, None, None

faiss_retriever, bm25_retriever, ranker, llm, chunk_count = load_rag_components()

if faiss_retriever and llm:
    with st.sidebar:
        st.success(f"✅ Loaded {chunk_count} chunks")

    # ==========================================
    # CHAT INTERFACE
    # ==========================================
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Ask a question about your medical documents..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            try:
                # Build chat history string from recent turns
                recent_history = st.session_state.messages[-(CHAT_HISTORY_LIMIT * 2):-1]
                chat_history_str = ""
                if recent_history:
                    history_lines = []
                    for msg in recent_history:
                        role = "User" if msg["role"] == "user" else "Assistant"
                        history_lines.append(f"{role}: {msg['content']}")
                    chat_history_str = "\n".join(history_lines)

                # Hybrid retrieve + rerank
                with st.spinner("🔍 Searching with Hybrid Search + Reranking..."):
                    retrieved_docs = hybrid_retrieve_and_rerank(
                        prompt, faiss_retriever, bm25_retriever, ranker, top_n=5
                    )

                if not retrieved_docs:
                    st.warning("No relevant documents found for your query.")
                    st.stop()

                context_str = "\n\n".join(doc.page_content for doc in retrieved_docs)

                # System prompt with chat history
                system_prompt = (
                    "You are a highly knowledgeable and precise medical AI assistant.\n"
                    "Use the following pieces of retrieved context to answer the user's question.\n"
                    "If the answer is not contained within the context, state clearly that you don't know based on the provided documents.\n"
                    "Do not provide standalone medical advice outside of what is supported by the documents.\n"
                    "Always maintain a professional and objective tone.\n\n"
                )

                if chat_history_str:
                    system_prompt += (
                        "Here is the recent conversation history for context:\n"
                        f"{chat_history_str}\n\n"
                    )

                system_prompt += f"Retrieved Context:\n{context_str}"

                prompt_template = ChatPromptTemplate.from_messages([
                    ("system", system_prompt),
                    ("human", "{input}"),
                ])

                chain = prompt_template | llm | StrOutputParser()

                with st.spinner("💡 Generating response..."):
                    answer = chain.invoke({"input": prompt})

                    response_container = st.container()
                    response_container.markdown(answer)

                    if retrieved_docs:
                        with response_container.expander(f"📄 View Source Documents ({len(retrieved_docs)} retrieved & reranked)"):
                            for idx, doc in enumerate(retrieved_docs):
                                src = doc.metadata.get('source', 'Unknown')
                                page = doc.metadata.get('page', 'N/A')
                                score = doc.metadata.get('relevance_score', None)
                                score_str = f" | Relevance: **{score:.4f}**" if score else ""
                                st.markdown(f"**Source {idx+1}:** `{src}` (Page {page}){score_str}")
                                st.caption(f'"{doc.page_content[:300]}..."')
                                if idx < len(retrieved_docs) - 1:
                                    st.divider()

                st.session_state.messages.append({"role": "assistant", "content": answer})
            except Exception as e:
                st.error(f"An error occurred: {str(e)}")
else:
    st.error("❌ Knowledge Base Not Found!")
    st.info("The FAISS database and/or chunks pickle could not be loaded.")
    st.code("Step 1: python ingest.py\nStep 2: streamlit run app.py", language="bash")
