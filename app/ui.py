import pickle
import faiss
import requests
import streamlit as st
from sentence_transformers import SentenceTransformer


# =========================
# PAGE CONFIG
# =========================

st.set_page_config(
    page_title="RAG Assistant",
    page_icon="📚",
    layout="wide",
)


# =========================
# LOAD CSS
# =========================

with open("app/style.css", "r", encoding="utf-8") as f:
    st.markdown(
        f"<style>{f.read()}</style>",
        unsafe_allow_html=True,
    )


# =========================
# LOAD RAG COMPONENTS
# =========================

@st.cache_resource
def load_model():
    return SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )


@st.cache_resource
def load_index():
    return faiss.read_index(
        "data/vector_store.index"
    )


@st.cache_data
def load_chunks():
    with open("data/chunks.pkl", "rb") as f:
        return pickle.load(f)


model = load_model()
index = load_index()
chunks = load_chunks()


# =========================
# HEADER
# =========================

st.markdown(
    """
    <div class="hero">
        <div class="hero-icon">📚</div>
        <div>
            <h1>RAG Assistant</h1>
            <p>Ask questions from your documents</p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# =========================
# SIDEBAR
# =========================

with st.sidebar:

    st.markdown(
        """
        <div class="sidebar-title">
            ⚙️ RAG System
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="status-card">
            <div class="status-dot"></div>
            <div>
                <strong>System Online</strong>
                <br>
                <span>FAISS + Ollama</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")

    st.markdown("### 📊 System Info")

    st.metric("Documents Chunks", len(chunks))
    st.metric("Vector Dimensions", index.d)

    st.markdown("---")

    st.markdown(
        """
        <div class="tech-stack">
            <span>Sentence Transformers</span>
            <span>FAISS</span>
            <span>Ollama</span>
            <span>Llama 3.2 3B</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =========================
# CHAT HISTORY
# =========================

if "messages" not in st.session_state:
    st.session_state.messages = []


# =========================
# DISPLAY CHAT
# =========================

for message in st.session_state.messages:

    if message["role"] == "user":

        st.markdown(
            f"""
            <div class="user-message">
                <div class="message-label">You</div>
                <div>{message["content"]}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    else:

        st.markdown(
            f"""
            <div class="assistant-message">
                <div class="message-label">🤖 RAG Assistant</div>
                <div>{message["content"]}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if message.get("sources"):

            with st.expander("📖 Retrieved Sources"):

                for i, source in enumerate(
                    message["sources"],
                    start=1
                ):
                    st.markdown(
                        f"""
                        <div class="source-card">
                            <strong>Chunk {i}</strong>
                            <p>{source}</p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )


# =========================
# QUESTION INPUT
# =========================

question = st.chat_input(
    "Ask something about your documents..."
)


# =========================
# RAG PIPELINE
# =========================

if question:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question,
        }
    )

    query_embedding = model.encode(
        [question],
        normalize_embeddings=True,
    ).astype("float32")

    distances, indices = index.search(
        query_embedding,
        2,
    )

    retrieved_chunks = []

    for idx in indices[0]:

        chunk = chunks[idx]

        if hasattr(chunk, "page_content"):
            text = chunk.page_content
        else:
            text = str(chunk)

        retrieved_chunks.append(text)

    context = "\n\n".join(
        retrieved_chunks
    )

    prompt = f"""
You are a helpful RAG assistant.

Answer the user's question using ONLY the provided context.

If the answer is not available in the context, say:
"I don't know based on the provided documents."

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

    with st.spinner("Searching documents and generating answer..."):

        try:

            response = requests.post(
                "http://127.0.0.1:11434/api/generate",
                json={
                    "model": "llama3.2:3b",
                    "prompt": prompt,
                    "stream": False,
                },
                timeout=120,
            )

            response.raise_for_status()

            answer = response.json()["response"]

        except requests.exceptions.ConnectionError:

            answer = (
                "⚠️ Could not connect to Ollama. "
                "Make sure Ollama is running."
            )

        except requests.exceptions.Timeout:

            answer = (
                "⚠️ Ollama took too long to respond."
            )

        except Exception as e:

            answer = f"⚠️ Error: {e}"


    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": retrieved_chunks,
        }
    )

    st.rerun()