import pickle
import faiss
import numpy as np
import requests
from sentence_transformers import SentenceTransformer


# =============================
# 1. LOAD CHUNKS
# =============================

with open("data/chunks.pkl", "rb") as f:
    chunks = pickle.load(f)


# =============================
# 2. LOAD FAISS INDEX
# =============================

index = faiss.read_index("data/vector_store.index")


# =============================
# 3. LOAD EMBEDDING MODEL
# =============================

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


# =============================
# 4. QUESTION
# =============================

question = "Why does RAG use a vector database?"


# =============================
# 5. EMBED QUESTION
# =============================

query_embedding = model.encode(
    [question],
    normalize_embeddings=True
).astype("float32")


# =============================
# 6. SEARCH FAISS
# =============================

k = 2

distances, indices = index.search(
    query_embedding,
    k
)


# =============================
# 7. BUILD CONTEXT
# =============================

context_parts = []

for i, idx in enumerate(indices[0]):
    chunk = chunks[idx]

    # Handle LangChain Document objects
    if hasattr(chunk, "page_content"):
        text = chunk.page_content
    else:
        text = str(chunk)

    context_parts.append(
        f"--- Retrieved Chunk {i + 1} ---\n{text}"
    )

context = "\n\n".join(context_parts)


# =============================
# 8. SHOW RETRIEVED CONTEXT
# =============================

print("\n===== RETRIEVED CONTEXT =====\n")
print(context)

print("\n===== QUESTION =====\n")
print(question)


# =============================
# 9. CREATE RAG PROMPT
# =============================

prompt = f"""
You are a helpful RAG assistant.

Answer the question using ONLY the context provided below.

Do not use outside knowledge.

If the answer is not present in the context, say:
"I don't know based on the provided documents."

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""


# =============================
# 10. CALL OLLAMA
# =============================

print("\n===== CALLING OLLAMA =====\n")

try:

    response = requests.post(
        "http://127.0.0.1:11434/api/generate",
        json={
            "model": "llama3.2:3b",
            "prompt": prompt,
            "stream": False
        },
        timeout=120
    )

    print("Ollama HTTP status:", response.status_code)

    response.raise_for_status()

    result = response.json()

    answer = result["response"]


    # =============================
    # 11. FINAL ANSWER
    # =============================

    print("\n===== GENERATED ANSWER =====\n")
    print(answer)


except requests.exceptions.ConnectionError:

    print("\nERROR: Could not connect to Ollama.")
    print("Make sure Ollama is running.")


except requests.exceptions.Timeout:

    print("\nERROR: Ollama took too long to respond.")


except Exception as e:

    print("\nERROR:", e)