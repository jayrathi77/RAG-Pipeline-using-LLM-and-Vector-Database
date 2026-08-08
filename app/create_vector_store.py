import os
import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


# -----------------------------
# 1. Load chunks
# -----------------------------
with open("data/chunks.pkl", "rb") as f:
    chunks = pickle.load(f)

print(f"Total chunks: {len(chunks)}")


# -----------------------------
# 2. Load embedding model
# -----------------------------
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


# -----------------------------
# 3. Create embeddings
# -----------------------------
texts = [chunk.page_content for chunk in chunks]

embeddings = model.encode(
    texts,
    convert_to_numpy=True
)

embeddings = embeddings.astype("float32")

print(f"Embedding shape: {embeddings.shape}")


# -----------------------------
# 4. Create FAISS index
# -----------------------------
dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(embeddings)

print(f"Vectors stored in FAISS: {index.ntotal}")


# -----------------------------
# 5. Save FAISS index
# -----------------------------
os.makedirs("data", exist_ok=True)

faiss.write_index(
    index,
    "data/vector_store.index"
)

print("FAISS index saved to: data/vector_store.index")