from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

texts = [
    "Machine Learning is a branch of AI.",
    "RAG uses retrieval with an LLM.",
    "Embeddings convert text into vectors."
]

embeddings = model.encode(texts)

print("Number of embeddings:", len(embeddings))
print("Vector dimensions:", len(embeddings[0]))
print("First embedding:")
print(embeddings[0])