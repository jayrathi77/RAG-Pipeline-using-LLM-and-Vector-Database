from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# Load PDF
pdf_path = "data/documents/rag_practice_document.pdf"

reader = PdfReader(pdf_path)

text = ""

for page in reader.pages:
    text += page.extract_text()

# Split into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = splitter.split_text(text)

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Create document embeddings
embeddings = model.encode(chunks)

# Create FAISS index
index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(np.array(embeddings).astype("float32"))

# User question
query = "Why does RAG use a vector database?"

# Convert question to embedding
query_embedding = model.encode([query])

# Search
distances, indices = index.search(
    np.array(query_embedding).astype("float32"),
    k=2
)

print("\nQuestion:")
print(query)

print("\nRelevant chunks:\n")

for i, index_number in enumerate(indices[0]):
    print(f"--- Result {i + 1} ---")
    print(chunks[index_number])
    print("Distance:", distances[0][i])
    print()