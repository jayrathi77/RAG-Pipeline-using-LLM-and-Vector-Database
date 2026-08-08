from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import pickle
import os

print("CODE STARTED")

# PDF path
pdf_path = "data/documents/rag_practice_document.pdf"

# Load PDF
loader = PyPDFLoader(pdf_path)
documents = loader.load()

# Split into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = text_splitter.split_documents(documents)

print(f"Total chunks: {len(chunks)}")

# Create data folder if needed
os.makedirs("data", exist_ok=True)

# Save chunks
with open("data/chunks.pkl", "wb") as f:
    pickle.dump(chunks, f)

print("Chunks saved to data/chunks.pkl")

# Show chunks
for i, chunk in enumerate(chunks, start=1):
    print(f"\n--- Chunk {i} ---")
    print(chunk.page_content)