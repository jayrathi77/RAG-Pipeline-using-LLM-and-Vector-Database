# RAG Pipeline using LLM & Vector Database

An end-to-end **Retrieval-Augmented Generation (RAG)** pipeline for question answering over PDF documents. The system combines **document ingestion, text chunking, embeddings, FAISS-based vector retrieval, context management, and Ollama-powered local LLM inference**.

## 🔄 Architecture

```text
PDF Document
     ↓
Document Ingestion
     ↓
Text Chunking
     ↓
Embedding Generation
     ↓
FAISS Vector Index
     ↓
User Query
     ↓
Semantic Retrieval
     ↓
Relevant Context
     ↓
Ollama LLM
     ↓
Generated Response
```

## ⚙️ Workflow

**Ingestion:**
The PDF is processed, divided into smaller chunks, converted into embeddings, and indexed in **FAISS** for efficient similarity search.

**Retrieval:**
The user's query is converted into an embedding and compared with the stored vectors to retrieve the most relevant document chunks.

**Generation:**
The retrieved context is provided to an **Ollama-based local LLM**, which generates a context-aware response.

## 🛠️ Tech Stack

* **Python**
* **FAISS** — Vector indexing & similarity search
* **Ollama** — Local LLM inference
* **Embeddings** — Semantic text representation
* **RAG** — Retrieval-Augmented Generation

## ✨ Key Concepts

`Document Ingestion` • `Text Chunking` • `Embeddings` • `Vector Search` • `Semantic Retrieval` • `Context Window` • `LLM Inference`

## 📁 Project Structure

```text
├── app/          # Application components
├── data/         # PDF knowledge source
├── notebook/     # Experiments
├── src/          # RAG pipeline implementation
├── pyproject.toml
├── uv.lock
└── README.md
```

## 👨‍💻 Author

**Jay Rathi**
Computer Engineering Student | Generative AI | LLMs | RAG | Backend Development
