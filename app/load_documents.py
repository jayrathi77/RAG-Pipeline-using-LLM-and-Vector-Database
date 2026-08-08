from pypdf import PdfReader

pdf_path = "data/documents/rag_practice_document.pdf"

reader = PdfReader(pdf_path)

documents = []

for page_number, page in enumerate(reader.pages):
    text = page.extract_text()

    documents.append({
        "page_content": text,
        "metadata": {
            "source": pdf_path,
            "page": page_number
        }
    })

print("Number of pages:", len(documents))

print("\n--- First Page Content ---")
print(documents[0]["page_content"])

print("\n--- Metadata ---")
print(documents[0]["metadata"])