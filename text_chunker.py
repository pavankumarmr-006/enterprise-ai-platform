
import json
from pathlib import Path


INPUT_FILE = Path("outputs/extracted_documents.json")
OUTPUT_FILE = Path("outputs/document_chunks.json")

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


def clean_text(text):
    """Remove unnecessary spaces and blank lines."""

    return " ".join(text.split())


def create_chunks(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split text into overlapping word-based chunks."""

    words = text.split()

    chunks = []

    start = 0

    while start < len(words):
        end = start + chunk_size

        chunk_words = words[start:end]

        chunk_text = " ".join(chunk_words)

        if chunk_text.strip():
            chunks.append(chunk_text)

        if end >= len(words):
            break

        start = end - overlap

    return chunks


def process_chunks():

    if not INPUT_FILE.exists():
        print("Extracted document file not found.")
        print("Run document_processor.py first.")
        return

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        documents = json.load(file)

    all_chunks = []

    for document in documents:

        cleaned_text = clean_text(document["text"])

        chunks = create_chunks(cleaned_text)

        for index, chunk in enumerate(chunks, start=1):

            all_chunks.append({
                "chunk_id": f'{document["source"]}_chunk_{index}',
                "source": document["source"],
                "page": document["page"],
                "text": chunk
            })

    OUTPUT_FILE.parent.mkdir(exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(all_chunks, file, indent=4, ensure_ascii=False)

    print("\nTEXT CHUNKING COMPLETED")
    print("-" * 40)
    print(f"Documents processed: {len(documents)}")
    print(f"Total chunks created: {len(all_chunks)}")
    print(f"Chunk size: {CHUNK_SIZE} words")
    print(f"Chunk overlap: {CHUNK_OVERLAP} words")
    print(f"Output saved to: {OUTPUT_FILE}")

    if all_chunks:
        print("\nSample chunk:")
        print(all_chunks[0]["text"])


if __name__ == "__main__":
    process_chunks()
