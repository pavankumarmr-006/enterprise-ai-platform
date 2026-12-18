
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

API_KEY = os.getenv("OPENROUTER_API_KEY")

if not API_KEY:
    raise ValueError("OPENROUTER_API_KEY not found in .env")

# Connect to OpenRouter
client = OpenAI(
    api_key=API_KEY,
    base_url="https://openrouter.ai/api/v1"
)

INPUT_FILE = Path("outputs/document_chunks.json")
OUTPUT_FILE = Path("outputs/document_embeddings.json")

MODEL = "openai/text-embedding-3-small"


def generate_embeddings():

    if not INPUT_FILE.exists():
        print("document_chunks.json not found.")
        return

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not chunks:
        print("No chunks found.")
        return

    embedded_chunks = []

    print("\nOPENROUTER TEXT EMBEDDING GENERATION")
    print("-" * 45)

    for index, chunk in enumerate(chunks, start=1):

        try:
            response = client.embeddings.create(
                model=MODEL,
                input=chunk["text"]
            )

            embedding = response.data[0].embedding

            embedded_chunks.append({
                "chunk_id": chunk["chunk_id"],
                "source": chunk["source"],
                "page": chunk["page"],
                "text": chunk["text"],
                "embedding": embedding
            })

            print(f"Embedded chunk {index}/{len(chunks)}")

        except Exception as error:
            print(f"Error embedding {chunk['chunk_id']}: {error}")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(embedded_chunks, file, indent=4)

    print("\nEMBEDDING SUMMARY")
    print("-" * 45)
    print(f"Total chunks: {len(chunks)}")
    print(f"Successful embeddings: {len(embedded_chunks)}")
    print(f"Failed embeddings: {len(chunks) - len(embedded_chunks)}")
    print(f"Model: {MODEL}")
    print(f"Output: {OUTPUT_FILE}")

    if embedded_chunks:
        print("Embedding dimensions:",
              len(embedded_chunks[0]["embedding"]))


if __name__ == "__main__":
    generate_embeddings()
