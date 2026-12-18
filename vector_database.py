
import json
from pathlib import Path

from qdrant_client import QdrantClient, models


INPUT_FILE = Path("outputs/document_embeddings.json")
DB_FOLDER = "outputs/qdrant_db"
COLLECTION_NAME = "company_documents"

VECTOR_SIZE = 1536


def store_embeddings():

    if not INPUT_FILE.exists():
        print("Embeddings file not found.")
        print("Run embedding_generator.py first.")
        return

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        documents = json.load(file)

    if not documents:
        print("No embeddings available.")
        return

    client = QdrantClient(path=DB_FOLDER)

    # Recreate collection to avoid duplicate records on reruns
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=VECTOR_SIZE,
            distance=models.Distance.COSINE
        )
    )

    points = []

    for index, document in enumerate(documents):

        points.append(
            models.PointStruct(
                id=index,
                vector=document["embedding"],
                payload={
                    "chunk_id": document["chunk_id"],
                    "source": document["source"],
                    "page": document["page"],
                    "text": document["text"]
                }
            )
        )

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points
    )

    print("\nQDRANT VECTOR DATABASE")
    print("-" * 40)
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Documents stored: {len(points)}")
    print(f"Vector dimensions: {VECTOR_SIZE}")
    print(f"Database location: {DB_FOLDER}")

    print("\nStored document details:")

    for document in documents:
        print("-", document["source"])

    client.close()


if __name__ == "__main__":
    store_embeddings()
