
import os

from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient

load_dotenv()

API_KEY = os.getenv("OPENROUTER_API_KEY")

if not API_KEY:
    raise ValueError("OPENROUTER_API_KEY not found in .env")

client = OpenAI(
    api_key=API_KEY,
    base_url="https://openrouter.ai/api/v1"
)

qdrant = QdrantClient(path="outputs/qdrant_db")

COLLECTION_NAME = "company_documents"
EMBEDDING_MODEL = "openai/text-embedding-3-small"


def generate_query_embedding(question):

    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=question
    )

    return response.data[0].embedding


def search_documents(question, top_k=3):

    query_vector = generate_query_embedding(question)

    results = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
        with_payload=True
    ).points

    print("\nSEARCH RESULTS")
    print("-" * 45)
    print("Question:", question)

    if not results:
        print("No relevant documents found.")
        return

    for index, result in enumerate(results, start=1):

        payload = result.payload

        print(f"\nResult {index}")
        print("Source:", payload["source"])
        print("Page:", payload["page"])
        print("Similarity score:", round(result.score, 4))
        print("Content:", payload["text"])


if __name__ == "__main__":

    print("\nCOMPANY DOCUMENT SEMANTIC SEARCH")
    print("-" * 45)

    while True:

        question = input("\nEnter your question (or type exit): ")

        if question.lower().strip() == "exit":
            print("Search completed.")
            break

        if not question.strip():
            print("Please enter a question.")
            continue

        try:
            search_documents(question)

        except Exception as error:
            print("Search error:", error)

    qdrant.close()
