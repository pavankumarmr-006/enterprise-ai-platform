
import os

from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient

load_dotenv()

API_KEY = os.getenv("OPENROUTER_API_KEY")

if not API_KEY:
    raise ValueError("OPENROUTER_API_KEY not found in .env")

# OpenRouter connection
client = OpenAI(
    api_key=API_KEY,
    base_url="https://openrouter.ai/api/v1"
)

# Qdrant connection
qdrant = QdrantClient(path="outputs/qdrant_db")

COLLECTION_NAME = "company_documents"

EMBEDDING_MODEL = "openai/text-embedding-3-small"

# Chat model available through OpenRouter
CHAT_MODEL = "openai/gpt-4o-mini"


def retrieve_documents(question, top_k=3):

    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=question
    )

    query_vector = response.data[0].embedding

    results = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
        with_payload=True
    ).points

    return results


def generate_answer(question):

    print("\nRetrieving relevant documents...")

    results = retrieve_documents(question)

    if not results:
        print("No relevant documents found.")
        return

    context = ""
    sources = []

    for result in results:

        payload = result.payload

        context += (
            f"\nSource: {payload['source']}, "
            f"Page: {payload['page']}\n"
            f"Content: {payload['text']}\n"
        )

        source = f"{payload['source']}, Page {payload['page']}"

        if source not in sources:
            sources.append(source)

    prompt = f"""
You are an enterprise company policy assistant.

Answer the user's question using ONLY the provided context.

Rules:
1. Do not invent information.
2. If the answer is not available in the context, say:
   "I could not find this information in the company documents."
3. Keep the answer simple and clear.
4. Include the document source in your answer.

CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

    print("Generating answer...")

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {
                "role": "system",
                "content": "You are a reliable company policy assistant."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0
    )

    answer = response.choices[0].message.content

    print("\nRAG ANSWER")
    print("-" * 45)
    print(answer)

    print("\nRETRIEVED SOURCES")
    print("-" * 45)

    for source in sources:
        print("-", source)


if __name__ == "__main__":

    print("\nENTERPRISE RAG QUESTION ANSWERING")
    print("-" * 45)

    while True:

        question = input("\nAsk a company policy question (or exit): ")

        if question.lower().strip() == "exit":
            print("Assistant stopped.")
            break

        if not question.strip():
            print("Please enter a question.")
            continue

        try:
            generate_answer(question)

        except Exception as error:
            print("Error:", error)

    qdrant.close()
