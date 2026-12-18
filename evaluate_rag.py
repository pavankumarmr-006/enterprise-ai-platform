
import os
import json
from datetime import datetime

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient

from ragas import EvaluationDataset, evaluate
from ragas.metrics import Faithfulness
from ragas.llms import llm_factory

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
CHAT_MODEL = "openai/gpt-4o-mini"

TEST_QUESTIONS = [
    {
        "question": "How many casual leaves do employees receive?",
        "ground_truth": "Employees receive 12 casual leaves per year."
    },
    {
        "question": "Within how many days should employees submit expense claims?",
        "ground_truth": "Employees should submit expense claims within 15 days."
    },
    {
        "question": "How many days can employees work remotely?",
        "ground_truth": "Employees can work remotely up to 2 days per week with manager approval."
    },
    {
        "question": "Can employees claim internet reimbursement?",
        "ground_truth": "The available company documents do not specify internet reimbursement."
    }
]


def retrieve_documents(question, top_k=3):
    embedding = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=question
    )

    results = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=embedding.data[0].embedding,
        limit=top_k,
        with_payload=True
    ).points

    return results


def generate_answer(question, results):
    context_parts = []

    for result in results:
        payload = result.payload or {}

        context_parts.append(
            f"Source: {payload.get('source', 'Unknown')}\n"
            f"Content: {payload.get('text', '')}"
        )

    context = "\n\n".join(context_parts)

    prompt = f"""
Answer the question using only the provided company documents.

If the information is unavailable, clearly say so.
Do not invent information.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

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

    return answer, context


def main():
    print("\nRAGAS FAITHFULNESS EVALUATION")
    print("=" * 50)

    samples = []
    report_rows = []

    try:
        for test in TEST_QUESTIONS:
            question = test["question"]

            print("\nQuestion:", question)

            results = retrieve_documents(question)

            if not results:
                print("No documents retrieved. Skipping.")
                continue

            answer, context = generate_answer(question, results)

            print("Answer:", answer)

            samples.append({
                "user_input": question,
                "retrieved_contexts": [context],
                "response": answer,
                "reference": test["ground_truth"]
            })

            report_rows.append({
                "question": question,
                "answer": answer,
                "ground_truth": test["ground_truth"],
                "retrieved_context": context
            })

        if not samples:
            print("\nNo evaluation samples available.")
            return

        print("\nRunning RAGAS evaluation...")

        dataset = EvaluationDataset.from_list(samples)

        evaluator_llm = llm_factory(
            CHAT_MODEL,
            client=client
        )

        results = evaluate(
            dataset=dataset,
            metrics=[Faithfulness()],
            llm=evaluator_llm
        )

        os.makedirs("outputs", exist_ok=True)

        score = results.to_pandas()

        score.to_csv(
            "outputs/ragas_evaluation_results.csv",
            index=False
        )

        with open(
            "outputs/ragas_evaluation_report.txt",
            "w",
            encoding="utf-8"
        ) as file:

            file.write("RAGAS FAITHFULNESS EVALUATION REPORT\n")
            file.write("=" * 45 + "\n")
            file.write(f"Date: {datetime.now()}\n")
            file.write(f"Model: {CHAT_MODEL}\n")
            file.write(f"Evaluation samples: {len(samples)}\n\n")
            file.write(score.to_string(index=False))

        print("\nEVALUATION RESULTS")
        print("=" * 45)
        print(score.to_string(index=False))

        print("\nSaved files:")
        print("outputs/ragas_evaluation_results.csv")
        print("outputs/ragas_evaluation_report.txt")

    finally:
        qdrant.close()


if __name__ == "__main__":
    main()
