
import os
import re
import json
import time
import uuid
import pickle

from pathlib import Path
from collections import defaultdict, deque
from datetime import datetime

import pandas as pd

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from pydantic import BaseModel
from dotenv import load_dotenv

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from openai import OpenAI
from qdrant_client import QdrantClient


# LOAD ENVIRONMENT
load_dotenv()

API_KEY = os.getenv("API_KEY", "change-this-key")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")


# CREATE APPLICATION
app = FastAPI(
    title="Enterprise AI Customer Intelligence Platform",
    description="Customer analytics, predictions and AI operations"
)

app.mount("/static", StaticFiles(directory="static"), name="static")

os.makedirs("outputs", exist_ok=True)


# RAG CONFIGURATION
rag_client = None
qdrant_client = None

if OPENROUTER_API_KEY:
    rag_client = OpenAI(
        api_key=OPENROUTER_API_KEY,
        base_url="https://openrouter.ai/api/v1"
    )

    qdrant_path = "outputs/qdrant_db"

    if Path(qdrant_path).exists():
        qdrant_client = QdrantClient(path=qdrant_path)

RAG_COLLECTION = "company_documents"
EMBEDDING_MODEL = "openai/text-embedding-3-small"
CHAT_MODEL = "openai/gpt-4o-mini"


# RATE LIMITING
request_history = defaultdict(deque)

# PENDING APPROVALS
pending_actions = {}


# SECURITY
def check_security(api_key, request):
    if api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")

    ip = request.client.host
    now = time.time()
    history = request_history[ip]

    while history and now - history[0] > 60:
        history.popleft()

    if len(history) >= 60:
        raise HTTPException(status_code=429, detail="Too many requests")

    history.append(now)


# AUDIT LOG
def save_log(data):
    with open("outputs/audit.log", "a", encoding="utf-8") as file:
        file.write(
            json.dumps({
                "time": datetime.now().isoformat(),
                **data
            }) + "\n"
        )


# LOAD DOCUMENTS
documents = []

for path in Path("docs").glob("*.txt"):
    documents.append({
        "text": path.read_text(encoding="utf-8"),
        "source": path.name
    })


# CREATE SEARCH INDEX
vectorizer = None
document_matrix = None

if documents:
    vectorizer = TfidfVectorizer(stop_words="english")
    document_matrix = vectorizer.fit_transform([
        item["text"] for item in documents
    ])


# REQUEST MODELS
class CustomerFeatures(BaseModel):
    age: float
    tenure_months: float
    monthly_spend: float
    support_tickets: float


class TicketRequest(BaseModel):
    text: str


class SearchRequest(BaseModel):
    query: str
    top_k: int = 3


class ChatRequest(BaseModel):
    query: str


class AgentRequest(BaseModel):
    action: str
    details: str = ""


class RAGRequest(BaseModel):
    question: str
    top_k: int = 3


# HOME PAGE
@app.get("/", response_class=HTMLResponse)
def home():
    return Path("static/index.html").read_text(encoding="utf-8")


# HEALTH CHECK
@app.get("/health")
def health():
    return {
        "status": "running",
        "documents": len(documents),
        "application": "Enterprise AI Platform",
        "rag_configured": rag_client is not None,
        "vector_database_connected": qdrant_client is not None
    }


# CHURN PREDICTION
@app.post("/predict/churn")
def predict_churn(
    data: CustomerFeatures,
    request: Request,
    x_api_key: str = Header(default="")
):
    check_security(x_api_key, request)

    model_path = Path("outputs/churn_model.pkl")

    if not model_path.exists():
        raise HTTPException(status_code=400, detail="Train the ML models first")

    with open(model_path, "rb") as file:
        model = pickle.load(file)

    input_data = pd.DataFrame([data.model_dump()])
    prediction = int(model.predict(input_data)[0])

    return {
        "prediction": prediction,
        "result": "Customer may leave" if prediction == 1 else "Customer likely to stay",
        "risk": "High" if prediction == 1 else "Low"
    }


# REVENUE PREDICTION
@app.post("/predict/revenue")
def predict_revenue(
    data: CustomerFeatures,
    request: Request,
    x_api_key: str = Header(default="")
):
    check_security(x_api_key, request)

    model_path = Path("outputs/revenue_model.pkl")

    if not model_path.exists():
        raise HTTPException(status_code=400, detail="Train the ML models first")

    with open(model_path, "rb") as file:
        model = pickle.load(file)

    input_data = pd.DataFrame([data.model_dump()])
    prediction = float(model.predict(input_data)[0])

    return {
        "predicted_annual_revenue": round(prediction, 2)
    }


# TICKET CLASSIFICATION
@app.post("/predict/ticket")
def predict_ticket(
    data: TicketRequest,
    request: Request,
    x_api_key: str = Header(default="")
):
    check_security(x_api_key, request)

    text = data.text.lower()

    if any(word in text for word in [
        "payment", "refund", "invoice", "bill", "charged"
    ]):
        category = "Billing"
    elif any(word in text for word in [
        "login", "error", "crash", "slow", "bug"
    ]):
        category = "Technical"
    else:
        category = "Account"

    if any(word in text for word in [
        "urgent", "failed", "cannot", "twice"
    ]):
        priority = "High"
    elif any(word in text for word in ["slow", "problem"]):
        priority = "Medium"
    else:
        priority = "Low"

    sentiment = (
        "Negative"
        if any(word in text for word in [
            "angry", "bad", "failed", "problem", "crash"
        ])
        else "Neutral"
    )

    money = re.findall(r"[$₹]\s?\d+(?:\.\d{1,2})?", data.text)
    dates = re.findall(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", data.text)

    return {
        "category": category,
        "priority": priority,
        "sentiment": sentiment,
        "intent": "Customer support request",
        "entities": {
            "money": money,
            "dates": dates
        }
    }


# DOCUMENT SEARCH
@app.post("/search")
def search_documents(
    data: SearchRequest,
    request: Request,
    x_api_key: str = Header(default="")
):
    check_security(x_api_key, request)

    if not documents:
        return {"results": []}

    query = vectorizer.transform([data.query])
    scores = cosine_similarity(query, document_matrix)[0]
    order = scores.argsort()[::-1]

    results = []

    for index in order:
        if scores[index] <= 0:
            continue

        item = documents[index]

        results.append({
            "text": item["text"],
            "source": item["source"],
            "score": round(float(scores[index]), 3),
            "citation": f"[Source: {item['source']}, Page 1]"
        })

        if len(results) >= max(1, min(data.top_k, 10)):
            break

    return {"results": results}


# STREAMING KNOWLEDGE CHAT
@app.post("/chat")
def chat(
    data: ChatRequest,
    request: Request,
    x_api_key: str = Header(default="")
):
    check_security(x_api_key, request)

    if documents:
        query = vectorizer.transform([data.query])
        scores = cosine_similarity(query, document_matrix)[0]
        best_index = int(scores.argmax())

        if scores[best_index] > 0:
            item = documents[best_index]
            answer = (
                item["text"].strip()
                + f" [Source: {item['source']}, Page 1]"
            )
        else:
            answer = "I don't have information on that."
    else:
        answer = "I don't have information on that."

    def generate():
        for word in answer.split():
            yield word + " "

    return StreamingResponse(generate(), media_type="text/plain")


# DOCUMENT ANALYSIS
@app.post("/analyze/document")
def analyze_document(
    data: dict,
    request: Request,
    x_api_key: str = Header(default="")
):
    check_security(x_api_key, request)

    text = str(data.get("text", ""))
    words = re.findall(r"[A-Za-z]+", text)

    email = re.findall(
        r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}",
        text
    )

    skills = [
        skill for skill in [
            "Python", "SQL", "Excel", "Java", "Machine Learning"
        ]
        if skill.lower() in text.lower()
    ]

    return {
        "document_type": "Resume or Evaluation",
        "word_count": len(words),
        "emails": email,
        "skills": skills,
        "suitability_score": None,
        "message": "Basic document extraction completed. No hiring decision is made."
    }


# BUSINESS OPERATIONS AGENT

@app.post("/agent/run")
def agent_run(
    data: AgentRequest,
    request: Request,
    x_api_key: str = Header(default="")
):
    check_security(x_api_key, request)

    allowed_actions = {
        "draft_email": "low",
        "send_email": "high",
        "update_crm": "high"
    }

    action = data.action.strip().lower()

    # Guardrail 1: Validate action
    if action not in allowed_actions:
        raise HTTPException(
            status_code=400,
            detail="Invalid agent action"
        )

    # Guardrail 2: Validate details
    if not data.details or not data.details.strip():
        raise HTTPException(
            status_code=400,
            detail="Action details cannot be empty"
        )

    risk_level = allowed_actions[action]

    # Create a unique approval request
    action_id = str(uuid.uuid4())

    pending_actions[action_id] = {
        "action": action,
        "details": data.details.strip(),
        "risk_level": risk_level,
        "status": "pending"
    }

    # Record the request in audit log
    save_log({
        "action_id": action_id,
        "action": action,
        "risk_level": risk_level,
        "status": "pending",
        "details": data.details.strip()
    })

    return {
        "status": "pending_approval",
        "action_id": action_id,
        "action": action,
        "risk_level": risk_level,
        "message": "Human approval required before execution."
    }


# HUMAN APPROVAL
@app.post("/agent/approve/{action_id}")
def approve_action(
    action_id: str,
    decision: dict,
    request: Request,
    x_api_key: str = Header(default="")
):
    check_security(x_api_key, request)

    if action_id not in pending_actions:
        raise HTTPException(status_code=404, detail="Action not found")

    if pending_actions[action_id]["status"] != "pending":
        raise HTTPException(status_code=400, detail="Action already completed")

    approved = decision.get("approved", False)

    if not isinstance(approved, bool):
        raise HTTPException(status_code=400, detail="Approval must be true or false")

    status = "approved" if approved else "rejected"
    pending_actions[action_id]["status"] = status

    save_log({
        "action_id": action_id,
        "status": status
    })

    return {
        "action_id": action_id,
        "status": status,
        "message": "Approval recorded. This is a mock action; no real email or CRM update occurred."
    }


# CUSTOMER ANALYTICS API
@app.get("/analytics/customers")
def customer_analytics(
    request: Request,
    x_api_key: str = Header(default="")
):
    check_security(x_api_key, request)

    csv_path = Path("outputs/customer_segments.csv")

    if not csv_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Customer segmentation file not found"
        )

    try:
        df = pd.read_csv(csv_path)

        required_columns = [
            "customer_id",
            "monthly_spend",
            "annual_revenue",
            "customer_segment",
            "churn"
        ]

        missing = [
            col for col in required_columns
            if col not in df.columns
        ]

        if missing:
            raise HTTPException(
                status_code=400,
                detail=f"Missing CSV columns: {missing}"
            )

        df = df.dropna(subset=required_columns)

        if df.empty:
            raise HTTPException(
                status_code=400,
                detail="No valid customer records found"
            )

        segment_counts = (
            df.groupby("customer_segment")["customer_id"]
            .count()
            .sort_index()
        )

        revenue_by_segment = (
            df.groupby("customer_segment")["annual_revenue"]
            .sum()
            .sort_index()
        )

        spending_by_segment = (
            df.groupby("customer_segment")["monthly_spend"]
            .mean()
            .sort_index()
        )

        return {
            "total_customers": int(len(df)),
            "total_revenue": round(float(df["annual_revenue"].sum()), 2),
            "average_monthly_spend": round(float(df["monthly_spend"].mean()), 2),
            "churned_customers": int(
                (pd.to_numeric(df["churn"], errors="coerce") == 1).sum()
            ),
            "segments": {
                "labels": segment_counts.index.astype(str).tolist(),
                "counts": segment_counts.astype(int).tolist()
            },
            "revenue": {
                "labels": revenue_by_segment.index.astype(str).tolist(),
                "values": [
                    round(float(value), 2)
                    for value in revenue_by_segment.tolist()
                ]
            },
            "spending": {
                "labels": spending_by_segment.index.astype(str).tolist(),
                "values": [
                    round(float(value), 2)
                    for value in spending_by_segment.tolist()
                ]
            }
        }

    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Customer analytics failed: {str(error)}"
        )


# RAG QUESTION ANSWERING
@app.post("/rag/ask")
def rag_ask(
    data: RAGRequest,
    request: Request,
    x_api_key: str = Header(default="")
):
    check_security(x_api_key, request)

    if not data.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    if rag_client is None:
        raise HTTPException(status_code=503, detail="OpenRouter API key is not configured")

    if qdrant_client is None:
        raise HTTPException(status_code=503, detail="Qdrant database is not configured")

    try:
        embedding_response = rag_client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=data.question
        )

        query_vector = embedding_response.data[0].embedding

        results = qdrant_client.query_points(
            collection_name=RAG_COLLECTION,
            query=query_vector,
            limit=max(1, min(data.top_k, 10)),
            with_payload=True
        ).points

        if not results:
            return {
                "question": data.question,
                "answer": "I could not find this information in the company documents.",
                "sources": []
            }

        context_parts = []
        sources = []

        for result in results:
            payload = result.payload or {}
            source = payload.get("source", "Unknown")
            page = payload.get("page", 1)

            context_parts.append(
                f"Source: {source}, Page: {page}\n"
                f"Content: {payload.get('text', '')}"
            )

            citation = {
                "source": source,
                "page": page,
                "score": round(float(result.score), 4)
            }

            if not any(
                item["source"] == source and item["page"] == page
                for item in sources
            ):
                sources.append(citation)

        context = "\n\n".join(context_parts)

        prompt = f"""
You are an enterprise company policy assistant.

Answer the question using ONLY the provided company documents.

Rules:
1. Do not invent information.
2. If the answer is unavailable, say:
   "I could not find this information in the company documents."
3. Keep the answer simple and clear.
4. Cite the document name and page number.
5. Do not use outside knowledge.

COMPANY DOCUMENTS:
{context}

QUESTION:
{data.question}

ANSWER:
"""

        response = rag_client.chat.completions.create(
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

        save_log({
            "type": "rag_question",
            "question": data.question,
            "sources": sources
        })

        return {
            "question": data.question,
            "answer": answer,
            "sources": sources
        }

    except Exception as error:
        raise HTTPException(
            status_code=502,
            detail=f"RAG processing failed: {str(error)}"
        )
