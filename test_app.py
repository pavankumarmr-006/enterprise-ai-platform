
from fastapi.testclient import TestClient
from app import app

client = TestClient(app)

API_HEADERS = {
    "x-api-key": "change-this-key"
}


def test_homepage():
    response = client.get("/")
    assert response.status_code == 200


def test_health_endpoint():
    response = client.get("/health", headers=API_HEADERS)
    assert response.status_code == 200


def test_customer_analytics():
    response = client.get(
        "/analytics/customers",
        headers=API_HEADERS
    )
    assert response.status_code == 200

    data = response.json()

    assert data["total_customers"] == 100
    assert data["total_revenue"] > 0


def test_churn_prediction():
    response = client.post(
        "/predict/churn",
        headers=API_HEADERS,
        json={
            "age": 35,
            "tenure_months": 12,
            "monthly_spend": 500,
            "support_tickets": 2
        }
    )

    assert response.status_code == 200


def test_revenue_prediction():
    response = client.post(
        "/predict/revenue",
        headers=API_HEADERS,
        json={
            "age": 35,
            "tenure_months": 12,
            "monthly_spend": 500,
            "support_tickets": 2
        }
    )

    assert response.status_code == 200


def test_ticket_classification():
    response = client.post(
        "/predict/ticket",
        headers=API_HEADERS,
        json={
            "text": "My payment failed and I need a refund"
        }
    )

    assert response.status_code == 200


def test_rag_question():
    response = client.post(
        "/rag/ask",
        headers=API_HEADERS,
        json={
            "question": "How many casual leaves do employees receive?",
            "top_k": 3
        }
    )

    assert response.status_code == 200

    data = response.json()
    assert data is not None


def test_document_analysis():
    response = client.post(
        "/analyze/document",
        headers=API_HEADERS,
        json={
            "text": "Python developer with experience in machine learning, FastAPI and SQL."
        }
    )

    assert response.status_code == 200



def test_agent_submit_for_approval():
    response = client.post(
        "/agent/run",
        headers=API_HEADERS,
        json={
            "action": "draft_email"
        }
    )

    print("Status:", response.status_code)
    print("Agent response:", response.text)

    assert response.status_code == 200


def test_agent_rejects_invalid_request():
    response = client.post(
        "/agent/run",
        headers=API_HEADERS,
        json={}
    )

    assert response.status_code in [400, 422]


def test_agent_approval_workflow():
    # First, submit an action
    submit_response = client.post(
        "/agent/run",
        headers=API_HEADERS,
        json={"action": "draft_email"}
    )

    assert submit_response.status_code == 200

    action_id = submit_response.json()["action_id"]

    # Approve the pending action
    approval_response = client.post(
        f"/agent/approve/{action_id}",
        headers=API_HEADERS,
        json={"approved": True}
    )

    assert approval_response.status_code == 200
    assert approval_response.json()["status"] == "approved"


def test_agent_rejection_workflow():
    # First, submit an action
    submit_response = client.post(
        "/agent/run",
        headers=API_HEADERS,
        json={"action": "draft_email"}
    )

    assert submit_response.status_code == 200

    action_id = submit_response.json()["action_id"]

    # Reject the pending action
    rejection_response = client.post(
        f"/agent/approve/{action_id}",
        headers=API_HEADERS,
        json={"approved": False}
    )

    assert rejection_response.status_code == 200
    assert rejection_response.json()["status"] == "rejected"


def test_api_rejects_missing_key():
    response = client.get("/analytics/customers")

    assert response.status_code == 401


def test_api_rejects_invalid_key():
    response = client.get(
        "/analytics/customers",
        headers={"x-api-key": "wrong-api-key"}
    )

    assert response.status_code == 401
