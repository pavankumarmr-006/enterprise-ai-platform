import pandas as pd
import os

os.makedirs("data", exist_ok=True)
os.makedirs("docs", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# CUSTOMER DATA
customers = pd.DataFrame([
    {
        "customer_id": i,
        "age": 20 + (i % 35),
        "tenure_months": 3 + (i * 2),
        "monthly_spend": 100 + (i * 35) % 900,
        "support_tickets": i % 6,
        "churn": 1 if i % 4 == 0 else 0,
        "annual_revenue": 1200 + (i * 400) % 9000
    }
    for i in range(1, 101)
])

customers.to_csv("data/customers.csv", index=False)

# SUPPORT TICKET DATA
tickets = pd.DataFrame([
    {
        "ticket_id": i,
        "text": text,
        "category": category,
        "priority": priority
    }
    for i, (text, category, priority) in enumerate([
        ("Payment failed and refund not received", "Billing", "High"),
        ("Cannot login to my account", "Technical", "High"),
        ("Please update my address", "Account", "Low"),
        ("Application crashes when opening", "Technical", "High"),
        ("I was charged twice", "Billing", "High"),
        ("How can I change my profile name", "Account", "Low"),
        ("Dashboard is very slow", "Technical", "Medium"),
        ("Need invoice for last payment", "Billing", "Low")
    ] * 10, start=1)
])

tickets.to_csv("data/tickets.csv", index=False)

# COMPANY DOCUMENTS
documents = {
    "leave_policy.txt": """
    LEAVE POLICY

    Employees receive 12 casual leave days per year.
    Annual leave must be requested through the manager.
    """,

    "remote_work.txt": """
    REMOTE WORK POLICY

    Employees may work remotely up to 2 days per week
    with manager approval.
    """,

    "expense_policy.txt": """
    EXPENSE POLICY

    Employees must submit business expenses within 15 days.
    Receipts must be attached.
    """
}

for filename, content in documents.items():
    with open(f"docs/{filename}", "w", encoding="utf-8") as file:
        file.write(content)

print("Sample datasets created successfully!")
print("100 customers created.")
print("100 support tickets created.")
print("3 company documents created.")