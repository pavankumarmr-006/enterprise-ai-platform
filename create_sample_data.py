
import os
import pandas as pd
from datetime import date, timedelta

# --------------------------------------------------
# 1. CREATE PROJECT DIRECTORIES
# --------------------------------------------------

os.makedirs("data", exist_ok=True)
os.makedirs("docs", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# --------------------------------------------------
# 2. GENERATE CUSTOMER DATA
# --------------------------------------------------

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

# --------------------------------------------------
# 3. SUPPORT TICKET DESCRIPTIONS
# --------------------------------------------------

ticket_templates = {
    "Billing": [
        "My payment was declined during checkout",
        "I received an incorrect invoice",
        "My refund has not arrived",
        "I was charged twice for one purchase",
        "My subscription payment failed",
        "The invoice amount is incorrect",
        "I cannot download my payment receipt",
        "My card was charged after cancellation",
        "I need a refund for an unused service",
        "My billing address is incorrect",
        "The monthly subscription fee increased unexpectedly",
        "I cannot update my payment method",
        "My transaction is still pending",
        "I was charged for a cancelled order",
        "I need a copy of my previous invoice",
        "The discount was not applied to my bill",
        "My automatic payment did not process",
        "I received a payment confirmation for the wrong amount",
        "My refund request is still pending",
        "I need help understanding the charges on my account"
    ],

    "Technical": [
        "I cannot log in to the application",
        "The application crashes when I open it",
        "The dashboard takes too long to load",
        "I receive an error when uploading files",
        "The application keeps freezing",
        "The password reset link is not working",
        "The website displays a blank screen",
        "I cannot download my reports",
        "The mobile application closes unexpectedly",
        "The search feature returns incorrect results",
        "The application is not responding",
        "I receive a server connection error",
        "The notification system is not working",
        "My uploaded document is not visible",
        "The dashboard charts are not loading",
        "The application shows an unexpected error",
        "I cannot access the reporting page",
        "The system logs me out automatically",
        "The file upload process gets stuck",
        "The application is running very slowly"
    ],

    "Account": [
        "I want to update my registered email address",
        "Please help me change my profile name",
        "I need to update my contact information",
        "I want to deactivate my account",
        "How can I change my account password",
        "My profile information is incorrect",
        "I need to update my registered phone number",
        "Please help me change my account details",
        "I want to reactivate my account",
        "How can I update my billing address",
        "I need to change my account username",
        "My account details are outdated",
        "I want to remove an old phone number",
        "Please help me update my personal information",
        "I cannot edit my profile information",
        "I need assistance with account verification",
        "I want to change my communication preferences",
        "Please update my company information",
        "I need to correct my registered address",
        "How can I manage my account settings"
    ]
}

# --------------------------------------------------
# 4. PRIORITY INDICATORS
# --------------------------------------------------

priority_details = {
    "Low": (
        "Priority: LOW. This is a minor issue. "
        "There is no immediate impact on my work. "
        "Please address it when convenient."
    ),

    "Medium": (
        "Priority: MEDIUM. This issue is affecting "
        "my normal work. I need assistance soon."
    ),

    "High": (
        "Priority: HIGH. URGENT. This is a critical issue. "
        "I cannot continue my work until it is resolved. "
        "Please investigate immediately."
    )
}

contexts = [
    "Please investigate this request.",
    "This issue has been happening since yesterday.",
    "Please let me know how to resolve this.",
    "I need assistance from the support team.",
    "Could you check this and provide an update?",
    "Please resolve this issue as soon as possible."
]

tickets_list = []
ticket_id = 1

for category, descriptions in ticket_templates.items():

    for issue_index, description in enumerate(descriptions):

        for context_index, context in enumerate(contexts):

            # Rotate priorities evenly.
            priority = ["Low", "Medium", "High"][ticket_id % 3]

            text = (
                description + ". "
                + context + " "
                + priority_details[priority]
            )

            # Add realistic sample contact entities.
            if ticket_id % 3 == 0:
                email = f"customer{ticket_id}@example.com"
                text += f" Contact email: {email}."

            if ticket_id % 4 == 0:
                phone = f"+91 98765 {ticket_id:05d}"
                text += f" Contact phone: {phone}."

            if ticket_id % 5 == 0:
                ticket_date = (
                    date(2026, 1, 1)
                    + timedelta(days=ticket_id)
                )
                text += (
                    f" Reported on: "
                    f"{ticket_date.strftime('%d/%m/%Y')}."
                )

            tickets_list.append({
                "ticket_id": ticket_id,
                "text": text,
                "category": category,
                "priority": priority
            })

            ticket_id += 1

tickets = pd.DataFrame(tickets_list)
tickets.to_csv("data/tickets.csv", index=False)

# --------------------------------------------------
# 5. CREATE COMPANY DOCUMENTS
# --------------------------------------------------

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
    with open(
        f"docs/{filename}",
        "w",
        encoding="utf-8"
    ) as file:
        file.write(content)

# --------------------------------------------------
# 6. DISPLAY GENERATION SUMMARY
# --------------------------------------------------

print("\nENTERPRISE SAMPLE DATA GENERATION")
print("=" * 45)

print("Customers created:", len(customers))
print("Support tickets created:", len(tickets))

print("\nTicket category distribution:")
print(tickets["category"].value_counts())

print("\nTicket priority distribution:")
print(tickets["priority"].value_counts())

print("\nUnique ticket descriptions:", tickets["text"].nunique())

print("\nCompany policy documents created:", len(documents))

print("\nFiles generated:")
print("data/customers.csv")
print("data/tickets.csv")
print("docs/leave_policy.txt")
print("docs/remote_work.txt")
print("docs/expense_policy.txt")

print("\nSAMPLE DATA GENERATION COMPLETED!")
