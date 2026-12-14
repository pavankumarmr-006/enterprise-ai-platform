
import pandas as pd
import os


def create_sample_data():

    os.makedirs("data/raw", exist_ok=True)

    customers = pd.DataFrame({
        "customer_id": [1, 2, 3, 4, 5, 5],
        "name": ["John", "Sarah", "David", "Emma", "Michael", "Michael"],
        "age": [25, 32, 45, None, 38, 38],
        "city": ["Delhi", "Mumbai", "Bangalore", "Chennai", "Pune", "Pune"],
        "salary": [30000, 45000, 60000, 35000, None, None]
    })

    employees = pd.DataFrame({
        "employee_id": [101, 102, 103, 104, 105],
        "employee_name": ["Alex", "Robert", "Priya", "Anita", "Rahul"],
        "department": ["Sales", "Support", "HR", "Sales", "IT"],
        "salary": [45000, 40000, 55000, 48000, 60000]
    })

    sales = pd.DataFrame({
        "sale_id": [201, 202, 203, 204, 205, 206],
        "customer_id": [1, 2, 3, 4, 5, 1],
        "product": ["Laptop", "Mobile", "Tablet", "Laptop", "Mobile", "Tablet"],
        "amount": [55000, 25000, 18000, 60000, 30000, 20000]
    })

    tickets = pd.DataFrame({
        "ticket_id": [301, 302, 303, 304, 305],
        "customer_id": [1, 2, 3, 4, 5],
        "issue": [
            "Payment problem",
            "Delivery delay",
            "Product damaged",
            "Login problem",
            "Refund request"
        ],
        "priority": ["High", "Medium", "High", "Low", "Medium"]
    })

    customers.to_csv("data/raw/customers.csv", index=False)
    employees.to_csv("data/raw/employees.csv", index=False)
    sales.to_excel("data/raw/sales.xlsx", index=False)
    tickets.to_json("data/raw/tickets.json", orient="records", indent=4)

    print("Sample datasets created successfully!")


if __name__ == "__main__":
    create_sample_data()
