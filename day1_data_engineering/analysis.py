
import numpy as np
import pandas as pd
import os


def perform_analysis(datasets):

    print("\n========== DATA ANALYSIS ==========")

    customers = datasets["customers"]
    employees = datasets["employees"]
    sales = datasets["sales"]
    tickets = datasets["tickets"]

    # NumPy calculations
    sales_amounts = sales["amount"].to_numpy()

    print("\nSales Analysis")
    print("Total Sales:", np.sum(sales_amounts))
    print("Average Sales:", round(np.mean(sales_amounts), 2))

    # Customer statistics
    print("\nCustomer Statistics")
    print(customers.describe())

    # GroupBy analysis
    print("\nSales by Product")
    print(sales.groupby("product")["amount"].sum())

    print("\nTickets by Priority")
    print(tickets.groupby("priority").size())

    print("\nAverage Salary by Department")
    print(employees.groupby("department")["salary"].mean())

    # Data merging
    os.makedirs("data/processed", exist_ok=True)

    inner_join = pd.merge(customers, sales, on="customer_id", how="inner")
    left_join = pd.merge(customers, sales, on="customer_id", how="left")
    outer_join = pd.merge(customers, sales, on="customer_id", how="outer")

    inner_join.to_csv("data/processed/inner_join.csv", index=False)
    left_join.to_csv("data/processed/left_join.csv", index=False)
    outer_join.to_csv("data/processed/outer_join.csv", index=False)

    print("\nData joins completed successfully!")

    summary = {
        "total_customers": len(customers),
        "total_employees": len(employees),
        "total_sales": len(sales),
        "total_sales_amount": float(np.sum(sales_amounts)),
        "average_sales": float(np.mean(sales_amounts)),
        "total_tickets": len(tickets)
    }

    return summary

import numpy as np
import pandas as pd
import os


def perform_analysis(datasets):

    print("\n========== DATA ANALYSIS ==========")

    customers = datasets["customers"]
    employees = datasets["employees"]
    sales = datasets["sales"]
    tickets = datasets["tickets"]

    # NumPy calculations
    sales_amounts = sales["amount"].to_numpy()

    print("\nSales Analysis")
    print("Total Sales:", np.sum(sales_amounts))
    print("Average Sales:", round(np.mean(sales_amounts), 2))

    # Customer statistics
    print("\nCustomer Statistics")
    print(customers.describe())

    # GroupBy analysis
    print("\nSales by Product")
    print(sales.groupby("product")["amount"].sum())

    print("\nTickets by Priority")
    print(tickets.groupby("priority").size())

    print("\nAverage Salary by Department")
    print(employees.groupby("department")["salary"].mean())

    # Data merging
    os.makedirs("data/processed", exist_ok=True)

    inner_join = pd.merge(customers, sales, on="customer_id", how="inner")
    left_join = pd.merge(customers, sales, on="customer_id", how="left")
    outer_join = pd.merge(customers, sales, on="customer_id", how="outer")

    inner_join.to_csv("data/processed/inner_join.csv", index=False)
    left_join.to_csv("data/processed/left_join.csv", index=False)
    outer_join.to_csv("data/processed/outer_join.csv", index=False)

    print("\nData joins completed successfully!")

    summary = {
        "total_customers": len(customers),
        "total_employees": len(employees),
        "total_sales": len(sales),
        "total_sales_amount": float(np.sum(sales_amounts)),
        "average_sales": float(np.mean(sales_amounts)),
        "total_tickets": len(tickets)
    }

    return summary
