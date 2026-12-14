
import json
import os

cells = []

def add_cell(cell_type, source):
    cells.append({
        "cell_type": cell_type,
        "metadata": {},
        "source": source.splitlines(True),
        **({"execution_count": None, "outputs": []}
           if cell_type == "code" else {})
    })

add_cell("markdown", """# Day 1 - Exploratory Data Analysis

## Enterprise AI Customer Intelligence and Operations Platform

This notebook loads, cleans, analyzes and visualizes customer, employee, sales and support ticket data.
""")

add_cell("code", """import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

print("Libraries imported successfully!")
""")

add_cell("code", """customers = pd.read_csv("../data/raw/customers.csv")
employees = pd.read_csv("../data/raw/employees.csv")
sales = pd.read_excel("../data/raw/sales.xlsx")
tickets = pd.read_json("../data/raw/tickets.json")

print("All datasets loaded successfully!")
display(customers.head())
display(employees.head())
display(sales.head())
display(tickets.head())
""")

add_cell("code", """datasets = {
    "customers": customers,
    "employees": employees,
    "sales": sales,
    "tickets": tickets
}

for name, df in datasets.items():
    print("\\\\nDataset:", name)
    print("Rows and columns:", df.shape)
    print("Missing values:")
    print(df.isnull().sum())
    print("Duplicate rows:", df.duplicated().sum())
""")

add_cell("code", """cleaned = {}

for name, df in datasets.items():
    df = df.drop_duplicates().copy()

    for column in df.columns:
        if pd.api.types.is_numeric_dtype(df[column]):
            median = df[column].median()
            if pd.notna(median):
                df[column] = df[column].fillna(median)
        else:
            df[column] = df[column].fillna("Unknown")

    cleaned[name] = df

customers = cleaned["customers"]
employees = cleaned["employees"]
sales = cleaned["sales"]
tickets = cleaned["tickets"]

os.makedirs("../data/processed", exist_ok=True)

for name, df in cleaned.items():
    df.to_csv(f"../data/processed/notebook_{name}.csv", index=False)

print("Data cleaning completed!")
""")

add_cell("code", """print("Customer Statistics")
display(customers.describe())

print("Employee Statistics")
display(employees.describe())

print("Sales Statistics")
display(sales.describe())

print("Total Sales:", sales["amount"].sum())
print("Average Sales:", round(sales["amount"].mean(), 2))
""")

add_cell("code", """sales_by_product = sales.groupby("product")["amount"].sum()
tickets_by_priority = tickets.groupby("priority").size()
salary_by_department = employees.groupby("department")["salary"].mean()

print("Sales by Product")
display(sales_by_product)

print("Tickets by Priority")
display(tickets_by_priority)

print("Average Salary by Department")
display(salary_by_department)
""")

add_cell("code", """inner_join = pd.merge(customers, sales, on="customer_id", how="inner")
left_join = pd.merge(customers, sales, on="customer_id", how="left")
outer_join = pd.merge(customers, sales, on="customer_id", how="outer")

print("INNER JOIN:", inner_join.shape)
print("LEFT JOIN:", left_join.shape)
print("OUTER JOIN:", outer_join.shape)
""")

add_cell("code", """os.makedirs("../output/charts", exist_ok=True)

# Chart 1: Sales by Product
sales_by_product.plot(kind="bar", figsize=(8, 5), title="Sales by Product")
plt.ylabel("Sales Amount")
plt.tight_layout()
plt.savefig("../output/charts/sales_by_product.png")
plt.show()

# Chart 2: Customer Age
customers["age"].plot(kind="hist", bins=10, figsize=(8, 5), title="Customer Age Distribution")
plt.xlabel("Age")
plt.tight_layout()
plt.savefig("../output/charts/customer_age.png")
plt.show()

# Chart 3: Ticket Priority
tickets_by_priority.plot(kind="bar", figsize=(8, 5), title="Tickets by Priority")
plt.ylabel("Number of Tickets")
plt.tight_layout()
plt.savefig("../output/charts/ticket_priority.png")
plt.show()

# Chart 4: Sales Distribution
sales["amount"].plot(kind="hist", bins=10, figsize=(8, 5), title="Sales Distribution")
plt.xlabel("Sales Amount")
plt.tight_layout()
plt.savefig("../output/charts/sales_distribution.png")
plt.show()

# Chart 5: Employee Salary
salary_by_department.plot(kind="bar", figsize=(8, 5), title="Average Employee Salary")
plt.ylabel("Average Salary")
plt.tight_layout()
plt.savefig("../output/charts/employee_salary.png")
plt.show()

print("All five charts saved!")
""")

add_cell("code", """print("DAY 1 EDA SUMMARY")
print("----------------------")
print("Total Customers:", len(customers))
print("Total Employees:", len(employees))
print("Total Sales Records:", len(sales))
print("Total Support Tickets:", len(tickets))
print("Total Sales Amount:", sales["amount"].sum())
print("Average Sales:", round(sales["amount"].mean(), 2))
print("Day 1 EDA completed successfully!")
""")

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {"name": "python"}
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

os.makedirs("notebooks", exist_ok=True)

with open("notebooks/day1_eda.ipynb", "w", encoding="utf-8") as file:
    json.dump(notebook, file, indent=4)

print("Notebook created: notebooks/day1_eda.ipynb")
