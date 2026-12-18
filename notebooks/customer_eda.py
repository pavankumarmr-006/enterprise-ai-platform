#!/usr/bin/env python
# coding: utf-8

# # Enterprise Customer Exploratory Data Analysis
# This notebook explores customer data, checks data quality, analyzes customer behavior, and generates visualizations.

# ## 1. Import Libraries

# In[ ]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

plt.style.use("default")


# ## 2. Load Customer Dataset

# In[ ]:


BASE_DIR = Path.cwd()

if not (BASE_DIR / "data" / "customers.csv").exists():
    BASE_DIR = BASE_DIR.parent

DATA_PATH = BASE_DIR / "data" / "customers.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

df.head()


# ## 3. Dataset Information

# In[ ]:


print("Dataset shape:", df.shape)
print("\nColumn names:")
print(df.columns.tolist())

print("\nDataset information:")
df.info()


# ## 4. Data Quality Analysis

# In[ ]:


print("Missing values:")
print(df.isnull().sum())

print("\nDuplicate records:", df.duplicated().sum())

print("\nData types:")
print(df.dtypes)


# ## 5. Statistical Summary

# In[ ]:


df.describe(include="all")


# ## 6. Churn Distribution

# In[ ]:


churn_counts = df["churn"].value_counts().sort_index()

churn_counts.plot(kind="bar", rot=0)
plt.title("Customer Churn Distribution")
plt.xlabel("Churn (0 = Active, 1 = Churned)")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "notebook_churn_chart.png")
plt.show()


# ## 7. Monthly Spending Distribution

# In[ ]:


df["monthly_spend"].plot(kind="hist", bins=15, edgecolor="black")
plt.title("Monthly Customer Spending")
plt.xlabel("Monthly Spend")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "notebook_spending_chart.png")
plt.show()


# ## 8. Customer Tenure Analysis

# In[ ]:


df["tenure_months"].plot(kind="hist", bins=15, edgecolor="black")
plt.title("Customer Tenure Distribution")
plt.xlabel("Tenure in Months")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "notebook_tenure_chart.png")
plt.show()


# ## 9. Spending vs Annual Revenue

# In[ ]:


plt.scatter(df["monthly_spend"], df["annual_revenue"])
plt.title("Monthly Spending vs Annual Revenue")
plt.xlabel("Monthly Spend")
plt.ylabel("Annual Revenue")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "notebook_revenue_chart.png")
plt.show()


# ## 10. Support Ticket Analysis

# In[ ]:


df["support_tickets"].value_counts().sort_index().plot(
    kind="bar", rot=0
)
plt.title("Customer Support Ticket Distribution")
plt.xlabel("Number of Support Tickets")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "notebook_ticket_chart.png")
plt.show()


# ## 11. Numerical Aggregations

# In[ ]:


numeric_columns = df.select_dtypes(include=np.number)

aggregations = numeric_columns.agg(
    ["mean", "median", "min", "max", "sum"]
)

display(aggregations)

aggregations.to_csv(OUTPUT_DIR / "notebook_numerical_aggregations.csv")


# ## 12. Key Findings

# In[ ]:


print("CUSTOMER DATA ANALYSIS FINDINGS")
print("=" * 40)

print("Total customers:", len(df))
print("Average customer age:", round(df["age"].mean(), 2))
print("Average tenure:", round(df["tenure_months"].mean(), 2), "months")
print("Average monthly spending:", round(df["monthly_spend"].mean(), 2))
print("Average support tickets:", round(df["support_tickets"].mean(), 2))
print("Average annual revenue:", round(df["annual_revenue"].mean(), 2))

if "churn" in df.columns:
    churn_rate = df["churn"].mean() * 100
    print("Customer churn rate:", round(churn_rate, 2), "%")

print("\nEDA completed successfully!")

