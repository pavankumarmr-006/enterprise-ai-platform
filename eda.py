
import os
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

# Create output folder
os.makedirs("outputs", exist_ok=True)

# Load customer dataset
df = pd.read_csv("data/customers.csv")

print("\nENTERPRISE CUSTOMER EXPLORATORY DATA ANALYSIS")
print("=" * 50)

# 1. Basic dataset information
print("\n1. DATASET OVERVIEW")
print("-" * 30)

print("Total records:", len(df))
print("Total columns:", len(df.columns))
print("\nColumn names:")
print(df.columns.tolist())

print("\nDataset information:")
df.info()

# 2. Statistical analysis
print("\n2. STATISTICAL SUMMARY")
print("-" * 30)

print(df.describe(include="all"))

# 3. Missing values and duplicates
print("\n3. DATA QUALITY")
print("-" * 30)

print("Missing values:")
print(df.isnull().sum())

print("\nDuplicate records:", df.duplicated().sum())

# 4. Customer churn analysis
print("\n4. CUSTOMER CHURN ANALYSIS")
print("-" * 30)

if "churn" in df.columns:
    churn_counts = df["churn"].value_counts().sort_index()
    print(churn_counts)
else:
    churn_counts = pd.Series(dtype="int64")

# 5. Numerical aggregations
print("\n5. NUMERICAL AGGREGATIONS")
print("-" * 30)

numeric_columns = df.select_dtypes(include="number").columns

if len(numeric_columns) > 0:
    aggregation = df[numeric_columns].agg(
        ["mean", "median", "min", "max", "sum"]
    )

    print(aggregation)

    aggregation.to_csv(
        "outputs/numerical_aggregations.csv"
    )

# CHART 1: CUSTOMER CHURN BAR CHART
if "churn" in df.columns:

    plt.figure(figsize=(8, 5))

    churn_counts.plot(kind="bar")

    plt.title("Customer Churn Distribution")
    plt.xlabel("Churn Status")
    plt.ylabel("Number of Customers")
    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig("outputs/churn_chart.png")
    plt.close()


# CHART 2: MONTHLY SPENDING HISTOGRAM
if "monthly_spend" in df.columns:

    plt.figure(figsize=(8, 5))

    plt.hist(
        df["monthly_spend"],
        bins=10,
        edgecolor="black"
    )

    plt.title("Monthly Customer Spending Distribution")
    plt.xlabel("Monthly Spending")
    plt.ylabel("Number of Customers")
    plt.tight_layout()

    plt.savefig("outputs/spending_chart.png")
    plt.close()


# CHART 3: TENURE VS AVERAGE SPENDING LINE CHART
if {"tenure_months", "monthly_spend"}.issubset(df.columns):

    tenure_data = (
        df.groupby("tenure_months")["monthly_spend"]
        .mean()
        .sort_index()
    )

    plt.figure(figsize=(8, 5))

    plt.plot(
        tenure_data.index,
        tenure_data.values,
        marker="o"
    )

    plt.title("Customer Tenure vs Average Monthly Spending")
    plt.xlabel("Customer Tenure (Months)")
    plt.ylabel("Average Monthly Spending")
    plt.grid(True)
    plt.tight_layout()

    plt.savefig("outputs/tenure_chart.png")
    plt.close()


# CHART 4: SPENDING VS REVENUE SCATTER PLOT
if {"monthly_spend", "annual_revenue"}.issubset(df.columns):

    plt.figure(figsize=(8, 5))

    plt.scatter(
        df["monthly_spend"],
        df["annual_revenue"]
    )

    plt.title("Monthly Spending vs Annual Revenue")
    plt.xlabel("Monthly Spending")
    plt.ylabel("Annual Revenue")
    plt.tight_layout()

    plt.savefig("outputs/revenue_chart.png")
    plt.close()


# CHART 5: SUPPORT TICKET BAR CHART
if "support_tickets" in df.columns:

    ticket_counts = (
        df["support_tickets"]
        .value_counts()
        .sort_index()
    )

    plt.figure(figsize=(8, 5))

    ticket_counts.plot(kind="bar")

    plt.title("Customer Support Ticket Distribution")
    plt.xlabel("Number of Support Tickets")
    plt.ylabel("Number of Customers")
    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig("outputs/ticket_chart.png")
    plt.close()


# 6. Generate EDA report
with open(
    "outputs/eda_summary.txt",
    "w",
    encoding="utf-8"
) as report:

    report.write("ENTERPRISE CUSTOMER EDA REPORT\n")
    report.write("=" * 50 + "\n\n")

    report.write(f"Total records: {len(df)}\n")
    report.write(f"Total columns: {len(df.columns)}\n\n")

    report.write("COLUMN NAMES\n")
    report.write(str(df.columns.tolist()))
    report.write("\n\n")

    report.write("STATISTICAL SUMMARY\n")
    report.write(df.describe(include="all").to_string())
    report.write("\n\n")

    report.write("MISSING VALUES\n")
    report.write(df.isnull().sum().to_string())
    report.write("\n\n")

    report.write(
        f"Duplicate records: {df.duplicated().sum()}\n\n"
    )

    if "churn" in df.columns:
        report.write("CUSTOMER CHURN DISTRIBUTION\n")
        report.write(churn_counts.to_string())
        report.write("\n\n")

    if len(numeric_columns) > 0:
        report.write("NUMERICAL AGGREGATIONS\n")
        report.write(aggregation.to_string())
        report.write("\n")

print("\nEDA COMPLETED SUCCESSFULLY!")
print("Five chart files saved in outputs/")
print("Numerical aggregation saved.")
print("EDA report saved in outputs/eda_summary.txt")
