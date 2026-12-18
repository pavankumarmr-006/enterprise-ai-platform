import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import os

os.makedirs("outputs", exist_ok=True)

df = pd.read_csv("data/customers.csv")

print("\nENTERPRISE CUSTOMER DATA ANALYSIS")
print("---------------------------------")

print("\nDataset Information")
print(df.info())

print("\nFirst Five Records")
print(df.head())

print("\nStatistical Summary")
print(df.describe())

print("\nMissing Values")
print(df.isnull().sum())

print("\nCustomer Churn")
print(df["churn"].value_counts())

# CHART 1: CUSTOMER CHURN

plt.figure()

df["churn"].value_counts().plot(kind="bar")

plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")

plt.savefig("outputs/churn_chart.png")
plt.close()


# CHART 2: MONTHLY SPENDING

plt.figure()

df["monthly_spend"].plot(kind="hist", bins=10)

plt.title("Monthly Customer Spending")
plt.xlabel("Monthly Spend")
plt.ylabel("Frequency")

plt.savefig("outputs/spending_chart.png")
plt.close()


# CHART 3: CUSTOMER TENURE

plt.figure()

df.groupby("tenure_months")["monthly_spend"].mean().plot()

plt.title("Customer Tenure vs Average Spending")
plt.xlabel("Tenure Months")
plt.ylabel("Average Spending")

plt.savefig("outputs/tenure_chart.png")
plt.close()


# CHART 4: REVENUE ANALYSIS

plt.figure()

df.plot.scatter(
    x="monthly_spend",
    y="annual_revenue"
)

plt.title("Monthly Spending vs Annual Revenue")

plt.savefig("outputs/revenue_chart.png")
plt.close()


# CHART 5: SUPPORT TICKETS

plt.figure()

df["support_tickets"].value_counts().sort_index().plot(kind="bar")

plt.title("Customer Support Ticket Distribution")
plt.xlabel("Number of Tickets")
plt.ylabel("Customers")

plt.savefig("outputs/ticket_chart.png")
plt.close()


# SAVE REPORT

with open("outputs/eda_summary.txt", "w", encoding="utf-8") as file:

    file.write("ENTERPRISE CUSTOMER EDA REPORT\n")

    file.write("\nDataset Summary\n")

    file.write(df.describe().to_string())

    file.write("\n\nChurn Distribution\n")

    file.write(df["churn"].value_counts().to_string())

print("\nEDA completed successfully!")

print("Five charts saved inside outputs folder.")

print("EDA report saved successfully.")