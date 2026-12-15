
import pandas as pd
import os

# Input files from Day 1
CUSTOMER_FILE = "../day1_data_engineering/data/processed/customers.csv"
SALES_FILE = "../day1_data_engineering/data/processed/sales.csv"

# Output file
OUTPUT_FILE = "data/customer_features.csv"


def main():

    print("\nDAY 2 - TASK 1: DATA PREPROCESSING")
    print("----------------------------------")

    # Load customer data
    customers = pd.read_csv(CUSTOMER_FILE)

    # Load sales data
    sales = pd.read_csv(SALES_FILE)

    print("Customer records:", len(customers))
    print("Sales records:", len(sales))

    # Calculate customer purchase details
    sales_summary = sales.groupby("customer_id").agg(
        total_spend=("amount", "sum"),
        purchase_count=("sale_id", "count"),
        average_purchase=("amount", "mean")
    ).reset_index()

    # Merge customer and sales information
    customer_data = pd.merge(
        customers,
        sales_summary,
        on="customer_id",
        how="left"
    )

    # Handle missing values
    customer_data["total_spend"] = customer_data["total_spend"].fillna(0)
    customer_data["purchase_count"] = customer_data["purchase_count"].fillna(0)
    customer_data["average_purchase"] = customer_data["average_purchase"].fillna(0)

    # Create output folder if needed
    os.makedirs("data", exist_ok=True)

    # Save processed data
    customer_data.to_csv(OUTPUT_FILE, index=False)

    print("\nPreprocessing completed successfully!")
    print("\nProcessed customer data:")
    print(customer_data.head())

    print("\nSaved file:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
