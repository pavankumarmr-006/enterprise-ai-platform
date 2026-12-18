
import json
from pathlib import Path

import pandas as pd
from data_loader import DataLoader


def main():
    print("\nENTERPRISE CUSTOMER API ENRICHMENT")
    print("=" * 45)

    loader = DataLoader()

    # 1. Load existing customer data
    customers = loader.load_customers()

    print("\nCustomers loaded:", len(customers))

    if "customer_id" not in customers.columns:
        raise ValueError("customer_id column is missing.")

    # 2. Fetch external user data
    api_url = "https://jsonplaceholder.typicode.com/users"

    print("\nConnecting to external REST API...")

    api_users = loader.enrich_from_api(
        endpoint=api_url,
        timeout=15
    )

    print("API records received:", len(api_users))

    # 3. Select useful enrichment fields
    required_columns = [
        "id",
        "name",
        "email",
        "address.city",
        "company.name"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in api_users.columns
    ]

    if missing_columns:
        raise ValueError(
            f"API fields missing: {missing_columns}"
        )

    api_users = api_users[required_columns].copy()

    api_users = api_users.rename(columns={
        "id": "api_user_id",
        "address.city": "api_city",
        "company.name": "api_company"
    })

    # 4. Create a demonstration mapping.
    # JSONPlaceholder is sample data, not a real customer database.
    # Map its first 10 users to the first 10 local customers.
    customer_mapping = customers[
        ["customer_id"]
    ].head(len(api_users)).copy()

    customer_mapping["api_user_id"] = (
        api_users["api_user_id"].values
    )

    # 5. Attach customer IDs to API records
    api_enrichment = pd.merge(
        customer_mapping,
        api_users,
        on="api_user_id",
        how="inner"
    )

    # 6. Merge API enrichment with customer dataset
    enriched_customers = loader.merge_datasets(
        left_df=customers,
        right_df=api_enrichment,
        on="customer_id",
        how="left"
    )

    # 7. Fill unavailable enrichment values
    enrichment_columns = [
        "api_user_id",
        "name",
        "email",
        "api_city",
        "api_company"
    ]

    for column in enrichment_columns:
        enriched_customers[column] = (
        enriched_customers[column]
        .astype("string")
        .fillna("Not available")
    )
    # 8. Save enriched dataset
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    output_file = output_dir / "enriched_customers.csv"

    enriched_customers.to_csv(
        output_file,
        index=False
    )

    # 9. Save API response separately
    api_users.to_json(
        output_dir / "external_api_users.json",
        orient="records",
        indent=4
    )

    # 10. Display results
    enriched_count = (
        enriched_customers["email"] != "Not available"
    ).sum()

    print("\nENRICHMENT RESULTS")
    print("-" * 45)

    print("Original customers:", len(customers))
    print("External API records:", len(api_users))
    print("Customers enriched:", enriched_count)
    print(
        "Customers without API match:",
        len(customers) - enriched_count
    )

    print("\nENRICHED CUSTOMER PREVIEW")
    print(
        enriched_customers[
            ["customer_id", "name", "email",
             "api_city", "api_company"]
        ].head(10).to_string(index=False)
    )

    print("\nSaved files:")
    print(output_file)
    print(output_dir / "external_api_users.json")

    print("\nAPI ENRICHMENT COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
