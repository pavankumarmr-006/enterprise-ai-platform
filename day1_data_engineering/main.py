
from data_generator import create_sample_data
from data_loader import DataLoader
from api_client import fetch_api_data
from data_cleaner import clean_datasets
from analysis import perform_analysis
from visualizations import create_charts

import os


def generate_report(datasets, summary):

    os.makedirs("reports", exist_ok=True)

    with open("reports/eda_report.txt", "w", encoding="utf-8") as file:

        file.write("ENTERPRISE AI PLATFORM\n")
        file.write("DAY 1 - DATA ENGINEERING AND EDA\n")
        file.write("=" * 40 + "\n\n")

        file.write("DATASET SUMMARY\n")

        for name, df in datasets.items():

            file.write(f"\nDataset: {name}\n")
            file.write(f"Rows: {len(df)}\n")
            file.write(f"Columns: {len(df.columns)}\n")
            file.write(f"Missing values: {df.isnull().sum().sum()}\n")

        file.write("\nBUSINESS ANALYSIS\n")

        for key, value in summary.items():

            file.write(f"{key}: {value}\n")

        file.write("\nVISUALIZATIONS CREATED: 5\n")

        file.write("\nPROJECT STATUS: COMPLETED\n")


def main():

    print("=" * 50)
    print("ENTERPRISE AI CUSTOMER INTELLIGENCE PLATFORM")
    print("DAY 1 - DATA ENGINEERING AND EDA")
    print("=" * 50)

    # Step 1
    print("\nSTEP 1: CREATING SAMPLE DATA")
    create_sample_data()

    # Step 2
    print("\nSTEP 2: LOADING DATA")
    loader = DataLoader()
    datasets = loader.load_all()

    # Step 3
    print("\nSTEP 3: FETCHING API DATA")
    api_data = fetch_api_data()

    if not api_data.empty:
        print("API records:", len(api_data))

    # Step 4
    print("\nSTEP 4: CLEANING DATA")
    cleaned_data = clean_datasets(datasets)

    # Step 5
    print("\nSTEP 5: BUSINESS ANALYSIS")
    summary = perform_analysis(cleaned_data)

    # Step 6
    print("\nSTEP 6: CREATING CHARTS")
    create_charts(cleaned_data)

    # Step 7
    print("\nSTEP 7: GENERATING REPORT")
    generate_report(cleaned_data, summary)

    print("\n" + "=" * 50)
    print("DAY 1 MODULE COMPLETED SUCCESSFULLY!")
    print("Check data/processed/")
    print("Check output/charts/")
    print("Check reports/eda_report.txt")
    print("=" * 50)


if __name__ == "__main__":
    main()
