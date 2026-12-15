
import os
import pandas as pd
import joblib


def main():

    print("\nDAY 2 - FINAL PROJECT SUMMARY")
    print("=============================")

    # Files to verify
    files = [
        "data/customer_features.csv",
        "outputs/churn_labeled_data.csv",
        "outputs/revenue_model.pkl",
        "outputs/revenue_predictions.csv",
        "outputs/customer_segments.csv",
        "outputs/segmentation_model.pkl",
        "outputs/segmentation_scaler.pkl",
        "reports/model_evaluation.txt"
    ]

    print("\nCHECKING PROJECT FILES")
    print("----------------------")

    for file in files:
        if os.path.exists(file):
            print("[OK]", file)
        else:
            print("[MISSING]", file)

    # Load customer segmentation results
    segments = pd.read_csv("outputs/customer_segments.csv")

    print("\nCUSTOMER SEGMENT SUMMARY")
    print("------------------------")

    print(
        segments.groupby("segment_name")["customer_id"]
        .count()
    )

    # Load evaluation report
    with open("reports/model_evaluation.txt", "r") as file:
        report = file.read()

    print("\nMODEL EVALUATION REPORT")
    print("-----------------------")
    print(report)

    # Create final project summary
    final_report = """
DAY 2 - MACHINE LEARNING PROJECT

Tasks Completed:

1. Data Loading and Preprocessing
2. Customer Churn Classification Demonstration
3. Revenue Prediction using Linear Regression
4. Customer Segmentation using K-Means
5. Model Evaluation
6. Model and Report Saving

Algorithms Used:
- Random Forest Classifier
- Linear Regression
- K-Means Clustering

Dataset:
Day 1 processed customer and sales data.

IMPORTANT:
The project uses only five customer records.
Churn labels are simulated.
Results are for educational demonstration only.
More real customer data and independent testing
are required for reliable predictions.
"""

    os.makedirs("reports", exist_ok=True)

    with open("reports/day2_final_report.txt", "w") as file:
        file.write(final_report)

    print("\nFinal report saved:")
    print("reports/day2_final_report.txt")
 


if __name__ == "__main__":
    main()
