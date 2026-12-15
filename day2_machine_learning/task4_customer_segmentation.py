
import pandas as pd
import os
import joblib

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


INPUT_FILE = "data/customer_features.csv"


def main():

    print("\nDAY 2 - TASK 4: CUSTOMER SEGMENTATION")
    print("-------------------------------------")

    data = pd.read_csv(INPUT_FILE)

    # Features used for grouping customers
    features = [
        "age",
        "salary",
        "total_spend",
        "purchase_count",
        "average_purchase"
    ]

    X = data[features]

    # Scale the data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Create 2 customer groups
    model = KMeans(
        n_clusters=2,
        random_state=42,
        n_init=10
    )

    data["customer_segment"] = model.fit_predict(X_scaled)

    # Give groups simple names based on average spending
    spending = data.groupby("customer_segment")["total_spend"].mean()

    high_segment = spending.idxmax()
    low_segment = spending.idxmin()

    data["segment_name"] = data["customer_segment"].map({
        high_segment: "High Spending",
        low_segment: "Low Spending"
    })

    print("\nCUSTOMER SEGMENT RESULTS")
    print(data[[
        "customer_id",
        "name",
        "total_spend",
        "customer_segment",
        "segment_name"
    ]].to_string(index=False))

    print("\nSEGMENT SUMMARY")
    print(data.groupby("segment_name").agg(
        customer_count=("customer_id", "count"),
        average_spending=("total_spend", "mean")
    ))

    # Save results and model
    os.makedirs("outputs", exist_ok=True)

    data.to_csv(
        "outputs/customer_segments.csv",
        index=False
    )

    joblib.dump(model, "outputs/segmentation_model.pkl")
    joblib.dump(scaler, "outputs/segmentation_scaler.pkl")

    print("\nSegmentation completed successfully!")
    print("Results saved: outputs/customer_segments.csv")
    print("Model saved: outputs/segmentation_model.pkl")


if __name__ == "__main__":
    main()
