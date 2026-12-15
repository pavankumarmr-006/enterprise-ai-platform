import joblib
import pandas as pd
import os

from sklearn.metrics import (
    accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.cluster import KMeans


def main():

    print("\nDAY 2 - TASK 5: MODEL EVALUATION")
    print("--------------------------------")

    data = pd.read_csv("data/customer_features.csv")
    churn_data = pd.read_csv("outputs/churn_labeled_data.csv")
    revenue_data = pd.read_csv("outputs/revenue_predictions.csv")
    segment_data = pd.read_csv("outputs/customer_segments.csv")

    # 1. Churn demonstration
    print("\n1. CHURN CLASSIFICATION")

    X = churn_data[
        ["age", "salary", "total_spend",
         "purchase_count", "average_purchase", "city"]
    ]

    y = churn_data["churn"]

    num_features = [
        "age", "salary", "total_spend",
        "purchase_count", "average_purchase"
    ]

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), num_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["city"])
    ])

    churn_model = Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ))
    ])

    churn_model.fit(X, y)
    joblib.dump(churn_model, "outputs/churn_model.pkl")
    print("Churn model saved: outputs/churn_model.pkl")
    churn_predictions = churn_model.predict(X)

    accuracy = accuracy_score(y, churn_predictions)

    print("Training accuracy:", round(accuracy * 100, 2), "%")

    # 2. Revenue evaluation
    print("\n2. REVENUE PREDICTION")

    actual = revenue_data["total_spend"]
    predicted = revenue_data["predicted_spend"]

    mae = mean_absolute_error(actual, predicted)
    mse = mean_squared_error(actual, predicted)
    r2 = r2_score(actual, predicted)

    print("MAE:", round(mae, 2))
    print("MSE:", round(mse, 2))
    print("R2 Score:", round(r2, 2))

    # 3. Customer segmentation evaluation
    print("\n3. CUSTOMER SEGMENTATION")

    features = [
        "age", "salary", "total_spend",
        "purchase_count", "average_purchase"
    ]

    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(data[features])

    kmeans = KMeans(
        n_clusters=2,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(scaled_data)

    score = silhouette_score(scaled_data, labels)

    print("Number of segments:", len(set(labels)))
    print("Silhouette Score:", round(score, 3))

    # Save evaluation report
    os.makedirs("reports", exist_ok=True)

    report = f"""
DAY 2 - MACHINE LEARNING EVALUATION REPORT

Total Customers: {len(data)}

CHURN CLASSIFICATION
Training Accuracy: {accuracy * 100:.2f}%

REVENUE PREDICTION
MAE: {mae:.2f}
MSE: {mse:.2f}
R2 Score: {r2:.2f}

CUSTOMER SEGMENTATION
Number of Segments: {len(set(labels))}
Silhouette Score: {score:.3f}

NOTE:
All metrics are demonstration results based on only five
customer records. They do not establish real-world model
performance or predictive reliability.
"""

    with open("reports/model_evaluation.txt", "w") as file:
        file.write(report)

    print("\nEvaluation report saved!")
    print("Location: reports/model_evaluation.txt")


if __name__ == "__main__":
    main()
