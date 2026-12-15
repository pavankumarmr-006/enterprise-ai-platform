
import pandas as pd
import os
import joblib

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


INPUT_FILE = "data/customer_features.csv"
MODEL_FILE = "outputs/revenue_model.pkl"
PREDICTION_FILE = "outputs/revenue_predictions.csv"


def main():

    print("\nDAY 2 - TASK 3: REVENUE PREDICTION")
    print("----------------------------------")

    # Load customer data
    data = pd.read_csv(INPUT_FILE)

    # Select input features
    features = [
        "age",
        "salary",
        "purchase_count",
        "average_purchase"
    ]

    X = data[features]

    # Target variable
    y = data["total_spend"]

    # Train using all available customers
    model = LinearRegression()
    model.fit(X, y)

    # Predict revenue for all customers
    predictions = model.predict(X)

    # Evaluate training predictions
    mae = mean_absolute_error(y, predictions)
    mse = mean_squared_error(y, predictions)
    r2 = r2_score(y, predictions)

    print("\nMODEL: Linear Regression")
    print("Customers used:", len(data))

    print("\nREVENUE PREDICTIONS")
    results = data[["customer_id", "name", "total_spend"]].copy()
    results["predicted_spend"] = predictions.round(2)

    print(results.to_string(index=False))

    print("\nMODEL EVALUATION")
    print("----------------")
    print("MAE:", round(mae, 2))
    print("MSE:", round(mse, 2))
    print("R2 Score:", round(r2, 2))

    # Save model and predictions
    os.makedirs("outputs", exist_ok=True)

    joblib.dump(model, MODEL_FILE)
    results.to_csv(PREDICTION_FILE, index=False)

    print("\nRevenue model saved:", MODEL_FILE)
    print("Predictions saved:", PREDICTION_FILE)

    print("\nNote: These are training predictions using all five records.")
    print("They are for demonstration, not reliable future forecasts.")


if __name__ == "__main__":
    main()
