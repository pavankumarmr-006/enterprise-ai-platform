
import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


INPUT_FILE = "data/customer_features.csv"
MODEL_FILE = "outputs/churn_model.pkl"
LABELED_FILE = "outputs/churn_labeled_data.csv"


def main():

    print("\nDAY 2 - TASK 2: CUSTOMER CHURN PREDICTION")
    print("-----------------------------------------")

    # Load Task 1 dataset
    data = pd.read_csv(INPUT_FILE)

    # Create simulated churn labels
    spending_median = data["total_spend"].median()

    data["churn"] = (
        data["total_spend"] <= spending_median
    ).astype(int)

    print("\nSimulated churn labels created.")
    print("0 = Active customer")
    print("1 = Potential churn customer")

    print("\nChurn distribution:")
    print(data["churn"].value_counts())

    os.makedirs("outputs", exist_ok=True)

    data.to_csv(LABELED_FILE, index=False)

    # Select input features and target
    features = [
        "age",
        "salary",
        "total_spend",
        "purchase_count",
        "average_purchase",
        "city"
    ]

    X = data[features]
    y = data["churn"]

    # Check whether enough data is available
    if len(data) < 10 or y.value_counts().min() < 2:
        print("\nNot enough data to train and evaluate a reliable model.")
        print("The labeled dataset has been saved for demonstration.")
        print("Add more customer records to continue model training.")
        return

    # Separate numerical and categorical columns
    numerical_features = [
        "age",
        "salary",
        "total_spend",
        "purchase_count",
        "average_purchase"
    ]

    categorical_features = ["city"]

    # Preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
        ]
    )

    # Build machine learning pipeline
    model = Pipeline(
        steps=[
            ("preprocessing", preprocessor),
            ("classifier", RandomForestClassifier(
                n_estimators=100,
                random_state=42
            ))
        ]
    )

    # Split data into training and testing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Train model
    print("\nTraining churn prediction model...")
    model.fit(X_train, y_train)

    # Make predictions
    predictions = model.predict(X_test)

    # Evaluate model
    accuracy = accuracy_score(y_test, predictions)

    print("\nMODEL EVALUATION")
    print("----------------")
    print("Accuracy:", round(accuracy * 100, 2), "%")

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    # Save model
    joblib.dump(model, MODEL_FILE)

    print("\nChurn model saved successfully!")
    print("Model location:", MODEL_FILE)
    print("Labeled data:", LABELED_FILE)


if __name__ == "__main__":
    main()
