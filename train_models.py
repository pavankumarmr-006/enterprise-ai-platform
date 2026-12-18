import pandas as pd
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor
)

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    mean_absolute_error
)

os.makedirs("outputs", exist_ok=True)

df = pd.read_csv("data/customers.csv")

features = [
    "age",
    "tenure_months",
    "monthly_spend",
    "support_tickets"
]

X = df[features]

# -------------------------
# CHURN PREDICTION
# -------------------------

y_churn = df["churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_churn,
    test_size=0.2,
    random_state=42,
    stratify=y_churn
)

churn_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

churn_model.fit(X_train, y_train)

predictions = churn_model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nCHURN PREDICTION")
print("----------------")

print("Accuracy:", round(accuracy * 100, 2), "%")

print(classification_report(y_test, predictions))

with open("outputs/churn_model.pkl", "wb") as file:
    pickle.dump(churn_model, file)


# -------------------------
# REVENUE PREDICTION
# -------------------------

y_revenue = df["annual_revenue"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_revenue,
    test_size=0.2,
    random_state=42
)

revenue_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ))
])

revenue_model.fit(X_train, y_train)

revenue_predictions = revenue_model.predict(X_test)

mae = mean_absolute_error(
    y_test,
    revenue_predictions
)

print("\nREVENUE PREDICTION")
print("-----------------")

print("Mean Absolute Error:", round(mae, 2))

with open("outputs/revenue_model.pkl", "wb") as file:
    pickle.dump(revenue_model, file)


print("\nBoth ML models trained successfully!")

print("Models saved inside outputs folder.")