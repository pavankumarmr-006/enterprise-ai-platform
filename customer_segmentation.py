
import os
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


print("\nCUSTOMER SEGMENTATION")
print("---------------------")

# Create output folder
os.makedirs("outputs", exist_ok=True)

# Load customer data
df = pd.read_csv("data/customers.csv")

print("Total customers:", len(df))

# Select numeric columns
numeric_columns = df.select_dtypes(include=["number"]).columns.tolist()

# Remove ID and churn columns from segmentation
exclude_columns = ["customer_id", "churn"]

features = [
    column for column in numeric_columns
    if column.lower() not in exclude_columns
]

if len(features) == 0:
    raise ValueError("No suitable numeric customer features found.")

print("\nFeatures used:")
print(features)

# Prepare customer data
X = df[features]

# Fill missing values and scale data
preprocessing = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

X_scaled = preprocessing.fit_transform(X)

# Create 3 customer groups
model = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

df["customer_segment"] = model.fit_predict(X_scaled)

# Give groups understandable names
segment_names = {
    0: "Segment 1",
    1: "Segment 2",
    2: "Segment 3"
}

df["customer_segment"] = df["customer_segment"].map(segment_names)

# Save customer segmentation results
df.to_csv("outputs/customer_segments.csv", index=False)

# Display segment counts
print("\nCUSTOMER GROUPS")
print(df["customer_segment"].value_counts())

# Display average customer characteristics
print("\nSEGMENT PROFILE")
print(df.groupby("customer_segment")[features].mean().round(2))

print("\nCustomer segmentation completed!")
print("Saved: outputs/customer_segments.csv")
