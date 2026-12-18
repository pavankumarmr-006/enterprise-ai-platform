
import re
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay
)


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

DATA_PATH = Path("data/tickets.csv")
OUTPUT_DIR = Path("outputs")
MODEL_DIR = Path("outputs/models")

OUTPUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)


# --------------------------------------------------
# 2. ENTITY EXTRACTION
# --------------------------------------------------

def extract_entities(text):
    """Extract basic entities from support ticket text."""

    text = str(text)

    entities = {
        "emails": re.findall(
            r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
            text
        ),
        "phone_numbers": re.findall(
            r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)",
            text
        ),
        "dates": re.findall(
            r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
            text
        )
    }

    return entities


# --------------------------------------------------
# 3. LOAD AND CLEAN DATA
# --------------------------------------------------

def load_ticket_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Ticket dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    required_columns = [
        "ticket_id",
        "text",
        "category",
        "priority"
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"Missing required column: {column}"
            )

    df = df.dropna(
        subset=["text", "category", "priority"]
    ).copy()

    df["text"] = df["text"].astype(str).str.strip()
    df["category"] = df["category"].astype(str).str.strip()
    df["priority"] = df["priority"].astype(str).str.strip()

    df = df[df["text"] != ""]

    print("\nTICKET DATA OVERVIEW")
    print("-" * 40)

    print("Original records:", len(pd.read_csv(DATA_PATH)))
    print("Clean records:", len(df))

    print("\nCategory distribution:")
    print(df["category"].value_counts())

    print("\nPriority distribution:")
    print(df["priority"].value_counts())

    return df


# --------------------------------------------------
# 4. REMOVE REPEATED EXAMPLES
# --------------------------------------------------

def prepare_unique_examples(df):

    unique_df = df.drop_duplicates(
        subset=["text", "category", "priority"]
    ).copy()

    print("\nDUPLICATE ANALYSIS")
    print("-" * 40)

    print("Total ticket records:", len(df))
    print("Unique ticket examples:", len(unique_df))
    print("Repeated examples removed:", len(df) - len(unique_df))

    if len(unique_df) < 6:
        raise ValueError(
            "Not enough unique ticket examples for evaluation."
        )

    return unique_df


# --------------------------------------------------
# 5. BUILD TF-IDF CLASSIFICATION MODEL
# --------------------------------------------------

def create_model():

    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                stop_words="english",
                ngram_range=(1, 2),
                sublinear_tf=True
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42
            )
        )
    ])


# --------------------------------------------------
# 6. TRAIN AND EVALUATE MODEL
# --------------------------------------------------

def train_and_evaluate(df, target_column, model_name):

    X = df["text"]
    y = df[target_column]

    class_counts = y.value_counts()

    # Stratify only when every class has enough examples
    # for both training and testing.
    test_count = max(
        1,
        int(len(df) * 0.40)
    )

    can_stratify = (
        class_counts.min() >= 2
        and test_count >= y.nunique()
        and len(df) - test_count >= y.nunique()
    )

    stratify_values = y if can_stratify else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.40,
        random_state=42,
        stratify=stratify_values
    )

    model = create_model()

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    report = classification_report(
        y_test,
        predictions,
        zero_division=0
    )

    print(f"\n{model_name.upper()} MODEL RESULTS")
    print("=" * 45)

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Stratified split:", can_stratify)
    print("Accuracy:", round(accuracy * 100, 2), "%")

    print("\nClassification Report:")
    print(report)

    # Save trained model
    model_path = MODEL_DIR / f"{model_name}_model.pkl"

    joblib.dump(model, model_path)

    # Save confusion matrix
    display = ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        labels=model.classes_,
        xticks_rotation=45,
        colorbar=False
    )

    plt.title(f"{model_name.title()} Confusion Matrix")
    plt.tight_layout()

    chart_path = OUTPUT_DIR / f"{model_name}_confusion_matrix.png"

    plt.savefig(chart_path)
    plt.close()

    return {
        "model": model,
        "accuracy": accuracy,
        "report": report,
        "test_text": X_test,
        "actual": y_test,
        "predictions": predictions
    }


# --------------------------------------------------
# 7. EXTRACT ENTITIES FROM ALL TICKETS
# --------------------------------------------------

def save_extracted_entities(df):

    records = []

    for _, row in df.iterrows():

        entities = extract_entities(row["text"])

        records.append({
            "ticket_id": row["ticket_id"],
            "ticket_text": row["text"],
            "category": row["category"],
            "priority": row["priority"],
            "emails": ", ".join(entities["emails"]),
            "phone_numbers": ", ".join(entities["phone_numbers"]),
            "dates": ", ".join(entities["dates"])
        })

    entity_df = pd.DataFrame(records)

    entity_df.to_csv(
        OUTPUT_DIR / "ticket_entities.csv",
        index=False
    )

    print("\nENTITY EXTRACTION")
    print("-" * 40)
    print("Tickets processed:", len(entity_df))
    print(
        "Tickets with extracted entities:",
        (
            (entity_df["emails"] != "")
            | (entity_df["phone_numbers"] != "")
            | (entity_df["dates"] != "")
        ).sum()
    )

    return entity_df


# --------------------------------------------------
# 8. GENERATE TICKET PREDICTIONS
# --------------------------------------------------

def save_predictions(df, category_result, priority_result):

    # Predict all original ticket records using the
    # trained models. These are model outputs, not
    # independent evaluation results.
    predictions = df[[
        "ticket_id",
        "text",
        "category",
        "priority"
    ]].copy()

    category_model = category_result["model"]
    priority_model = priority_result["model"]

    predictions["predicted_category"] = (
        category_model.predict(predictions["text"])
    )

    predictions["predicted_priority"] = (
        priority_model.predict(predictions["text"])
    )

    predictions.to_csv(
        OUTPUT_DIR / "ticket_predictions.csv",
        index=False
    )

    return predictions


# --------------------------------------------------
# 9. SAVE EVALUATION REPORT
# --------------------------------------------------

def save_report(category_result, priority_result):

    report_path = OUTPUT_DIR / "ticket_classification_report.txt"

    with open(report_path, "w", encoding="utf-8") as file:

        file.write("SUPPORT TICKET CLASSIFICATION REPORT\n")
        file.write("=" * 45 + "\n\n")

        file.write(
            "Category accuracy: "
            + str(round(category_result["accuracy"] * 100, 2))
            + "%\n\n"
        )

        file.write("CATEGORY CLASSIFICATION\n")
        file.write(category_result["report"])
        file.write("\n\n")

        file.write(
            "Priority accuracy: "
            + str(round(priority_result["accuracy"] * 100, 2))
            + "%\n\n"
        )

        file.write("PRIORITY CLASSIFICATION\n")
        file.write(priority_result["report"])

        file.write(
            "\n\nNOTE: Evaluation uses unique ticket examples. "
            "The dataset is small, so these scores are preliminary "
            "and should not be treated as production performance."
        )

    print("\nEvaluation report saved:", report_path)


# --------------------------------------------------
# 10. MAIN EXECUTION
# --------------------------------------------------

def main():

    print("\nENTERPRISE SUPPORT TICKET CLASSIFICATION")
    print("=" * 50)

    df = load_ticket_data()

    unique_df = prepare_unique_examples(df)

    print("\nTraining category classification model...")

    category_result = train_and_evaluate(
        unique_df,
        "category",
        "ticket_category"
    )

    print("\nTraining priority classification model...")

    priority_result = train_and_evaluate(
        unique_df,
        "priority",
        "ticket_priority"
    )

    entity_df = save_extracted_entities(df)

    prediction_df = save_predictions(
        df,
        category_result,
        priority_result
    )

    save_report(
        category_result,
        priority_result
    )

    print("\nSAMPLE TICKET PREDICTIONS")
    print("-" * 50)

    print(
        prediction_df[
            [
                "ticket_id",
                "predicted_category",
                "predicted_priority"
            ]
        ].head(10).to_string(index=False)
    )

    print("\nGENERATED FILES")
    print("-" * 50)

    print("outputs/models/ticket_category_model.pkl")
    print("outputs/models/ticket_priority_model.pkl")
    print("outputs/ticket_entities.csv")
    print("outputs/ticket_predictions.csv")
    print("outputs/ticket_classification_report.txt")
    print("outputs/ticket_category_confusion_matrix.png")
    print("outputs/ticket_priority_confusion_matrix.png")

    print("\nTICKET CLASSIFICATION COMPLETED!")


if __name__ == "__main__":
    main()
