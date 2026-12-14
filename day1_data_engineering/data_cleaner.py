
import pandas as pd
import os


def clean_datasets(datasets):

    cleaned_data = {}

    os.makedirs("data/processed", exist_ok=True)

    for name, df in datasets.items():

        df = df.copy()

        print("\nCleaning:", name)

        # Remove duplicate rows
        df = df.drop_duplicates()

        # Fill missing numerical values
        for column in df.select_dtypes(include="number").columns:

            if df[column].isnull().any():

                median_value = df[column].median()

                if pd.notna(median_value):
                    df[column] = df[column].fillna(median_value)

        # Fill missing text values
        for column in df.select_dtypes(include="object").columns:

            df[column] = df[column].fillna("Unknown")

        # Save cleaned dataset
        df.to_csv(
            f"data/processed/{name}.csv",
            index=False
        )

        cleaned_data[name] = df

        print("Rows after cleaning:", len(df))
        print("Missing values:", df.isnull().sum().sum())

    return cleaned_data
