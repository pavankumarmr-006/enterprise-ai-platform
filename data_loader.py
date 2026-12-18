
import json
from pathlib import Path

import pandas as pd
import requests


class DataLoader:
    """Load, clean, enrich and combine enterprise datasets."""

    def clean_dataframe(self, df, dtype_map=None):
        if df.empty:
            return df

        df = df.copy()

        # Standardize column names
        df.columns = (
            df.columns.astype(str)
            .str.strip()
            .str.lower()
            .str.replace(" ", "_")
        )

        # Remove duplicate records
        df = df.drop_duplicates()

        # Convert columns to requested data types
        if dtype_map:
            for column, dtype in dtype_map.items():
                if column not in df.columns:
                    continue

                if dtype == "numeric":
                    df[column] = pd.to_numeric(
                        df[column], errors="coerce"
                    )
                elif dtype == "datetime":
                    df[column] = pd.to_datetime(
                        df[column], errors="coerce"
                    )
                elif dtype == "string":
                    df[column] = df[column].astype("string")

        # Fill missing numeric values
        for column in df.select_dtypes(include="number").columns:
            median = df[column].median()
            df[column] = df[column].fillna(
                median if pd.notna(median) else 0
            )

        # Fill missing text values
        for column in df.select_dtypes(
            include=["object", "string"]
        ).columns:
            df[column] = df[column].fillna("Unknown")

        return df

    def load_file(self, filename, dtype_map=None):
        """Load CSV, Excel or JSON data."""

        path = Path(filename)

        if not path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {path}"
            )

        extension = path.suffix.lower()

        if extension == ".csv":
            df = pd.read_csv(path)

        elif extension in [".xlsx", ".xls"]:
            df = pd.read_excel(path)

        elif extension == ".json":
            with open(path, "r", encoding="utf-8") as file:
                data = json.load(file)

            if isinstance(data, dict):
                if isinstance(data.get("data"), list):
                    data = data["data"]
                else:
                    data = [data]

            df = pd.json_normalize(data)

        else:
            raise ValueError(
                f"Unsupported file format: {extension}"
            )

        return self.clean_dataframe(df, dtype_map)

    def load_csv(self, filename, dtype_map=None):
        """Backward-compatible CSV loading method."""
        return self.load_file(filename, dtype_map)

    def load_customers(self):
        return self.load_file("data/customers.csv")

    def load_tickets(self):
        return self.load_file("data/tickets.csv")

    def enrich_from_api(
        self,
        endpoint,
        params=None,
        headers=None,
        timeout=10
    ):
        """Fetch external API data with error handling."""

        try:
            response = requests.get(
                endpoint,
                params=params,
                headers=headers,
                timeout=timeout
            )

            response.raise_for_status()
            data = response.json()

            if isinstance(data, dict):
                data = data.get("data", [data])

            if not isinstance(data, list):
                raise ValueError(
                    "API response must contain a JSON object or list."
                )

            df = pd.json_normalize(data)

            return self.clean_dataframe(df)

        except requests.exceptions.Timeout as error:
            raise RuntimeError(
                "External API request timed out."
            ) from error

        except requests.exceptions.HTTPError as error:
            raise RuntimeError(
                f"External API returned an HTTP error: {error}"
            ) from error

        except requests.exceptions.RequestException as error:
            raise RuntimeError(
                f"External API connection failed: {error}"
            ) from error

        except ValueError as error:
            raise RuntimeError(
                f"Invalid API response: {error}"
            ) from error

    def merge_datasets(
        self,
        left_df,
        right_df,
        on,
        how="inner"
    ):
        """Combine datasets using inner, left or outer joins."""

        allowed_joins = ["inner", "left", "outer"]

        if how not in allowed_joins:
            raise ValueError(
                "Join type must be inner, left or outer."
            )

        if isinstance(on, str):
            columns = [on]
        else:
            columns = on

        for column in columns:
            if column not in left_df.columns:
                raise ValueError(
                    f"Join column missing from left dataset: {column}"
                )

            if column not in right_df.columns:
                raise ValueError(
                    f"Join column missing from right dataset: {column}"
                )

        return pd.merge(
            left_df,
            right_df,
            on=on,
            how=how
        )


if __name__ == "__main__":

    loader = DataLoader()

    customers = loader.load_customers()
    tickets = loader.load_tickets()

    print("\nCUSTOMER DATA")
    print(customers.head())
    print("Customer records:", len(customers))

    print("\nSUPPORT TICKET DATA")
    print(tickets.head())
    print("Ticket records:", len(tickets))

    print("\nDATA QUALITY CHECK")
    print("Customer duplicates:", customers.duplicated().sum())
    print("Customer missing values:", customers.isnull().sum().sum())

    print("\nDATA LOADING COMPLETED SUCCESSFULLY!")
