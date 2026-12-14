
import requests
import pandas as pd
import os


def fetch_api_data():

    url = "https://jsonplaceholder.typicode.com/users"

    os.makedirs("data/processed", exist_ok=True)

    try:

        response = requests.get(url, timeout=10)

        print("API Status Code:", response.status_code)

        response.raise_for_status()

        data = response.json()

        df = pd.DataFrame(data)

        result = df[["id", "name", "email", "phone"]].copy()

        result.to_json(
            "data/processed/api_users.json",
            orient="records",
            indent=4
        )

        print("External API data downloaded successfully!")

        return result

    except requests.RequestException as error:

        print("API Error:", error)

        return pd.DataFrame()
