
import pandas as pd
import os


class DataLoader:

    def __init__(self, folder="data/raw"):
        self.folder = folder

    def load_all(self):

        datasets = {}

        for filename in os.listdir(self.folder):

            path = os.path.join(self.folder, filename)

            try:

                if filename.endswith(".csv"):
                    name = filename.replace(".csv", "")
                    datasets[name] = pd.read_csv(path)

                elif filename.endswith(".xlsx"):
                    name = filename.replace(".xlsx", "")
                    datasets[name] = pd.read_excel(path)

                elif filename.endswith(".json"):
                    name = filename.replace(".json", "")
                    datasets[name] = pd.read_json(path)

            except (OSError, ValueError) as error:
                print(f"Could not load {filename}: {error}")

        print("\nDATA LOADING SUMMARY")

        for name, df in datasets.items():
            print(name, ":", len(df), "rows")

        return datasets
