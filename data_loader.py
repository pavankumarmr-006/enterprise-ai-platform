import pandas as pd


class DataLoader:

    def load_csv(self, filename):

        df = pd.read_csv(filename)

        # Remove duplicate records
        df = df.drop_duplicates()

        # Fill missing numerical values
        for column in df.select_dtypes(include="number"):
            df[column] = df[column].fillna(df[column].median())

        # Fill missing text values
        for column in df.select_dtypes(include="object"):
            df[column] = df[column].fillna("Unknown")

        return df

    def load_customers(self):
        return self.load_csv("data/customers.csv")

    def load_tickets(self):
        return self.load_csv("data/tickets.csv")


if __name__ == "__main__":

    loader = DataLoader()

    customers = loader.load_customers()
    tickets = loader.load_tickets()

    print("CUSTOMER DATA")
    print(customers.head())

    print("\nTICKET DATA")
    print(tickets.head())

    print("\nCustomer records:", len(customers))
    print("Ticket records:", len(tickets))