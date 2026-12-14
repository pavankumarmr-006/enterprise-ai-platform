
import matplotlib.pyplot as plt
import seaborn as sns
import os


def create_charts(datasets):

    os.makedirs("output/charts", exist_ok=True)

    customers = datasets["customers"]
    sales = datasets["sales"]
    employees = datasets["employees"]
    tickets = datasets["tickets"]

    sns.set_theme(style="whitegrid")

    # Chart 1: Sales by Product
    product_sales = sales.groupby("product")["amount"].sum()

    plt.figure(figsize=(8, 5))
    product_sales.plot(kind="bar")
    plt.title("Sales by Product")
    plt.xlabel("Product")
    plt.ylabel("Sales Amount")
    plt.tight_layout()
    plt.savefig("output/charts/sales_by_product.png")
    plt.close()

    # Chart 2: Customer Age Distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(customers["age"], bins=5, kde=True)
    plt.title("Customer Age Distribution")
    plt.tight_layout()
    plt.savefig("output/charts/customer_age.png")
    plt.close()

    # Chart 3: Ticket Priority
    plt.figure(figsize=(8, 5))
    tickets["priority"].value_counts().plot(
        kind="pie",
        autopct="%1.1f%%"
    )
    plt.title("Support Ticket Priority")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig("output/charts/ticket_priority.png")
    plt.close()

    # Chart 4: Sales Distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(sales["amount"], bins=5, kde=True)
    plt.title("Sales Amount Distribution")
    plt.xlabel("Sales Amount")
    plt.tight_layout()
    plt.savefig("output/charts/sales_distribution.png")
    plt.close()

    # Chart 5: Employee Salary
    plt.figure(figsize=(8, 5))
    sns.barplot(
        data=employees,
        x="department",
        y="salary",
        errorbar=None
    )
    plt.title("Employee Salary by Department")
    plt.tight_layout()
    plt.savefig("output/charts/employee_salary.png")
    plt.close()

    print("\nFive charts created successfully!")
