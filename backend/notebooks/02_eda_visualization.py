
# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/raw/telco_customer_churn.csv")

# Convert TotalCharges to numeric for analysis
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# Replace missing TotalCharges with 0
df["TotalCharges"] = df["TotalCharges"].fillna(0)

# Create reports folder if it does not exist
import os
os.makedirs("reports", exist_ok=True)

sns.set_theme(style="whitegrid")


# GRAPH 1: Churn Distribution
plt.figure(figsize=(7, 5))

sns.countplot(data=df, x="Churn")

plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")

plt.savefig("reports/01_churn_distribution.png")
plt.show()


# GRAPH 2: Contract vs Churn
plt.figure(figsize=(8, 5))

sns.countplot(data=df, x="Contract", hue="Churn")

plt.title("Contract Type vs Customer Churn")
plt.xlabel("Contract Type")
plt.ylabel("Number of Customers")

plt.xticks(rotation=15)
plt.savefig("reports/02_contract_vs_churn.png")
plt.show()


# GRAPH 3: Tenure vs Churn
plt.figure(figsize=(7, 5))

sns.boxplot(data=df, x="Churn", y="tenure")

plt.title("Customer Tenure vs Churn")
plt.xlabel("Churn")
plt.ylabel("Tenure (Months)")

plt.savefig("reports/03_tenure_vs_churn.png")
plt.show()


# GRAPH 4: Monthly Charges vs Churn
plt.figure(figsize=(7, 5))

sns.boxplot(data=df, x="Churn", y="MonthlyCharges")

plt.title("Monthly Charges vs Churn")
plt.xlabel("Churn")
plt.ylabel("Monthly Charges")

plt.savefig("reports/04_monthly_charges_vs_churn.png")
plt.show()

print("All EDA graphs created successfully!")

print("\nCHURN RATE BY CONTRACT")

contract_churn = pd.crosstab(
    df["Contract"],
    df["Churn"],
    normalize="index"
) * 100

print(contract_churn)