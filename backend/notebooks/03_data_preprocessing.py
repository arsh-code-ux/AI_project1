
# Step 1: Import required libraries

import pandas as pd
from pathlib import Path


# Step 2: Load the original dataset

BASE_DIR = Path(__file__).resolve().parent.parent

input_path = BASE_DIR / "data" / "raw" / "telco_customer_churn.csv"

output_path = BASE_DIR / "data" / "processed" / "telco_customer_churn_cleaned.csv"

df = pd.read_csv(input_path)

print("ORIGINAL DATASET SHAPE")
print(df.shape)


# Step 3: Remove unnecessary spaces from column names

df.columns = df.columns.str.strip()


# Step 4: Remove duplicate records

df = df.drop_duplicates()

print("\nAFTER DUPLICATE REMOVAL")
print(df.shape)


# Step 5: Convert TotalCharges into numeric format

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

print("\nMISSING VALUES BEFORE HANDLING")
print(df.isnull().sum())


# Step 6: Handle missing TotalCharges values

# These 11 records have zero tenure.
# Their TotalCharges should be zero.

df.loc[
    df["tenure"] == 0,
    "TotalCharges"
] = df.loc[
    df["tenure"] == 0,
    "TotalCharges"
].fillna(0)


# Step 7: Check remaining missing values

print("\nMISSING VALUES AFTER HANDLING")
print(df.isnull().sum())


# Step 8: Remove customerID

df = df.drop(columns=["customerID"])


# Step 9: Encode target column

df["Churn"] = df["Churn"].map({
    "No": 0,
    "Yes": 1
})


# Step 10: Check final dataset

print("\nFINAL DATASET INFORMATION")
print(df.info())

print("\nFINAL DATASET SHAPE")
print(df.shape)

print("\nCHURN DISTRIBUTION")
print(df["Churn"].value_counts())


# Step 11: Save cleaned dataset

df.to_csv(output_path, index=False)

print("\nCLEANED DATASET SAVED SUCCESSFULLY!")
print(output_path)
