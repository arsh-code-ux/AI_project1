
# Step 1: Import Pandas
import pandas as pd

# Step 2: Load the dataset
df = pd.read_csv("data/raw/telco_customer_churn.csv")

# Step 3: Display first 5 records
print("\nFIRST 5 RECORDS")
print(df.head())

# Step 4: Check number of rows and columns
print("\nDATASET SHAPE")
print(df.shape)

# Step 5: Display all column names
print("\nCOLUMN NAMES")
print(df.columns.tolist())

# Step 6: Check data types and non-null values
print("\nDATASET INFORMATION")
df.info()

# Step 7: Statistical summary
print("\nSTATISTICAL SUMMARY")
print(df.describe())

# Step 8: Check missing values
print("\nMISSING VALUES")
print(df.isnull().sum())

# Step 9: Check duplicate records
print("\nDUPLICATE RECORDS")
print(df.duplicated().sum())

# Step 10: Check target variable distribution
print("\nCHURN DISTRIBUTION")
print(df["Churn"].value_counts())

# Step 11: Check churn percentages
print("\nCHURN PERCENTAGE")
print(df["Churn"].value_counts(normalize=True) * 100)


# Step 12: Check blank values in TotalCharges

print("\nBLANK VALUES IN TOTAL CHARGES")

blank_values = df["TotalCharges"].str.strip() == ""

print(blank_values.sum())


# Step 13: Convert TotalCharges into numeric format

total_charges_numeric = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

print("\nINVALID VALUES AFTER NUMERIC CONVERSION")

print(total_charges_numeric.isnull().sum())


# Step 14: Display records having invalid TotalCharges

print("\nCUSTOMERS WITH INVALID TOTAL CHARGES")

print(df[total_charges_numeric.isnull()])


# Step 15: Check unique customer IDs

print("\nUNIQUE CUSTOMER IDs")

print(df["customerID"].nunique())


# Step 16: Check zero tenure customers

print("\nCUSTOMERS WITH ZERO TENURE")

print((df["tenure"] == 0).sum())
