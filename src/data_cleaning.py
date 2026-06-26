import pandas as pd

df = pd.read_csv("data/startup_funding.csv")

# Remove duplicates
df.drop_duplicates(inplace=True)

# Fill missing values
df["Industry Vertical"] = df["Industry Vertical"].fillna("Unknown")
df["SubVertical"] = df["SubVertical"].fillna("Unknown")
df["City  Location"] = df["City  Location"].fillna("Unknown")
df["Investors Name"] = df["Investors Name"].fillna("Unknown")
df["InvestmentnType"] = df["InvestmentnType"].fillna("Unknown")

# Amount cleaning
df["Amount in USD"] = (
    df["Amount in USD"]
    .astype(str)
    .str.replace(",", "")
)

df["Amount in USD"] = pd.to_numeric(
    df["Amount in USD"],
    errors="coerce"
)

df["Amount in USD"] = df["Amount in USD"].fillna(
    df["Amount in USD"].median()
)

# Remarks column has too many nulls
df = df.drop(columns=["Remarks"])

# Save cleaned file
df.to_csv("data/cleaned_data.csv", index=False)

print("Cleaning completed.")
print(df.isnull().sum())