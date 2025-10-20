import os
import pandas as pd
import numpy as np

# Define file path
file_path = r"C:\Users\Madhu\OneDrive\Desktop\Task4\advertising.csv"

# -------------------------------------------------------------
# 1️⃣ Load data or create synthetic data if file not found
# -------------------------------------------------------------
if not os.path.exists(file_path):
    print(f"⚠️ File not found: {file_path}")
    print("➡️ Creating synthetic dataset automatically...")

    np.random.seed(42)
    # create fake advertising data
    df = pd.DataFrame({
        'TV': np.random.randint(10, 300, 100),
        'Radio': np.random.randint(5, 100, 100),
        'Newspaper': np.random.randint(0, 120, 100),
        'Sales': np.random.randint(5, 30, 100)
    })

    # Save synthetic dataset
    df.to_csv(file_path, index=False)
    print(f"✅ Synthetic dataset created and saved at: {file_path}")
else:
    print(f"✅ Loading dataset from: {file_path}")
    df = pd.read_csv(file_path, encoding='latin1')

# -------------------------------------------------------------
# 2️⃣ Basic cleaning steps
# -------------------------------------------------------------
print("\n🔹 Dataset Info:")
print(df.info())

print("\n🔹 First few rows:")
print(df.head())

# Handle missing values
if df.isnull().sum().any():
    print("\n⚠️ Missing values found — filling with median values.")
    df = df.fillna(df.median(numeric_only=True))

# Drop duplicates
duplicates = df.duplicated().sum()
if duplicates > 0:
    print(f"\n⚠️ Found {duplicates} duplicate rows — removing them.")
    df = df.drop_duplicates()

# -------------------------------------------------------------
# 3️⃣ Save cleaned data
# -------------------------------------------------------------
output_path = r"C:\Users\Madhu\OneDrive\Desktop\Task4\cleaned_dataset.csv"
df.to_csv(output_path, index=False)
print(f"\n✅ Cleaned dataset saved to: {output_path}")
print(f"✅ Total rows: {len(df)}")
