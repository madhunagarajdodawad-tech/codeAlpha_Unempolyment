# 📊 UNEMPLOYMENT TREND ANALYSIS IN INDIA
# =======================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ✅ Step 1: Load Dataset
file_path = r"C:\Users\Madhu\OneDrive\Desktop\Task1\analyze\Unemployment in India cleaned.csv"

# Create output folder for results
output_folder = "unemployment_analysis_results"
os.makedirs(output_folder, exist_ok=True)

print("📥 Loading dataset...")
df = pd.read_csv(file_path)
print("✅ Dataset loaded successfully!\n")

# ✅ Step 2: Data Cleaning
print("🔹 Checking dataset info:")
print(df.info(), "\n")

# Strip extra spaces from column names and convert to lowercase
df.columns = [col.strip().lower().replace(" ", "_") for col in df.columns]

# Handle missing values (if any)
print("🔹 Checking missing values before cleaning:")
print(df.isnull().sum(), "\n")

df.fillna(method='ffill', inplace=True)  # Forward fill for missing data
print("✅ Missing values handled (forward filled if any found).\n")

# ✅ Step 3: Data Overview
print("🔹 Dataset Preview:")
print(df.head(), "\n")

print("🔹 Summary Statistics:")
print(df.describe(), "\n")

# Identify unemployment rate column automatically
unemp_col = None
for col in df.columns:
    if "unemployment" in col and "rate" in col:
        unemp_col = col
        break

if not unemp_col:
    raise ValueError("❌ Unemployment rate column not found in dataset.")

print(f"✅ Using Unemployment Rate Column: '{unemp_col}'\n")

# ✅ Step 4: Data Exploration
print("📊 Key Figures:")
print(f"➡ Average Unemployment Rate: {df[unemp_col].mean():.2f}%")
print(f"➡ Highest Unemployment Rate: {df[unemp_col].max():.2f}%")
print(f"➡ Lowest Unemployment Rate: {df[unemp_col].min():.2f}%\n")

# ✅ Step 5: Visualizations

## 1️⃣ Unemployment Rate Distribution
plt.figure(figsize=(8,5))
sns.histplot(df[unemp_col], bins=25, kde=True, color='skyblue')
plt.title("Distribution of Unemployment Rate in India")
plt.xlabel("Unemployment Rate (%)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(os.path.join(output_folder, "distribution_unemployment_rate.png"))
plt.close()

## 2️⃣ Unemployment Trend Over Time
if 'datetime' in df.columns:
    df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')
    df.sort_values('datetime', inplace=True)

    plt.figure(figsize=(12,6))
    sns.lineplot(x='datetime', y=unemp_col, data=df, color='red')
    plt.title("Unemployment Rate Trend Over Time")
    plt.xlabel("Date")
    plt.ylabel("Unemployment Rate (%)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, "unemployment_trend_over_time.png"))
    plt.close()

## 3️⃣ Average Unemployment by Region
region_col = None
for col in ['region', 'state']:
    if col in df.columns:
        region_col = col
        break

if region_col:
    region_avg = df.groupby(region_col)[unemp_col].mean().sort_values(ascending=False)
    plt.figure(figsize=(10,6))
    sns.barplot(x=region_avg.values, y=region_avg.index, palette='viridis')
    plt.title(f"Average Unemployment Rate by {region_col.capitalize()}")
    plt.xlabel("Average Unemployment Rate (%)")
    plt.ylabel(region_col.capitalize())
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, f"average_unemployment_by_{region_col}.png"))
    plt.close()

## 4️⃣ Comparison by Rural/Urban Area (if present)
if 'area' in df.columns:
    area_avg = df.groupby('area')[unemp_col].mean()
    plt.figure(figsize=(6,4))
    sns.barplot(x=area_avg.index, y=area_avg.values, palette='coolwarm')
    plt.title("Average Unemployment Rate by Area Type")
    plt.xlabel("Area Type")
    plt.ylabel("Average Unemployment Rate (%)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, "average_unemployment_by_area.png"))
    plt.close()

## 5️⃣ Correlation Heatmap
plt.figure(figsize=(8,6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap of Economic Indicators")
plt.tight_layout()
plt.savefig(os.path.join(output_folder, "correlation_heatmap.png"))
plt.close()

# ✅ Step 6: Insights Summary
print("📈 Insights Summary:")
if region_col:
    top_region = region_avg.index[0]
    print(f"➡ Highest Average Unemployment: {top_region} ({region_avg.iloc[0]:.2f}%)")

if 'area' in df.columns:
    highest_area = area_avg.idxmax()
    print(f"➡ Area Type with Highest Unemployment: {highest_area} ({area_avg.max():.2f}%)")

print(f"\n✅ All visualizations saved in folder: '{output_folder}'")
input("\nPress Enter to exit...")
