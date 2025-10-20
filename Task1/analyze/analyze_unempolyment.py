# 📊 Analyze Unemployment Rate Data in India
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ✅ File path — change if needed
file_path = r"C:\Users\Madhu\OneDrive\Desktop\Task1\analyze\Unemployment in India cleaned.csv"

# ✅ Create output folder for charts
output_folder = "unemployment_analysis_results"
os.makedirs(output_folder, exist_ok=True)

# ✅ Load dataset
df = pd.read_csv(file_path)
print("✅ Dataset loaded successfully!\n")

# 🔍 Preview dataset
print("🔹 Dataset Preview:")
print(df.head(), "\n")

# 🧾 Dataset info
print("🔹 Basic Info:")
print(df.info(), "\n")

# 🔹 Check missing values
print("🔹 Missing Values:\n", df.isnull().sum(), "\n")

# 🔹 Rename columns for consistency
df.columns = [col.strip().lower().replace(" ", "_") for col in df.columns]

# ✅ Identify unemployment column automatically
unemp_col = None
for col in df.columns:
    if "unemployment" in col and "rate" in col:
        unemp_col = col
        break

if not unemp_col:
    raise ValueError("❌ Could not find unemployment rate column in dataset.")

print(f"✅ Using unemployment column: '{unemp_col}'\n")

# 🔹 Basic summary
print("🔹 Summary Statistics:")
print(df.describe(), "\n")

# ===================== 📈 VISUALIZATIONS =====================

# 🎯 1. Distribution of Unemployment Rate
plt.figure(figsize=(8,5))
sns.histplot(df[unemp_col], bins=20, kde=True, color='skyblue')
plt.title("Distribution of Unemployment Rate in India")
plt.xlabel("Unemployment Rate (%)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(os.path.join(output_folder, "distribution_unemployment_rate.png"))
plt.close()

# 🎯 2. Average Unemployment Rate by Region/State
region_col = None
for possible_col in ['region', 'state', 'area']:
    if possible_col in df.columns:
        region_col = possible_col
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

# 🎯 3. Trend Over Time
if 'datetime' in df.columns:
    df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')
    plt.figure(figsize=(12,6))
    sns.lineplot(data=df, x='datetime', y=unemp_col, color='red')
    plt.title("Unemployment Rate Trend Over Time")
    plt.xlabel("Date")
    plt.ylabel("Unemployment Rate (%)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, "unemployment_trend_over_time.png"))
    plt.close()

# 🎯 4. Correlation Heatmap
plt.figure(figsize=(8,6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig(os.path.join(output_folder, "correlation_heatmap.png"))
plt.close()

# ===================== 📊 INSIGHTS =====================

print("📊 Key Insights:")
print(f"➡ Highest unemployment rate: {df[unemp_col].max():.2f}%")
print(f"➡ Lowest unemployment rate: {df[unemp_col].min():.2f}%")
print(f"➡ Average unemployment rate: {df[unemp_col].mean():.2f}%")

if region_col:
    top_region = region_avg.index[0]
    print(f"➡ Region/State with highest average unemployment: {top_region} ({region_avg.iloc[0]:.2f}%)")

print(f"\n✅ All charts have been saved inside the folder: '{output_folder}'")
input("\nPress Enter to exit...")
