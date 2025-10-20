# 📊 IDENTIFYING SEASONAL TRENDS IN UNEMPLOYMENT DATA (INDIA)
# ============================================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ✅ Step 1: Load Dataset
file_path = r"C:\Users\Madhu\OneDrive\Desktop\Task1\analyze\Unemployment in India cleaned.csv"
output_folder = "unemployment_seasonal_trends"
os.makedirs(output_folder, exist_ok=True)

print("📥 Loading dataset...")
df = pd.read_csv(file_path)
print("✅ Dataset loaded successfully!\n")

# ✅ Step 2: Clean Column Names
df.columns = [col.strip().lower().replace(" ", "_") for col in df.columns]

# Identify the unemployment rate column automatically
unemp_col = None
for col in df.columns:
    if "unemployment" in col and "rate" in col:
        unemp_col = col
        break

if not unemp_col:
    raise ValueError("❌ Could not find unemployment rate column in dataset.")

# ✅ Step 3: Convert date column to datetime format
if 'datetime' in df.columns:
    df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')
else:
    raise ValueError("❌ 'Datetime' column not found in dataset.")

# Drop missing dates
df = df.dropna(subset=['datetime'])

# Extract month, year, and season info
df['month'] = df['datetime'].dt.month
df['year'] = df['datetime'].dt.year
df['month_name'] = df['datetime'].dt.strftime('%b')

# Define Indian seasons
def get_season(month):
    if month in [12, 1, 2]:
        return 'Winter'
    elif month in [3, 4, 5]:
        return 'Summer'
    elif month in [6, 7, 8, 9]:
        return 'Monsoon'
    else:
        return 'Post-Monsoon'

df['season'] = df['month'].apply(get_season)

# ✅ Step 4: Descriptive Summary
print("🔹 Data Overview:")
print(df.head(), "\n")
print("🔹 Summary Statistics:")
print(df.describe(), "\n")

# ✅ Step 5: Visualization - Unemployment Trend Over Time
plt.figure(figsize=(12,6))
sns.lineplot(data=df, x='datetime', y=unemp_col, color='teal')
plt.title("Unemployment Rate Trend Over Time")
plt.xlabel("Date")
plt.ylabel("Unemployment Rate (%)")
plt.tight_layout()
plt.savefig(os.path.join(output_folder, "unemployment_trend_over_time.png"))
plt.close()

# ✅ Step 6: Average Unemployment by Month (Seasonality)
monthly_avg = df.groupby('month_name')[unemp_col].mean()
month_order = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']

plt.figure(figsize=(10,5))
sns.barplot(x=monthly_avg.index, y=monthly_avg.values, order=month_order, palette='Blues')
plt.title("Average Unemployment Rate by Month (Seasonal Pattern)")
plt.xlabel("Month")
plt.ylabel("Average Unemployment Rate (%)")
plt.tight_layout()
plt.savefig(os.path.join(output_folder, "average_unemployment_by_month.png"))
plt.close()

# ✅ Step 7: Average Unemployment by Season
season_avg = df.groupby('season')[unemp_col].mean().sort_values(ascending=False)
plt.figure(figsize=(7,5))
sns.barplot(x=season_avg.index, y=season_avg.values, palette='viridis')
plt.title("Average Unemployment Rate by Season")
plt.xlabel("Season")
plt.ylabel("Average Unemployment Rate (%)")
plt.tight_layout()
plt.savefig(os.path.join(output_folder, "average_unemployment_by_season.png"))
plt.close()

# ✅ Step 8: Yearly Trend (to detect long-term patterns)
yearly_avg = df.groupby('year')[unemp_col].mean()
plt.figure(figsize=(10,5))
sns.lineplot(x=yearly_avg.index, y=yearly_avg.values, marker='o', color='coral')
plt.title("Yearly Average Unemployment Rate Trend")
plt.xlabel("Year")
plt.ylabel("Average Unemployment Rate (%)")
plt.tight_layout()
plt.savefig(os.path.join(output_folder, "yearly_average_unemployment.png"))
plt.close()

# ✅ Step 9: Area-based Seasonal Patterns
if 'area' in df.columns:
    area_season = df.groupby(['area', 'season'])[unemp_col].mean().reset_index()
    plt.figure(figsize=(8,5))
    sns.barplot(x='season', y=unemp_col, hue='area', data=area_season, palette='coolwarm')
    plt.title("Seasonal Unemployment Pattern by Area Type (Rural vs Urban)")
    plt.xlabel("Season")
    plt.ylabel("Average Unemployment Rate (%)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, "seasonal_unemployment_by_area.png"))
    plt.close()

# ✅ Step 10: Key Insights
print("📈 Key Insights:")
print(f"➡ Highest average unemployment month: {monthly_avg.idxmax()} ({monthly_avg.max():.2f}%)")
print(f"➡ Lowest average unemployment month: {monthly_avg.idxmin()} ({monthly_avg.min():.2f}%)")
print(f"➡ Season with highest unemployment: {season_avg.index[0]} ({season_avg.iloc[0]:.2f}%)")

print(f"\n✅ All seasonal trend charts saved in folder: '{output_folder}'")
input("\nPress Enter to exit...")
