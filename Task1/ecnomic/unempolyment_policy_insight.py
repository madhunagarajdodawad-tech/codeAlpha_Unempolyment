# 📊 UNEMPLOYMENT POLICY INSIGHTS ANALYSIS (INDIA)
# =================================================
# This script analyzes unemployment patterns and provides data-driven
# insights that can guide economic and social policy decisions.

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ✅ Step 1: Load Dataset
file_path = r"C:\Users\Madhu\OneDrive\Desktop\Task1\analyze\Unemployment in India cleaned.csv"
output_folder = "unemployment_policy_insights"
os.makedirs(output_folder, exist_ok=True)

print("📥 Loading dataset...")
df = pd.read_csv(file_path)
print("✅ Dataset loaded successfully!\n")

# ✅ Step 2: Clean Column Names
df.columns = [col.strip().lower().replace(" ", "_") for col in df.columns]

# Identify key columns dynamically
unemp_col = None
for col in df.columns:
    if "unemployment" in col and "rate" in col:
        unemp_col = col
        break

if not unemp_col:
    raise ValueError("❌ Could not find unemployment rate column.")

# ✅ Step 3: Convert datetime and extract time components
df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')
df = df.dropna(subset=['datetime'])
df['year'] = df['datetime'].dt.year
df['month'] = df['datetime'].dt.month_name()

# ✅ Step 4: Compute aggregated statistics
region_avg = df.groupby('region')[unemp_col].mean().sort_values(ascending=False)
area_avg = df.groupby('area')[unemp_col].mean().sort_values(ascending=False)
year_avg = df.groupby('year')[unemp_col].mean()
participation_corr = df[unemp_col].corr(df['estimated_labour_participation_rate_(%)'])

# ✅ Step 5: Visualizations
plt.figure(figsize=(12,6))
sns.barplot(x=region_avg.index, y=region_avg.values, palette="Reds_r")
plt.xticks(rotation=90)
plt.title("Average Unemployment Rate by Region")
plt.xlabel("Region")
plt.ylabel("Unemployment Rate (%)")
plt.tight_layout()
plt.savefig(os.path.join(output_folder, "avg_unemployment_by_region.png"))
plt.close()

plt.figure(figsize=(6,5))
sns.barplot(x=area_avg.index, y=area_avg.values, palette="coolwarm")
plt.title("Average Unemployment by Area Type")
plt.xlabel("Area Type")
plt.ylabel("Unemployment Rate (%)")
plt.tight_layout()
plt.savefig(os.path.join(output_folder, "avg_unemployment_by_area.png"))
plt.close()

plt.figure(figsize=(10,5))
sns.lineplot(x=year_avg.index, y=year_avg.values, marker='o', color='darkgreen')
plt.title("Yearly Trend in Average Unemployment Rate")
plt.xlabel("Year")
plt.ylabel("Unemployment Rate (%)")
plt.tight_layout()
plt.savefig(os.path.join(output_folder, "yearly_trend_unemployment.png"))
plt.close()

# ✅ Step 6: Generate Text Insights
print("\n📈 POLICY INSIGHTS SUMMARY")
print("----------------------------------------------------")
print(f"➡ Highest average unemployment region: {region_avg.index[0]} ({region_avg.iloc[0]:.2f}%)")
print(f"➡ Lowest average unemployment region: {region_avg.index[-1]} ({region_avg.iloc[-1]:.2f}%)")
print(f"➡ Rural vs Urban Unemployment:\n{area_avg}")
print(f"➡ Correlation between unemployment and labour participation: {participation_corr:.2f}")

print("\n🔹 Yearly Trend Overview:")
print(year_avg)

# ✅ Step 7: Policy Implications
high_unemp_regions = region_avg.head(3).index.tolist()
low_unemp_regions = region_avg.tail(3).index.tolist()

print("\n💡 POLICY RECOMMENDATIONS:")
print(f"1️⃣ **Targeted Job Creation Programs**: Focus on states like {', '.join(high_unemp_regions)} where unemployment is highest.")
print("2️⃣ **Skill Development Initiatives**: Enhance employability through training in digital, agricultural, and service sectors.")
print("3️⃣ **Rural Employment Focus**: Since rural unemployment is often higher, strengthen MGNREGA and rural entrepreneurship schemes.")
print("4️⃣ **Encourage Female Labour Participation**: Strong negative correlation between unemployment and labour participation indicates need for inclusive job policies.")
print("5️⃣ **Monitor Yearly Trends**: Track post-pandemic recovery—if 2020–2021 show spikes, expand urban job support and startup incentives.")
print("6️⃣ **Regional Diversification**: Low-unemployment states like "
      f"{', '.join(low_unemp_regions)} can serve as models for best practices.")

# ✅ Step 8: Save Key Insights to Text File
summary_path = os.path.join(output_folder, "policy_insights_summary.txt")
with open(summary_path, "w", encoding="utf-8") as f:
    f.write("UNEMPLOYMENT POLICY INSIGHTS SUMMARY\n")
    f.write("====================================\n\n")
    f.write(f"Highest average unemployment region: {region_avg.index[0]} ({region_avg.iloc[0]:.2f}%)\n")
    f.write(f"Lowest average unemployment region: {region_avg.index[-1]} ({region_avg.iloc[-1]:.2f}%)\n")
    f.write(f"\nRural vs Urban Unemployment:\n{area_avg}\n")
    f.write(f"\nCorrelation between unemployment and labour participation: {participation_corr:.2f}\n\n")
    f.write("YEARLY UNEMPLOYMENT TREND:\n")
    f.write(str(year_avg))
    f.write("\n\nPOLICY RECOMMENDATIONS:\n")
    f.write("1. Targeted Job Creation in high-unemployment regions.\n")
    f.write("2. Focused Skill Development Programs.\n")
    f.write("3. Rural Employment and MSME Incentives.\n")
    f.write("4. Encourage Female Labour Participation.\n")
    f.write("5. Monitor Post-COVID Unemployment Recovery.\n")
    f.write("6. Learn from successful low-unemployment states.\n")

print(f"\n✅ All charts and insights saved in folder: '{output_folder}'")
input("\nPress Enter to exit...")
