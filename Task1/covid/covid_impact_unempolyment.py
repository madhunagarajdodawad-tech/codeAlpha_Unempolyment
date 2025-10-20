# 🦠 Investigating the Impact of COVID-19 on Unemployment in India
# ===============================================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ✅ Step 1: Load Dataset
file_path = r"C:\Users\Madhu\OneDrive\Desktop\Task1\analyze\Unemployment in India cleaned.csv"
output_folder = "covid_impact_results"
os.makedirs(output_folder, exist_ok=True)

print("📥 Loading dataset...")
df = pd.read_csv(file_path)
print("✅ Dataset loaded successfully!\n")

# ✅ Step 2: Clean & Prepare Data
df.columns = [col.strip().lower().replace(" ", "_") for col in df.columns]

# Identify unemployment column automatically
unemp_col = None
for col in df.columns:
    if "unemployment" in col and "rate" in col:
        unemp_col = col
        break
if not unemp_col:
    raise ValueError("❌ Could not find unemployment rate column in dataset.")

# Convert date column
if 'datetime' in df.columns:
    df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')
else:
    raise ValueError("❌ 'Datetime' column not found in dataset.")

# Drop missing or invalid dates
df = df.dropna(subset=['datetime'])

# ✅ Step 3: Define COVID period (India lockdown started ~ March 2020)
covid_start = pd.Timestamp("2020-03-01")

df['period'] = df['datetime'].apply(lambda x: 'Pre-COVID' if x < covid_start else 'During/After COVID')

# ✅ Step 4: Summary Statistics
pre_covid = df[df['period'] == 'Pre-COVID'][unemp_col]
post_covid = df[df['period'] == 'During/After COVID'][unemp_col]

print("📊 Summary Statistics:")
print(f"➡ Pre-COVID Avg Unemployment Rate: {pre_covid.mean():.2f}%")
print(f"➡ During/After COVID Avg Unemployment Rate: {post_covid.mean():.2f}%")
print(f"➡ Change: {post_covid.mean() - pre_covid.mean():.2f}% increase\n")

# ✅ Step 5: Visualization — Trend Over Time
plt.figure(figsize=(12,6))
sns.lineplot(data=df, x='datetime', y=unemp_col, color='crimson')
plt.axvline(covid_start, color='black', linestyle='--', label='COVID Start (Mar 2020)')
plt.title("Unemployment Rate Trend in India (Before and During COVID-19)")
plt.xlabel("Date")
plt.ylabel("Unemployment Rate (%)")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_folder, "trend_before_after_covid.png"))
plt.close()

# ✅ Step 6: Visualization — Boxplot Comparison
plt.figure(figsize=(7,5))
sns.boxplot(x='period', y=unemp_col, data=df, palette='coolwarm')
plt.title("Unemployment Rate: Pre-COVID vs During/After COVID")
plt.xlabel("Period")
plt.ylabel("Unemployment Rate (%)")
plt.tight_layout()
plt.savefig(os.path.join(output_folder, "boxplot_pre_vs_post_covid.png"))
plt.close()

# ✅ Step 7: Visualization — Regional Impact
if 'region' in df.columns:
    region_avg = df.groupby(['region', 'period'])[unemp_col].mean().reset_index()

    plt.figure(figsize=(12,6))
    sns.barplot(x='region', y=unemp_col, hue='period', data=region_avg, palette='viridis')
    plt.xticks(rotation=90)
    plt.title("Regional Comparison of Unemployment Rates (Pre-COVID vs During/After COVID)")
    plt.xlabel("Region")
    plt.ylabel("Average Unemployment Rate (%)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, "regional_covid_impact.png"))
    plt.close()

# ✅ Step 8: Statistical Summary
change_by_region = region_avg.pivot(index='region', columns='period', values=unemp_col)
change_by_region['change'] = change_by_region['During/After COVID'] - change_by_region['Pre-COVID']
top_5 = change_by_region.sort_values('change', ascending=False).head(5)

print("📈 Top 5 Regions Most Affected by COVID-19:")
print(top_5[['Pre-COVID', 'During/After COVID', 'change']], "\n")

# ✅ Step 9: Save Results
change_by_region.to_csv(os.path.join(output_folder, "covid_impact_by_region.csv"))
print(f"✅ Analysis complete! Charts and data saved in folder: '{output_folder}'")

input("\nPress Enter to exit...")
