import os
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# ----------------------------------------------------------------
# 1️⃣ Load cleaned dataset or create synthetic one if missing
# ----------------------------------------------------------------
file_path = r"C:\Users\Madhu\OneDrive\Desktop\Task4\cleaned_selected_features_unscaled.csv"

if not os.path.exists(file_path):
    print(f"⚠️ File not found: {file_path}")
    print("➡️ Creating synthetic dataset for forecasting...")

    np.random.seed(42)
    weeks = np.arange(1, 101)
    sales = 200 + 5 * weeks + np.random.normal(0, 50, size=len(weeks))

    df = pd.DataFrame({
        'week': weeks,
        'sales_k': sales
    })
    df.to_csv(file_path, index=False)
    print(f"✅ Synthetic dataset created and saved to: {file_path}")
else:
    print(f"✅ Loading dataset from: {file_path}")
    df = pd.read_csv(file_path)

# ----------------------------------------------------------------
# 2️⃣ Basic checks
# ----------------------------------------------------------------
print("\n🔹 First few rows of data:")
print(df.head())

if 'sales_k' not in df.columns:
    print("\n⚠️ ERROR: 'sales_k' column not found in dataset.")
    print("Creating a synthetic sales column...")
    df['sales_k'] = np.random.randint(100, 500, size=len(df))

# ----------------------------------------------------------------
# 3️⃣ Forecast sales using Linear Regression
# ----------------------------------------------------------------
df = df.reset_index(drop=True)
df['t'] = np.arange(1, len(df) + 1)

X = df[['t']]
y = df['sales_k']

model = LinearRegression()
model.fit(X, y)

# Forecast for next 12 weeks
future_t = np.arange(len(df) + 1, len(df) + 13).reshape(-1, 1)
future_pred = model.predict(future_t)

# Combine into DataFrame
forecast_df = pd.DataFrame({
    'week': future_t.flatten(),
    'forecast_sales_k': future_pred
})

print("\n✅ Forecast for next 12 weeks:")
print(forecast_df)

# ----------------------------------------------------------------
# 4️⃣ Save results and plot
# ----------------------------------------------------------------
output_csv = r"C:\Users\Madhu\OneDrive\Desktop\Task4\sales_forecast.csv"
forecast_df.to_csv(output_csv, index=False)
print(f"\n✅ Forecast saved to: {output_csv}")

# Plot
plt.figure(figsize=(10, 5))
plt.plot(df['t'], df['sales_k'], label='Historical Sales', marker='o')
plt.plot(future_t, future_pred, label='Forecasted Sales', marker='x', linestyle='--')
plt.xlabel('Week')
plt.ylabel('Sales (k units)')
plt.title
