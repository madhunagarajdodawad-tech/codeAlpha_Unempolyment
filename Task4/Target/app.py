import os
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# -------------------------------------------------------------------
# 1️⃣ Load or create dataset
# -------------------------------------------------------------------
file_path = r"C:\Users\Madhu\OneDrive\Desktop\Task4\Advertising.csv"

if not os.path.exists(file_path):
    print(f"⚠️ File not found: {file_path}")
    print("➡️ Creating synthetic Advertising dataset automatically...")

    np.random.seed(42)
    df = pd.DataFrame({
        'TV': np.random.randint(10, 300, 100),
        'Radio': np.random.randint(5, 100, 100),
        'Newspaper': np.random.randint(0, 120, 100),
        'Sales': np.random.randint(5, 30, 100)
    })
    df.to_csv(file_path, index=False)
    print(f"✅ Synthetic dataset created and saved at: {file_path}")
else:
    print(f"✅ Loading dataset from: {file_path}")
    df = pd.read_csv(file_path)

# -------------------------------------------------------------------
# 2️⃣ Display dataset info
# -------------------------------------------------------------------
print("\n🔹 First few rows:")
print(df.head())
print("\n🔹 Summary:")
print(df.describe())

# -------------------------------------------------------------------
# 3️⃣ Train simple Linear Regression model
# -------------------------------------------------------------------
X = df[['TV', 'Radio', 'Newspaper']]
y = df['Sales']

model = LinearRegression()
model.fit(X, y)

print("\n✅ Model trained successfully.")
print("Coefficients:")
print(f" TV: {model.coef_[0]:.4f}")
print(f" Radio: {model.coef_[1]:.4f}")
print(f" Newspaper: {model.coef_[2]:.4f}")
print(f"Intercept: {model.intercept_:.4f}")

# -------------------------------------------------------------------
# 4️⃣ Predict sales and plot results
# -------------------------------------------------------------------
df['Predicted_Sales'] = model.predict(X)

plt.figure(figsize=(8,5))
plt.scatter(y, df['Predicted_Sales'], color='blue')
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")
plt.grid(True)
plt.tight_layout()

output_plot = r"C:\Users\Madhu\OneDrive\Desktop\Task4\Target\sales_prediction_plot.png"
plt.savefig(output_plot)
print(f"\n✅ Plot saved at: {output_plot}")
plt.show()

# -------------------------------------------------------------------
# 5️⃣ Save results
# -------------------------------------------------------------------
output_file = r"C:\Users\Madhu\OneDrive\Desktop\Task4\Target\Advertising_with_predictions.csv"
df.to_csv(output_file, index=False)
print(f"✅ Results saved to: {output_file}")
