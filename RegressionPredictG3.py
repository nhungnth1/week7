# REGRESSION - PREDICT G3 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 1. Load data
df = pd.read_csv("student-mat.csv", sep=";")

print("Shape:", df.shape)

# 2. Plot distribution of G3
plt.figure(figsize=(6, 4))
sns.histplot(df["G3"], bins=20, kde=False, edgecolor="black")
plt.title("Distribution of Final Grade (G3)")
plt.xlabel("G3")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

# 3. Encode categorical variables
le = LabelEncoder()
cat_cols = df.select_dtypes(include=["object", "string"]).columns
for col in cat_cols:
    df[col] = le.fit_transform(df[col])

# 4. Split features and target
X = df.drop("G3", axis=1)
y = df["G3"]

# 5. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6. Train model
model = LinearRegression()
model.fit(X_train, y_train)

# 7. Predict
y_pred = model.predict(X_test)

# 8. Evaluate
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n=== MODEL WITH G1, G2 ===")
print("RMSE:", round(rmse, 4))
print("R2  :", round(r2, 4))

# 9. Plot actual vs predicted
plt.figure(figsize=(6, 6))
plt.scatter(y_test, y_pred, alpha=0.7)
plt.plot([0, 20], [0, 20], color="red", linestyle="--")
plt.xlabel("Actual G3")
plt.ylabel("Predicted G3")
plt.title("Actual vs Predicted G3")
plt.tight_layout()
plt.show()

# BONUS: WITHOUT G1, G2

X2 = df.drop(["G1", "G2", "G3"], axis=1)
y2 = df["G3"]

X_train2, X_test2, y_train2, y_test2 = train_test_split(
    X2, y2, test_size=0.2, random_state=42
)

model2 = LinearRegression()
model2.fit(X_train2, y_train2)

y_pred2 = model2.predict(X_test2)

rmse_without = np.sqrt(mean_squared_error(y_test2, y_pred2))
r2_without = r2_score(y_test2, y_pred2)

print("\n=== MODEL WITHOUT G1, G2 ===")
print("RMSE:", round(rmse_without, 4))
print("R2  :", round(r2_without, 4))

# 10. Compare 2 models
labels = ["With G1, G2", "Without G1, G2"]
r2_values = [r2, r2_without]

plt.figure(figsize=(6, 4))
plt.bar(labels, r2_values, color=["steelblue", "salmon"], edgecolor="black")
plt.title("R2 Comparison")
plt.ylabel("R2")
plt.ylim(0, 1)

for i, v in enumerate(r2_values):
    plt.text(i, v + 0.01, f"{v:.3f}", ha="center")

plt.tight_layout()
plt.show()