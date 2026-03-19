# MODEL INTERPRETATION - XAI 

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score

# 1. Load data
df = pd.read_csv("student-mat.csv", sep=";")

# 2. Encode categorical variables
le = LabelEncoder()
for col in df.select_dtypes(include=["object", "string"]).columns:
    df[col] = le.fit_transform(df[col])

# 3. Create Pass/Fail label
df["pass"] = (df["G3"] >= 10).astype(int)

# 4. Split features and target
X = df.drop(["G3", "pass"], axis=1)
y = df["pass"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Train Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

# 6. Evaluate
acc = accuracy_score(y_test, rf.predict(X_test))
print("Accuracy:", round(acc, 4))

# 7. Feature Importance (Random Forest)
importance = pd.Series(rf.feature_importances_, index=X.columns)
importance = importance.sort_values(ascending=False)

print("\nTop 10 important features:")
print(importance.head(10).round(4).to_string())

plt.figure(figsize=(8, 5))
importance.head(10).sort_values().plot(kind="barh", color="steelblue", edgecolor="black")
plt.title("Top 10 Feature Importances (Random Forest)")
plt.xlabel("Importance")
plt.tight_layout()
plt.show()

# BONUS: Permutation Importance

perm = permutation_importance(rf, X_test, y_test, n_repeats=10, random_state=42)

perm_importance = pd.Series(perm.importances_mean, index=X.columns)
perm_importance = perm_importance.sort_values(ascending=False)

print("\nTop 10 permutation importances:")
print(perm_importance.head(10).round(4).to_string())

plt.figure(figsize=(8, 5))
perm_importance.head(10).sort_values().plot(kind="barh", color="salmon", edgecolor="black")
plt.title("Top 10 Permutation Importances")
plt.xlabel("Mean Decrease in Accuracy")
plt.tight_layout()
plt.show()