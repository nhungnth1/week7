# ETHICAL - BIAS & FAIRNESS 

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# 1. Load data
df = pd.read_csv("student-mat.csv", sep=";")

# Keep original sensitive attribute
sex_raw = df["sex"].copy()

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

# Align sensitive attribute with test set
sex_test = sex_raw.loc[X_test.index]

# 5. Train model
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

# 6. Predict
y_pred = rf.predict(X_test)

# 7. Overall performance
acc = accuracy_score(y_test, y_pred)
print("Overall Accuracy:", round(acc, 4))

# 8. Fairness by gender
results = []
for group in ["F", "M"]:
    idx = (sex_test == group)
    acc_group = accuracy_score(y_test[idx], y_pred[idx])
    pred_pass_rate = y_pred[idx].mean()

    results.append({
        "Group": "Female" if group == "F" else "Male",
        "Accuracy": round(acc_group, 4),
        "Predicted Pass Rate": round(pred_pass_rate, 4),
        "N": int(idx.sum())
    })

fair_df = pd.DataFrame(results)

print("\n=== Fairness by Gender ===")
print(fair_df.to_string(index=False))

# 9. Disparate Impact Ratio
rates = fair_df["Predicted Pass Rate"]
di_ratio = rates.min() / rates.max()

print("\nDisparate Impact Ratio:", round(di_ratio, 4))
if di_ratio >= 0.8:
    print("Fairness check: FAIR (>= 0.8)")
else:
    print("Fairness check: POTENTIAL BIAS (< 0.8)")

# 10. Plot fairness comparison
plt.figure(figsize=(8, 4))

x = range(len(fair_df))
width = 0.35

plt.bar([i - width/2 for i in x], fair_df["Accuracy"], width,
        label="Accuracy", edgecolor="black")
plt.bar([i + width/2 for i in x], fair_df["Predicted Pass Rate"], width,
        label="Predicted Pass Rate", edgecolor="black")

plt.xticks(list(x), fair_df["Group"])
plt.ylim(0, 1)
plt.title("Fairness Comparison by Gender")
plt.ylabel("Score")
plt.legend()
plt.tight_layout()
plt.show()

# 11. Simple recommendations
print("\n=== Fairness Recommendations ===")
print("- Monitor model performance separately for different groups.")
print("- Be careful when using sensitive features such as sex.")
print("- AI should support teachers, not replace human judgment.")