# CLASSIFICATION - PASS / FAIL

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, roc_auc_score, roc_curve)

# 1. Load data
df = pd.read_csv("student-mat.csv", sep=";")

# 2. Tạo nhãn Pass/Fail  (G3 >= 10 → Pass=1, else Fail=0)
df["pass"] = (df["G3"] >= 10).astype(int)
print("Pass:", df["pass"].sum(), "| Fail:", (df["pass"] == 0).sum())

# 3. Encode categorical variables
le = LabelEncoder()
for col in df.select_dtypes(include=["object", "string"]).columns:
    df[col] = le.fit_transform(df[col])

# 4. Split features and target
X = df.drop(["G3", "pass"], axis=1)
y = df["pass"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Train model
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train, y_train)

# 6. Predict
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# 7. Evaluate
print("\n=== CLASSIFICATION REPORT ===")
print(classification_report(y_test, y_pred, target_names=["Fail", "Pass"]))
print("Accuracy :", round(accuracy_score(y_test, y_pred), 4))
print("AUC-ROC  :", round(roc_auc_score(y_test, y_prob), 4))

# 8. Confusion matrix
plt.figure(figsize=(5, 4))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Fail", "Pass"],
            yticklabels=["Fail", "Pass"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.show()

# 9. ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_prob)
auc = roc_auc_score(y_test, y_prob)

plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, color="steelblue", lw=2, label=f"AUC = {auc:.3f}")
plt.plot([0, 1], [0, 1], "r--", lw=1)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve — Pass/Fail")
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()

# ==============================
# BONUS: WITHOUT G1, G2
# ==============================

X2 = df.drop(["G1", "G2", "G3", "pass"], axis=1)
y2 = df["pass"]

X_train2, X_test2, y_train2, y_test2 = train_test_split(
    X2, y2, test_size=0.2, random_state=42, stratify=y2
)

model2 = LogisticRegression(max_iter=1000, random_state=42)
model2.fit(X_train2, y_train2)
y_pred2 = model2.predict(X_test2)
y_prob2 = model2.predict_proba(X_test2)[:, 1]

print("\n=== MODEL WITHOUT G1, G2 ===")
print("Accuracy :", round(accuracy_score(y_test2, y_pred2), 4))
print("AUC-ROC  :", round(roc_auc_score(y_test2, y_prob2), 4))

# So sánh 2 model
labels = ["With G1, G2", "Without G1, G2"]
accs   = [accuracy_score(y_test, y_pred), accuracy_score(y_test2, y_pred2)]
aucs   = [roc_auc_score(y_test, y_prob),  roc_auc_score(y_test2, y_prob2)]

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, vals, metric in zip(axes, [accs, aucs], ["Accuracy", "AUC-ROC"]):
    ax.bar(labels, vals, color=["steelblue", "salmon"], edgecolor="black", width=0.4)
    ax.set_ylim(0, 1); ax.set_title(f"{metric} Comparison", fontweight="bold")
    ax.set_ylabel(metric)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontweight="bold")

plt.suptitle("Impact of Removing G1 & G2 on Classification", fontweight="bold")
plt.tight_layout()
plt.show()
