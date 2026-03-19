# DIMENSION REDUCTION - PCA 

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# 1. Load data
df = pd.read_csv("student-mat.csv", sep=";")

print("Shape:", df.shape)

# 2. Encode categorical variables
le = LabelEncoder()
for col in df.select_dtypes(include=["object", "string"]).columns:
    df[col] = le.fit_transform(df[col])

# 3. Scale features
X = df.drop("G3", axis=1)
y = df["G3"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("Original dimensions:", X_scaled.shape[1])

# 4. Fit PCA (full)
pca_full = PCA(random_state=42)
pca_full.fit(X_scaled)

exp_var = pca_full.explained_variance_ratio_
cum_var = np.cumsum(exp_var)

# 5. Scree Plot
plt.figure(figsize=(7, 4))
plt.plot(range(1, len(exp_var) + 1), exp_var, "o-", color="steelblue")
plt.xlabel("Principal Component")
plt.ylabel("Explained Variance Ratio")
plt.title("Scree Plot")
plt.tight_layout()
plt.show()

# 6. Cumulative Variance Plot
n90 = np.argmax(cum_var >= 0.90) + 1
print(f"90% variance explained by {n90} components")

plt.figure(figsize=(7, 4))
plt.plot(range(1, len(cum_var) + 1), cum_var * 100, "o-", color="tomato")
plt.axhline(90, color="green", linestyle="--", label=f"90% -> {n90} PCs")
plt.xlabel("Number of Components")
plt.ylabel("Cumulative Explained Variance (%)")
plt.title("Cumulative Explained Variance")
plt.legend()
plt.tight_layout()
plt.show()

# 7. PCA 2D visualization
pca2 = PCA(n_components=2, random_state=42)
coords = pca2.fit_transform(X_scaled)

plt.figure(figsize=(7, 5))
sc = plt.scatter(coords[:, 0], coords[:, 1],
                 c=y, cmap="viridis", alpha=0.7)
plt.colorbar(sc, label="G3")
plt.xlabel(f"PC1 ({pca2.explained_variance_ratio_[0]*100:.1f}%)")
plt.ylabel(f"PC2 ({pca2.explained_variance_ratio_[1]*100:.1f}%)")
plt.title("PCA 2D Projection")
plt.tight_layout()
plt.show()

# ==============================
# BONUS: Compare R2 before/after PCA
# ==============================

# Original features
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

model_full = LinearRegression()
model_full.fit(X_train, y_train)
r2_full = r2_score(y_test, model_full.predict(X_test))

# PCA reduced features (90% variance)
pca_n = PCA(n_components=n90, random_state=42)
X_pca = pca_n.fit_transform(X_scaled)

X_train_pca, X_test_pca, y_train_pca, y_test_pca = train_test_split(
    X_pca, y, test_size=0.2, random_state=42
)

model_pca = LinearRegression()
model_pca.fit(X_train_pca, y_train_pca)
r2_pca = r2_score(y_test_pca, model_pca.predict(X_test_pca))

print("\n=== R2 Comparison ===")
print("Original features :", round(r2_full, 4))
print(f"PCA ({n90} PCs)      :", round(r2_pca, 4))

plt.figure(figsize=(6, 4))
labels = ["Original", f"PCA ({n90} PCs)"]
values = [r2_full, r2_pca]

plt.bar(labels, values, color=["steelblue", "salmon"], edgecolor="black")
plt.ylabel("R2")
plt.title("Linear Regression R2: Before vs After PCA")

for i, v in enumerate(values):
    plt.text(i, v + 0.01, f"{v:.3f}", ha="center")

plt.tight_layout()
plt.show()