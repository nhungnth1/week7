# EDA - EXPLORATORY DATA ANALYSIS 

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load data
df = pd.read_csv("student-mat.csv", sep=";")

print("Shape:", df.shape)
print("Missing values:", df.isnull().sum().sum())

# 2. Distribution of G1, G2, G3
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

for ax, col, color in zip(axes, ["G1", "G2", "G3"], ["steelblue", "orange", "tomato"]):
    ax.hist(df[col], bins=20, color=color, edgecolor="black", alpha=0.85)
    ax.axvline(df[col].mean(), color="red", linestyle="--", lw=2,
               label=f"Mean = {df[col].mean():.1f}")
    ax.set_title(f"Distribution of {col}")
    ax.set_xlabel("Grade")
    ax.set_ylabel("Count")
    ax.legend()

plt.suptitle("Grade Distributions")
plt.tight_layout()
plt.show()

# 3. G3 by gender
plt.figure(figsize=(6, 4))
sns.boxplot(data=df, x="sex", y="G3", hue="sex", palette="Set2", legend=False)
plt.title("G3 by Gender")
plt.xlabel("Sex")
plt.ylabel("G3")
plt.tight_layout()
plt.show()

print("\nMean G3 by sex:")
print(df.groupby("sex")["G3"].mean().round(2))

# 4. Study time and absences vs G3
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

sns.boxplot(data=df, x="studytime", y="G3", hue="studytime",
            ax=axes[0], palette="Greens", legend=False)
axes[0].set_title("G3 vs Study Time")
axes[0].set_xlabel("Study Time")
axes[0].set_ylabel("G3")

axes[1].scatter(df["absences"], df["G3"], alpha=0.6, color="purple")
z = np.polyfit(df["absences"], df["G3"], 1)
xs = np.linspace(0, df["absences"].max(), 100)
axes[1].plot(xs, np.poly1d(z)(xs), "r--", lw=2)
axes[1].set_title("G3 vs Absences")
axes[1].set_xlabel("Absences")
axes[1].set_ylabel("G3")

plt.tight_layout()
plt.show()

# 5. Failures vs G3
plt.figure(figsize=(6, 4))
sns.boxplot(data=df, x="failures", y="G3", hue="failures", palette="Reds", legend=False)
plt.title("G3 vs Number of Past Failures")
plt.xlabel("Failures")
plt.ylabel("G3")
plt.tight_layout()
plt.show()

print("\nMean G3 by failures:")
print(df.groupby("failures")["G3"].mean().round(2))

# 6. Top correlations with G3
corr = df.corr(numeric_only=True)
g3_corr = corr["G3"].drop("G3").abs().sort_values(ascending=False)

print("\nTop 10 features correlated with G3:")
print(g3_corr.head(10).round(3).to_string())

plt.figure(figsize=(8, 4))
g3_corr.head(10).plot(kind="bar", color="skyblue", edgecolor="black")
plt.title("Top 10 Features Correlated with G3")
plt.ylabel("|Correlation|")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()