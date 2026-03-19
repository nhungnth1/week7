# CLUSTERING - KMEANS 
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# 1. Load data
df = pd.read_csv("student-mat.csv", sep=";")

print("Shape:", df.shape)

# 2. Encode categorical variables
le = LabelEncoder()
for col in df.select_dtypes(include=["object", "string"]).columns:
    df[col] = le.fit_transform(df[col])

# 3. Scale features (K-Means rất nhạy với scale)
X = df.drop("G3", axis=1)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Elbow Method (để tham khảo K)
inertias = []
K_range = range(2, 7)

for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)

plt.figure(figsize=(6, 4))
plt.plot(list(K_range), inertias, "bo-")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.tight_layout()
plt.show()

# 5. Chọn K = 3 (đơn giản, dễ giải thích)
k = 3
kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
df["cluster"] = kmeans.fit_predict(X_scaled)

print("\nCluster sizes:")
print(df["cluster"].value_counts().sort_index())

# 6. PCA 2D để visualize clusters
pca = PCA(n_components=2, random_state=42)
coords = pca.fit_transform(X_scaled)

df["PC1"] = coords[:, 0]
df["PC2"] = coords[:, 1]

plt.figure(figsize=(7, 5))
sns.scatterplot(data=df, x="PC1", y="PC2", hue="cluster", palette="Set2", s=70)
plt.title("K-Means Clustering (K=3) - PCA 2D")
plt.tight_layout()
plt.show()

# 7. Cluster profiles (chỉ giữ vài cột quan trọng)
profile_cols = ["G1", "G2", "G3", "studytime", "failures", "absences"]
profile = df.groupby("cluster")[profile_cols].mean().round(2)

print("\n=== Cluster Profiles ===")
print(profile)