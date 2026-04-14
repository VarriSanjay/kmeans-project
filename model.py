import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import pickle

print("Step 1: Starting...")

# Load dataset
df = pd.read_csv("mall_customers.csv")
print("Step 2: Dataset loaded")

print("Columns are:", df.columns)

# Select features
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]
print("Step 3: Features selected")

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("Step 4: Scaling done")

# WCSS
wcss = []
for k in range(1, 11):
    print(f"Running KMeans for k={k}")
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

print("Step 5: WCSS done")

# Plot
plt.plot(range(1, 11), wcss, marker='o')
plt.savefig("elbow_plot.png")
plt.close()
print("Step 6: Plot done")

# Final model
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
kmeans.fit(X_scaled)
print("Step 7: Model trained")

# Save
with open("model.pkl", "wb") as f:
    pickle.dump(kmeans, f)

with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("Step 8: Model saved SUCCESSFULLY")