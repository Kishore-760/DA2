# Customer Clustering on Retail Sales (Beginner Level)
# ---------------------------------------------------
# Objectives
# 1) Apply clustering (K-Means) on customer behavior data
# 2) Visualize clusters to understand customer types
# 3) Suggest simple marketing strategies for each cluster
#
# Tools: Python (pandas, scikit-learn, matplotlib)
# Deliverable: Jupyter Notebook with visualizations and cluster plots

# =============================
# 0. Imports & Setup
# =============================
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

plt.rcParams["figure.figsize"] = (8,5)
plt.rcParams["axes.grid"] = True

# =============================
# 1. Load Data
# =============================
# Put your CSV next to the notebook or update the path as needed
FILE_PATH = "Retail_Sales_Cleaned.csv"
df = pd.read_csv(FILE_PATH)

# Basic sanity checks
print("Rows, Columns:", df.shape)
print("Columns:", list(df.columns))
print(df.head())

# Parse datetime
if "sale_date" in df.columns:
    df["sale_date"] = pd.to_datetime(df["sale_date"], errors="coerce")
else:
    raise ValueError("Expected column 'sale_date' not found in dataset.")

# =============================
# 2. Build Customer-Level Features
# =============================
# We aggregate behavior per customer_id into intuitive features.

# Guard against missing columns
required_cols = {"customer_id", "total_sale", "quantity", "category"}
missing = required_cols - set(df.columns)
if missing:
    raise ValueError(f"Missing needed columns: {missing}")

# Drop rows without customer_id or total_sale
work = df.dropna(subset=["customer_id", "total_sale"]).copy()
work["customer_id"] = work["customer_id"].astype(int)

# For recency, use the latest date in data as the reference 'today'
max_date = work["sale_date"].max()
if pd.isna(max_date):
    raise ValueError("sale_date column has no valid dates; cannot compute recency.")

# Aggregate per transaction (assuming each row = one transaction)
# If your data can have multiple rows per transaction, adjust accordingly.
agg = work.groupby("customer_id").agg(
    total_spend=("total_sale", "sum"),
    transactions=("transactions_id", "nunique") if "transactions_id" in work.columns else ("sale_date", "count"),
    avg_items_per_order=("quantity", "mean"),
    first_purchase=("sale_date", "min"),
    last_purchase=("sale_date", "max"),
    category_variety=("category", pd.Series.nunique),
    avg_age=("age", "mean") if "age" in work.columns else ("sale_date", "count")
)

# Recency (days since last purchase from the max date in dataset)
agg["recency_days"] = (max_date - agg["last_purchase"]).dt.days

# Customer lifetime in months (active period)
agg["lifetime_months"] = np.maximum(((agg["last_purchase"] - agg["first_purchase"]).dt.days / 30.0).round(2), 0.01)

# Frequency per month
agg["orders_per_month"] = (agg["transactions"] / agg["lifetime_months"]).replace([np.inf, -np.inf], np.nan).fillna(0)

# Average order value
agg["avg_order_value"] = (agg["total_spend"] / agg["transactions"]).replace([np.inf, -np.inf], np.nan).fillna(0)

# Clean up optional age
if "avg_age" in agg.columns:
    # Fill missing ages with median age across customers
    age_median = agg["avg_age"].median()
    agg["avg_age"].fillna(age_median, inplace=True)

# Final feature set to cluster on (feel free to tweak)
feature_cols = [
    "total_spend",
    "transactions",
    "avg_order_value",
    "avg_items_per_order",
    "orders_per_month",
    "recency_days",
    "category_variety",
]

X = agg[feature_cols].copy()

# Replace any remaining NaNs
X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

print("\nFeature sample (first 5 rows):")
print(X.head())

# =============================
# 3. Scale Features
# =============================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# =============================
# 4. Choose K (Elbow & Silhouette)
# =============================
ks = range(2, 9)
inertias, silhouettes = [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = km.fit_predict(X_scaled)
    inertias.append(km.inertia_)
    sil = silhouette_score(X_scaled, labels)
    silhouettes.append(sil)

# Plot elbow (inertia)
plt.figure()
plt.plot(list(ks), inertias, marker="o")
plt.title("Elbow Method (Inertia vs K)")
plt.xlabel("Number of clusters (K)")
plt.ylabel("Inertia")
plt.show()

# Plot silhouette
plt.figure()
plt.plot(list(ks), silhouettes, marker="o")
plt.title("Silhouette Score vs K")
plt.xlabel("Number of clusters (K)")
plt.ylabel("Silhouette Score")
plt.show()

# Simple heuristic: pick K with maximum silhouette (ties -> smaller K)
best_k = int(ks[int(np.argmax(silhouettes))])
print(f"\nBest K by silhouette: {best_k}")

# =============================
# 5. Fit Final KMeans
# =============================
km_final = KMeans(n_clusters=best_k, n_init=25, random_state=42)
labels = km_final.fit_predict(X_scaled)

agg["cluster"] = labels
cluster_centers = pd.DataFrame(km_final.cluster_centers_, columns=feature_cols)
cluster_centers_unscaled = pd.DataFrame(
    scaler.inverse_transform(cluster_centers), columns=feature_cols
)

print("\nCluster counts:\n", agg["cluster"].value_counts().sort_index())
print("\nCluster centers (original scale):\n", cluster_centers_unscaled.round(2))

# =============================
# 6. Visualize Clusters (PCA 2D)
# =============================
pca = PCA(n_components=2, random_state=42)
points_2d = pca.fit_transform(X_scaled)

plt.figure(figsize=(8,6))
for c in sorted(agg["cluster"].unique()):
    idx = agg["cluster"] == c
    plt.scatter(points_2d[idx,0], points_2d[idx,1], s=25, alpha=0.7, label=f"Cluster {c}")
plt.title("Customer Clusters (PCA 2D)")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.legend()
plt.show()

# =============================
# 7. Cluster Profiles (Bar Chart of Means)
# =============================
profile = agg.groupby("cluster")[feature_cols].mean().round(2)

ax = profile.plot(kind="bar", subplots=False, rot=0, figsize=(10,6))
plt.title("Cluster Profiles (Feature Means)")
plt.ylabel("Mean Value (original units)")
plt.tight_layout()
plt.show()

# =============================
# 8. Simple Marketing Strategies by Cluster
# =============================
# We'll derive text suggestions based on rank of key metrics per cluster.
profiles = profile.copy()

# Normalize for ranking (0-1 per column)
profiles_norm = (profiles - profiles.min()) / (profiles.max() - profiles.min() + 1e-9)

strategies = {}
for c, row in profiles_norm.iterrows():
    high_spend = row["total_spend"] > 0.6
    high_freq = row["orders_per_month"] > 0.6
    high_aov  = row["avg_order_value"] > 0.6
    long_inactive = row["recency_days"] > 0.6  # larger means more days since last order

    notes = []
    if high_spend and high_freq:
        notes.append("VIPs: offer loyalty perks, early access, premium bundles.")
    if high_aov and not high_freq:
        notes.append("Big-ticket occasional buyers: send limited-time high-value offers, concierge support.")
    if high_freq and not high_aov:
        notes.append("Frequent small-basket shoppers: promote value packs, subscriptions, cross-sells.")
    if long_inactive:
        notes.append("Churn risk: win-back emails, reactivation coupons, reminders of new arrivals.")
    if not notes:
        notes.append("General nurture: periodic newsletters, tailored recommendations, social proof.")

    strategies[c] = notes

print("\nSuggested Marketing Strategies by Cluster:\n")
for c in sorted(strategies.keys()):
    print(f"Cluster {c}:")
    for i, line in enumerate(strategies[c], 1):
        print(f"  {i}. {line}")

# =============================
# 9. Save Outputs
# =============================
# a) Customer-level dataset with cluster labels
out_customers = agg.copy()
# keep only useful columns
keep_cols = [
    "total_spend","transactions","avg_order_value","avg_items_per_order",
    "orders_per_month","recency_days","category_variety","cluster"
]
(out_customers[keep_cols]
 .reset_index()
 .rename(columns={"index":"customer_id"})
 .to_csv("customer_clusters.csv", index=False))
print("\nSaved: customer_clusters.csv")

# b) Cluster centers for reference
cluster_centers_unscaled.round(2).to_csv("cluster_centers.csv", index_label="cluster")
print("Saved: cluster_centers.csv")

# =============================
# 10. What Next (Ideas)
# =============================
# - Add Recency-Frequency-Monetary (RFM) labels and compare with K-Means.
# - Try different feature sets (e.g., include time-of-day or gender mix).
# - Evaluate alternative algorithms: DBSCAN, Gaussian Mixture.
# - Build a simple dashboard (e.g., with Streamlit) to explore clusters interactively.
