#ML.py
# -------------------------------
# ML Engineer Task
# -------------------------------
# Objective: Classify VIP customers (classification) and group similar customers (clustering)

import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

# 1. Load processed sales data
processed_path = "data_warehouse/processed_sales_data.csv"
df = pd.read_csv(processed_path)

# 2. Feature Engineering for customers
customer_df = df.groupby("customer_id").agg({
    "total_revenue": "sum",
    "product_id": "count",  # purchase frequency
    "sale_price": "mean"    # average transaction value
}).rename(columns={"product_id": "purchase_frequency",
                   "sale_price": "avg_transaction_value"}).reset_index()

# 3. Preprocessing
scaler = StandardScaler()
features_scaled = scaler.fit_transform(customer_df[["total_revenue", "purchase_frequency", "avg_transaction_value"]])

# -------------------------------
# PART A: Clustering (K-Means)
# -------------------------------
print("\n--- K-Means Clustering ---")
kmeans = KMeans(n_clusters=2, random_state=42)
customer_df["cluster"] = kmeans.fit_predict(features_scaled)

# Label clusters as VIP/Non-VIP based on avg revenue
cluster_avg_revenue = customer_df.groupby("cluster")["total_revenue"].mean()
vip_cluster = cluster_avg_revenue.idxmax()
customer_df["VIP_status_cluster"] = customer_df["cluster"].apply(lambda x: 1 if x == vip_cluster else 0)

print(customer_df[["customer_id", "total_revenue", "purchase_frequency", "avg_transaction_value", "VIP_status_cluster"]].head())

# -------------------------------
# PART B: Classification (Logistic Regression)
# -------------------------------
print("\n--- Logistic Regression Classification ---")
# Here we use the cluster-based VIP_status as labels for supervised learning
X = features_scaled
y = customer_df["VIP_status_cluster"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

clf = LogisticRegression()
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# -------------------------------
# Reverse ETL: Save enriched data
# -------------------------------
df = df.merge(customer_df[["customer_id", "VIP_status_cluster"]], on="customer_id", how="left")
df.to_csv("data_warehouse/processed_with_vip.csv", index=False)
print("\nEnriched dataset saved to data_warehouse/processed_with_vip.csv")
