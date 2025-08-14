# ML.py
# -------------------------------
# ML Engineer Task
# -------------------------------
# Objective: Classify VIP patients (classification) and group similar patients (clustering)
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
# 1. Load processed treatment data
processed_path = "data_warehouse/processed_treatment_data.csv"
df = pd.read_csv(processed_path)
# Ensure numeric and handle missing values
df['total_billing'] = pd.to_numeric(df['total_billing'], errors='coerce').fillna(0)
df['quantity'] = pd.to_numeric(df.get('quantity', 1), errors='coerce').fillna(1)
df['treatment_cost'] = pd.to_numeric(df['treatment_cost'], errors='coerce').fillna(0)
# 2. Feature Engineering for patients
patient_df = df.groupby("patient_id").agg({
    "total_billing": "sum",          # total spend
    "quantity": "sum",               # number of treatments
    "treatment_cost": "mean"         # average treatment cost
}).rename(columns={
    "quantity": "treatment_count",
    "treatment_cost": "avg_treatment_cost"
}).reset_index()
# 3. Preprocessing
scaler = StandardScaler()
features_scaled = scaler.fit_transform(
    patient_df[["total_billing", "treatment_count", "avg_treatment_cost"]]
)
# -------------------------------
# PART A: Clustering (K-Means)
# -------------------------------
print("\n--- K-Means Clustering ---")
kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
patient_df["cluster"] = kmeans.fit_predict(features_scaled)
# Label clusters as VIP/Non-VIP based on avg total billing
cluster_avg_billing = patient_df.groupby("cluster")["total_billing"].mean()
vip_cluster = cluster_avg_billing.idxmax()
patient_df["VIP_status_cluster"] = patient_df["cluster"].apply(lambda x: 1 if x == vip_cluster else 0)
print(patient_df[["patient_id", "total_billing", "treatment_count", "avg_treatment_cost", "VIP_status_cluster"]].head())
# -------------------------------
# PART B: Classification (Logistic Regression)
# -------------------------------
print("\n--- Logistic Regression Classification ---")
X = features_scaled
y = patient_df["VIP_status_cluster"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)
clf = LogisticRegression()
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
# -------------------------------
# Reverse ETL: Save enriched data
# -------------------------------
df = df.merge(patient_df[["patient_id", "VIP_status_cluster"]], on="patient_id", how="left")
df.to_csv("data_warehouse/processed_with_vip.csv", index=False)
print("\nEnriched dataset saved to data_warehouse/processed_with_vip.csv")
