# DA.py
# -------------------------------
# Data Analyst Task
# -------------------------------
# Objective: Find top 5 treatments by revenue and analyze patient feedback
import pandas as pd
import matplotlib.pyplot as plt
processed_path = (r"C:\Users\tanis\OneDrive\Desktop\fde\Lab 2\2.2\data_warehouse\processed_treatment_data.csv")
# 1. Load processed data
df = pd.read_csv(processed_path)
# Ensure numeric types
df['total_billing'] = pd.to_numeric(df['total_billing'], errors='coerce')
if 'patient_feedback_score' in df.columns:
    df['patient_feedback_score'] = pd.to_numeric(df['patient_feedback_score'], errors='coerce')
# 2. Analyse: Top 5 treatments by total billing
top_treatments = (
    df.groupby('treatment_id')['total_billing']
    .sum()
    .sort_values(ascending=False)
    .head(5)
    .reset_index()
)
# Average feedback score (NaNs skipped automatically)
avg_feedback = (
    df.groupby('treatment_id')['patient_feedback_score']
    .mean()
    .reset_index()
    .rename(columns={'patient_feedback_score': 'avg_feedback_score'})
)
# Merge for final report
report_df = pd.merge(top_treatments, avg_feedback, on='treatment_id', how='left')
# 3. Visualisation
# Plot 1: Bar chart for total billing
plt.figure(figsize=(8, 5))
plt.bar(report_df['treatment_id'], report_df['total_billing'], color='skyblue')
plt.title('Top 5 Treatments by Total Billing')
plt.xlabel('Treatment ID')
plt.ylabel('Total Billing Amount')
plt.grid(True, axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()
# Plot 2: Line chart for average feedback score
if report_df['avg_feedback_score'].notna().any():
    plt.figure(figsize=(8, 5))
    plt.plot(report_df['treatment_id'], report_df['avg_feedback_score'], marker='o', color='green', linewidth=2)
    plt.title('Average Patient Feedback Score for Top 5 Treatments')
    plt.xlabel('Treatment ID')
    plt.ylabel('Average Feedback Score')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()
else:
    print("No feedback scores available to plot.")
# 4. Feedback to Data Engineer
print("\n--- Feedback to Data Engineer ---")
if 'patient_feedback_score' in df.columns and df['patient_feedback_score'].isnull().sum() > 0:
    print("Some feedback scores are missing. Consider collecting more feedback data.")
if 'treatment_date' in df.columns and df['treatment_date'].isnull().sum() > 0:
    print("Some treatment_date entries couldn't be parsed. Please ensure date consistency.")
# 5. Final Report
print("\n--- Final Report ---")
print(report_df)
