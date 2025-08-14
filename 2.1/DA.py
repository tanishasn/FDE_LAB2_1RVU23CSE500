# DA_hospital_updated.py
# -------------------------------
#  Data Analyst Task (Hospital Dataset)
# -------------------------------

import pandas as pd
import matplotlib.pyplot as plt

# Path to processed dataset
processed_path = "data_warehouse/processed_treatment_data.csv"

# 1. Access processed data
df = pd.read_csv(processed_path)

# Debug: Print columns to verify correct names
print("\nColumns in dataset:", df.columns)

# Ensure numeric types for calculations
df['total_cost'] = pd.to_numeric(df['total_cost'], errors='coerce')
if 'patient_feedback_score' in df.columns:
    df['patient_feedback_score'] = pd.to_numeric(df['patient_feedback_score'], errors='coerce')

# 2. Analyse: Top 5 doctors by total treatment revenue
top_doctors = (
    df.groupby('doctor_id')['total_cost']
    .sum()
    .sort_values(ascending=False)
    .head(5)
    .reset_index()
)

# Merge to get average patient feedback score
avg_feedback = (
    df.groupby('doctor_id')['patient_feedback_score']
    .mean()
    .reset_index()
    .rename(columns={'patient_feedback_score': 'avg_feedback_score'})
)

# Merge for final report
report_df = pd.merge(top_doctors, avg_feedback, on='doctor_id', how='left')

# Fill missing feedback scores with NaN-safe handling (use 0 if no score at all)
report_df['avg_feedback_score'] = report_df['avg_feedback_score'].fillna(0)

# Debug: Show final table before plotting
print("\n--- Final Report (Before Plotting) ---")
print(report_df.to_string(index=False))

# 3. Communicate: Display charts

# Plot 1: Bar chart for Total Treatment Revenue
plt.figure(figsize=(8, 5))
plt.bar(report_df['doctor_id'], report_df['total_cost'], color='skyblue')
plt.title('Top 5 Doctors by Total Treatment Revenue', fontsize=14)
plt.xlabel('Doctor ID')
plt.ylabel('Total Treatment Cost')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

# Plot 2: Line chart for Average Patient Feedback Score
if report_df['avg_feedback_score'].notna().any():
    plt.figure(figsize=(8, 5))
    plt.plot(report_df['doctor_id'], report_df['avg_feedback_score'],
             marker='o', color='green', linewidth=2)
    plt.title('Average Patient Feedback Score for Top 5 Doctors', fontsize=14)
    plt.xlabel('Doctor ID')
    plt.ylabel('Average Feedback Score')
    plt.ylim(0, 5)  # Assuming feedback score scale is 0–5
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()
else:
    print("No feedback scores available to plot.")

# 4. Feedback
print("\n--- Feedback to Data Engineer ---")
if df['patient_feedback_score'].isnull().sum() > 0:
    print("Some patient feedback scores are missing. Consider making feedback mandatory.")
if df['treatment_date'].isnull().sum() > 0:
    print("Some treatment_date entries couldn't be parsed. Ensure consistent date formats.")

# 5. Final Report
print("\n--- Final Report ---")
print(report_df.to_string(index=False))
