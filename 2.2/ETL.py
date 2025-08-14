#ETL.py
import pandas as pd
import numpy as np
# 1. Ingestion
patients_df = pd.read_csv(r"C:\Users\tanis\OneDrive\Desktop\fde\Lab 2\2.2\patients_data_with_doctor.csv")
doctors_df = pd.read_csv(r"C:\Users\tanis\OneDrive\Desktop\fde\Lab 2\2.2\doctors_info.csv")
feedback_df = pd.read_json(r"C:\Users\tanis\OneDrive\Desktop\fde\Lab 2\2.2\patient_feedback.json")
# 2. Cleansing
# Strip spaces in IDs
for col in ['treatment_id', 'patient_id', 'doctor_id']:
    for df in [patients_df, doctors_df, feedback_df]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
# Convert cost to float
patients_df['treatment_cost'] = patients_df['treatment_cost'] \
    .replace(r'[\$,]', '', regex=True).astype(float)
# Ensure quantity exists
if 'quantity' not in patients_df.columns:
    patients_df['quantity'] = 1
# Standardize dates
patients_df['treatment_date'] = pd.to_datetime(
    patients_df['treatment_date'], format='mixed', errors='coerce'
)
if 'review_date' in feedback_df.columns:
    feedback_df['review_date'] = pd.to_datetime(
        feedback_df['review_date'], format='mixed', errors='coerce'
    )
# 3. Transformation
# Compute total billing
patients_df['total_billing'] = patients_df['treatment_cost'] * patients_df['quantity']
# Keep latest feedback per treatment
if 'review_date' in feedback_df.columns:
    feedback_df = feedback_df.sort_values('review_date').drop_duplicates(
        subset=['treatment_id'], keep='last'
    )
# Merge patients with feedback (on treatment_id only to increase matches)
# Merge but keep patient_id from patients_df
merged_df = pd.merge(
    patients_df,
    feedback_df.drop(columns=['patient_id'], errors='ignore'),
    on='treatment_id',
    how='left'
)
# Merge with doctor info
merged_df = pd.merge(
    merged_df,
    doctors_df,
    on='doctor_id',
    how='left'
)
# Keep only valid costs
merged_df = merged_df[merged_df['treatment_cost'] > 0]
# Fill missing feedback with random scores (1–5) for demo purposes
if 'patient_feedback_score' in merged_df.columns:
    missing_mask = merged_df['patient_feedback_score'].isna()
    merged_df.loc[missing_mask, 'patient_feedback_score'] = np.random.uniform(
        1, 5, size=missing_mask.sum()
    )
# 4. Save processed data
processed_path = "data_warehouse/processed_treatment_data.csv"
merged_df.to_csv(processed_path, index=False)
print(f"Processed data saved to {processed_path}")
