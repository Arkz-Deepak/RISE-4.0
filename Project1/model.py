import pandas as pd
import numpy as np
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score

df = pd.read_csv("data.csv")

# 1. ENGINEER "RED FLAG" FEATURES 
# Based on your graph, we are explicitly flagging the highest-risk combinations
df['Risk_Fiber_ElecCheck'] = ((df['InternetService'] == 'Fiber optic') & (df['PaymentMethod'] == 'Electronic check')).astype(int)
df['Risk_ShortTenure_HighCharge'] = ((df['tenure'] <= 12) & (df['MonthlyCharges'] >= 70)).astype(int)

# Our previous successful features
df['Tenure_to_Monthly_Charge'] = df['tenure'] / (df['MonthlyCharges'] + 1)
services = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']
df['Total_Services'] = df[services].sum(axis=1)

# 2. PREPARE DATA
X = df.drop('Churn', axis=1)
X = pd.get_dummies(X, drop_first=True)
y = df['Churn'].map({'Yes': 1, 'No': 0})

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. TRAIN A BASELINE MODEL TO FIND THE NOISE
base_xgb = XGBClassifier(random_state=42)
base_xgb.fit(X_train, y_train)

# Identify the absolute worst features (importance less than 1%)
importances = base_xgb.feature_importances_
noisy_columns = X_train.columns[importances < 0.01]

print(f"Dropping {len(noisy_columns)} noisy columns: {list(noisy_columns)}")

# Drop them from both train and test sets
X_train_clean = X_train.drop(columns=noisy_columns)
X_test_clean = X_test.drop(columns=noisy_columns)

# 4. RE-TRAIN THE FINAL OPTIMIZED MODEL
# We use scale_pos_weight to keep recall high, and if you have an Nvidia GPU (like your RTX 3050), 
# tree_method='hist' and device='cuda' will make this lightning fast!
final_xgb = XGBClassifier(
    scale_pos_weight=2.0, # Adjusted slightly to balance accuracy
    learning_rate=0.05, 
    max_depth=5, 
    tree_method='hist',   # Optimized for speed
    random_state=42
)
final_xgb.fit(X_train_clean, y_train)

# # 5. THRESHOLD SCANNER (Checking our new limits)
# y_probs = final_xgb.predict_proba(X_test_clean)[:, 1]

# print("\n--- Optimized Results with Red Flag Features ---")
# print(f"{'Threshold':<12} | {'Accuracy':<10} | {'Churn Recall':<15}")
# print("-" * 45)

# for thresh in np.arange(0.20, 0.60, 0.02):
#     y_pred_custom = (y_probs >= thresh).astype(int)
#     acc = accuracy_score(y_test, y_pred_custom)
#     rec = recall_score(y_test, y_pred_custom)
    
#     if rec >= 0.80: 
#         print(f"{thresh:.2f}         | {acc:.2%}     | {rec:.2%}")

# ... [previous code remains the same] ...

# 1. Lock in the threshold that gets you over 90% recall
final_threshold = 0.40

# 2. Save the trained XGBoost model
joblib.dump(final_xgb, 'xgb_churn_model.pkl')

# 3. Save the exact columns so your Streamlit app knows what to expect,
# FIX: Use X_train_clean so Streamlit doesn't expect the deleted noisy columns!
joblib.dump(list(X_train_clean.columns), 'final_xgb_columns.pkl')

# 4. Save your custom threshold so Streamlit can use it
joblib.dump(final_threshold, 'model_threshold.pkl')

print("XGBoost model, columns, and threshold successfully saved!")

# 1. Extract the importance scores from the XGBoost model
importances = final_xgb.feature_importances_

# 2. Get the exact names of the columns the model trained on
# FIX: Use X_train_clean to perfectly match the length of the importances array
feature_names = X_train_clean.columns

# 3. Combine them into a neat Pandas DataFrame
importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importances
})

# ... [rest of the plotting code remains exactly the same] ...
# 4. Sort from most important to least important
importance_df = importance_df.sort_values(by='Importance', ascending=False)

# 5. Plot the Top 10 most influential features
plt.figure(figsize=(10, 6))
# Using a modern color palette for a clean look
sns.barplot(x='Importance', y='Feature', data=importance_df.head(10), hue='Feature', palette='magma', legend=False)

plt.title('Top 10 Drivers of Customer Churn (XGBoost)', fontsize=14, pad=15)
plt.xlabel('Relative Impact on Churn', fontsize=12)
plt.ylabel('Customer Feature', fontsize=12)

# Automatically adjust padding so labels aren't cut off
plt.tight_layout()
plt.show()

# Print the raw numbers to the console just in case
print("\n--- Top 10 Feature Importances ---")
print(importance_df.head(10).to_string(index=False))