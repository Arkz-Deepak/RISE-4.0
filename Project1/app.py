import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go

# --- 1. LOAD ARTIFACTS ---
# Loading the final model, the clean column list, and your custom 0.40 threshold
model = joblib.load('xgb_churn_model.pkl')
model_columns = joblib.load('final_xgb_columns.pkl')
threshold = joblib.load('model_threshold.pkl')

st.set_page_config(page_title="Churn Predictor", page_icon="📉", layout="centered")

st.title("📉 Customer Churn Prediction App")
st.markdown("Enter the customer's details below to see if they are at risk of leaving.")
st.markdown("---")

# --- 2. USER INPUTS ---
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Demographics")
    gender = st.selectbox("Gender", ["Male", "Female"])
    senior_citizen = st.selectbox("Senior Citizen?", ["No", "Yes"])
    partner = st.selectbox("Has Partner?", ["No", "Yes"])
    dependents = st.selectbox("Has Dependents?", ["No", "Yes"])

with col2:
    st.subheader("Account Info")
    tenure = st.number_input("Tenure (Months)", min_value=0, max_value=100, value=12)
    contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    paperless = st.selectbox("Paperless Billing?", ["No", "Yes"])
    payment_method = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
    monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, value=85.0)
    total_charges = st.number_input("Total Charges ($)", min_value=0.0, value=1020.0)

with col3:
    st.subheader("Services")
    internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    phone_service = st.selectbox("Phone Service?", ["No", "Yes"])
    multiple_lines = st.selectbox("Multiple Lines?", ["No", "Yes"])
    online_security = st.selectbox("Online Security?", ["No", "Yes"])
    online_backup = st.selectbox("Online Backup?", ["No", "Yes"])
    device_protection = st.selectbox("Device Protection?", ["No", "Yes"])
    tech_support = st.selectbox("Tech Support?", ["No", "Yes"])
    streaming_tv = st.selectbox("Streaming TV?", ["No", "Yes"])
    streaming_movies = st.selectbox("Streaming Movies?", ["No", "Yes"])

st.markdown("---")

# --- 3. PREDICTION LOGIC ---
if st.button("Predict Churn Risk", use_container_width=True):
    
    # Bundle all inputs into a dictionary
    input_data = {
        'gender': gender, 'SeniorCitizen': senior_citizen, 'Partner': partner, 
        'Dependents': dependents, 'tenure': tenure, 'PhoneService': phone_service, 
        'MultipleLines': multiple_lines, 'InternetService': internet_service, 
        'OnlineSecurity': online_security, 'OnlineBackup': online_backup, 
        'DeviceProtection': device_protection, 'TechSupport': tech_support, 
        'StreamingTV': streaming_tv, 'StreamingMovies': streaming_movies, 
        'Contract': contract, 'PaperlessBilling': paperless, 
        'PaymentMethod': payment_method, 'MonthlyCharges': monthly_charges, 
        'TotalCharges': total_charges
    }
    
    df_input = pd.DataFrame([input_data])
    
    # 3a. Standard Preprocessing
    df_input['gender'] = df_input['gender'].map({'Male': 0, 'Female': 1})
    df_input['SeniorCitizen'] = df_input['SeniorCitizen'].map({'Yes': 1, 'No': 0})
    
    yes_no_cols = ['Partner', 'Dependents', 'PhoneService', 'MultipleLines', 
                   'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 
                   'TechSupport', 'StreamingTV', 'StreamingMovies', 'PaperlessBilling']
    for col in yes_no_cols:
        df_input[col] = df_input[col].map({'Yes': 1, 'No': 0})
    
    # 3b. Engineer Our Custom Features
    # Red Flag 1: Fiber Optic + Electronic Check
    df_input['Risk_Fiber_ElecCheck'] = ((df_input['InternetService'] == 'Fiber optic') & (df_input['PaymentMethod'] == 'Electronic check')).astype(int)
    
    # Red Flag 2: Short Tenure + High Charge
    df_input['Risk_ShortTenure_HighCharge'] = ((df_input['tenure'] <= 12) & (df_input['MonthlyCharges'] >= 70)).astype(int)
    
    # Value & Loyalty Metrics
    df_input['Tenure_to_Monthly_Charge'] = df_input['tenure'] / (df_input['MonthlyCharges'] + 1)
    services = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']
    df_input['Total_Services'] = df_input[services].sum(axis=1)
    
    # 3c. Encode and Align
    df_encoded = pd.get_dummies(df_input)
    df_encoded = df_encoded.reindex(columns=model_columns, fill_value=0)
    
    # 3d. Make the Prediction
    churn_probability = model.predict_proba(df_encoded)[0, 1]
    prediction = 1 if churn_probability >= threshold else 0
    
    # --- 4. DISPLAY RESULTS ---
    st.subheader("Prediction Results")
    res_col1, res_col2 = st.columns([1, 1.5])
    
    with res_col1:
        st.write("") # Spacing
        st.write("") # Spacing
        if prediction == 1:
            st.error("🚨 **HIGH RISK**\n\nThis customer is likely to **CHURN**.")
            st.caption(f"The probability crossed your {threshold:.0%} danger threshold.")
        else:
            st.success("✅ **SAFE**\n\nThis customer is likely to **STAY**.")
            st.caption(f"The probability is below your {threshold:.0%} danger threshold.")
            
    with res_col2:
        # Build the dynamic Plotly Gauge Chart
        fig = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = churn_probability * 100,
            number = {'suffix': "%", 'font': {'size': 40}},
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "Flight Risk Probability", 'font': {'size': 20}},
            gauge = {
                'axis': {'range': [0, 100], 'tickwidth': 1},
                'bar': {'color': "darkred" if prediction == 1 else "darkgreen"},
                'bgcolor': "white",
                'borderwidth': 2,
                'bordercolor': "gray",
                'steps': [
                    {'range': [0, threshold * 100], 'color': "rgba(0, 255, 0, 0.1)"},
                    {'range': [threshold * 100, 100], 'color': "rgba(255, 0, 0, 0.1)"}],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': threshold * 100}
            }
        ))
        
        fig.update_layout(height=250, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)