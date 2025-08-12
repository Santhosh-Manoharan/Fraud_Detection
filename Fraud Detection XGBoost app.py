import streamlit as st
import pandas as pd
import joblib

# Load your trained XGBoost model
model_path = r"C:\Users\Santhosh\Documents\BIA\Python\Assignment\Capstone Project_Fraud_Detection\xgboost_best_model.joblib"
model = joblib.load(model_path)

st.set_page_config(page_title="Fraud Detection", layout="centered")
st.title("🚨 Fraud Detection App with XGBoost")

st.markdown("Enter transaction details below to detect potential fraud:")

# Input fields for all required features
col1, col2 = st.columns(2)

with col1:
    step = st.number_input("Transaction Step", min_value=1, value=1, help="Sequential step in the simulation")
    amount = st.number_input("Transaction Amount", min_value=0.0, value=100.0)
    oldbalanceOrig = st.number_input("Old Balance (Sender)", min_value=0.0, value=1000.0)
    newbalanceOrig = st.number_input("New Balance (Sender)", min_value=0.0, value=900.0)
    
with col2:
    oldbalanceDest = st.number_input("Old Balance (Destination)", min_value=0.0, value=0.0)
    newbalanceDest = st.number_input("New Balance (Destination)", min_value=0.0, value=100.0)
    
    # Transaction type selection
    transaction_type = st.selectbox(
        "Transaction Type", 
        ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
    )

# Create one-hot encoded features for transaction type
type_features = {
    'type_CASH_IN': 1 if transaction_type == 'CASH_IN' else 0,
    'type_CASH_OUT': 1 if transaction_type == 'CASH_OUT' else 0,
    'type_DEBIT': 1 if transaction_type == 'DEBIT' else 0,
    'type_PAYMENT': 1 if transaction_type == 'PAYMENT' else 0,
    'type_TRANSFER': 1 if transaction_type == 'TRANSFER' else 0
}

# Create DataFrame with the EXACT feature names and order your model expects
input_data = pd.DataFrame([{
    'step': int(step),
    'amount': float(amount),
    'oldbalanceOrg': float(oldbalanceOrig),  # Using the typo version to match your model
    'newbalanceOrig': float(newbalanceOrig),
    'oldbalanceDest': float(oldbalanceDest),
    'newbalanceDest': float(newbalanceDest),
    'type_CASH_IN': int(type_features['type_CASH_IN']),
    'type_CASH_OUT': int(type_features['type_CASH_OUT']),
    'type_DEBIT': int(type_features['type_DEBIT']),
    'type_PAYMENT': int(type_features['type_PAYMENT']),
    'type_TRANSFER': int(type_features['type_TRANSFER'])
}])

# Ensure the columns are in the exact order expected by the model
expected_column_order = ['step', 'amount', 'oldbalanceOrg', 'newbalanceOrig', 
                        'oldbalanceDest', 'newbalanceDest', 'type_CASH_IN', 
                        'type_CASH_OUT', 'type_DEBIT', 'type_PAYMENT', 'type_TRANSFER']
input_data = input_data[expected_column_order]

# Display input summary
st.subheader("Transaction Summary")
st.write(f"**Type:** {transaction_type}")
st.write(f"**Amount:** ${amount:,.2f}")
st.write(f"**Sender Balance:** ${oldbalanceOrig:,.2f} → ${newbalanceOrig:,.2f}")
st.write(f"**Destination Balance:** ${oldbalanceDest:,.2f} → ${newbalanceDest:,.2f}")

# Predict
if st.button("🔍 Detect Fraud", type="primary"):
    try:
        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]
        
        # Display results
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Fraud Probability", f"{probability:.1%}")
        
        with col2:
            if prediction == 1:
                st.error("🚨 **FRAUD DETECTED**")
            else:
                st.success("✅ **LEGITIMATE**")
        
        # Risk level indicator
        if probability >= 0.8:
            risk_level = "🔴 **Very High Risk**"
        elif probability >= 0.6:
            risk_level = "🟠 **High Risk**"
        elif probability >= 0.4:
            risk_level = "🟡 **Medium Risk**"
        elif probability >= 0.2:
            risk_level = "🟢 **Low Risk**"
        else:
            risk_level = "✅ **Very Low Risk**"
            
        st.markdown(f"**Risk Level:** {risk_level}")
            
    except Exception as e:
        st.error(f"Error making prediction: {str(e)}")
        st.write("Please check that all input values are valid.")

# Add some helpful information
st.markdown("---")
st.markdown("""
**How to use:**
1. Enter the transaction details in the form above
2. Select the transaction type from the dropdown
3. Click 'Detect Fraud' to get the prediction
4. The app will show the fraud probability and risk level

**Transaction Types:**
- **CASH_IN**: Cash deposit
- **CASH_OUT**: Cash withdrawal  
- **DEBIT**: Debit card transaction
- **PAYMENT**: Payment transaction
- **TRANSFER**: Money transfer
""")