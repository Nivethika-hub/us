import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# Step 1: Load and train model (without CoapplicantIncome)
@st.cache_data
def train_model():
    data = pd.read_csv("train.csv")
    data.drop('Loan_ID', axis=1, inplace=True)
    data.ffill(inplace=True)

    # Rename 'Dependents' to 'Family Members' if needed
    if 'Dependents' in data.columns:
        data.rename(columns={'Dependents': 'Family Members'}, inplace=True)

    # Drop CoapplicantIncome if it exists
    if 'CoapplicantIncome' in data.columns:
        data.drop('CoapplicantIncome', axis=1, inplace=True)

    # Encode categorical features
    le = LabelEncoder()
    for col in data.select_dtypes(include='object').columns:
        data[col] = le.fit_transform(data[col])

    X = data.drop('Loan_Status', axis=1)
    y = le.fit_transform(data['Loan_Status'])

    model = RandomForestClassifier(random_state=42)
    model.fit(X, y)
    return model

model = train_model()

# Step 2: UI
st.title("💰 Loan Default Prediction App")
st.markdown("Fill the form to check whether the loan will be **Repaid** or **Defaulted**.")

# Step 3: Input form (no CoapplicantIncome)
gender = st.selectbox("Gender", ["Male", "Female"])
married = st.selectbox("Married", ["Yes", "No"])
family_members = st.selectbox("Family Members", [0, 1, 2, 3])
education = st.selectbox("Education", ["Graduate", "Not Graduate"])
self_employed = st.selectbox("Self Employed", ["Yes", "No"])
applicant_income = st.number_input("Applicant Income", min_value=0)
loan_amount = st.number_input("Loan Amount (in thousands)", min_value=0)
loan_term = st.selectbox("Loan Term", [360, 300, 240, 180, 120, 60])
credit_history = st.selectbox("Credit History", [1, 0])
property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

# Step 4: Prepare input
input_data = pd.DataFrame([{
    'Gender': 1 if gender == "Male" else 0,
    'Married': 1 if married == "Yes" else 0,
    'Family Members': int(family_members),
    'Education': 0 if education == "Graduate" else 1,
    'Self_Employed': 1 if self_employed == "Yes" else 0,
    'ApplicantIncome': applicant_income,
    'LoanAmount': loan_amount,
    'Loan_Amount_Term': loan_term,
    'Credit_History': credit_history,
    'Property_Area': {"Urban": 2, "Semiurban": 1, "Rural": 0}[property_area]
}])

# Step 5: Prediction
if st.button("Predict"):
    try:
        prediction = model.predict(input_data)[0]
        if prediction == 1:
            st.success("🟢 The applicant will likely **Repay** the loan.")
        else:
            st.error("🔴 The applicant will likely **Default** on the loan.")
    except ValueError as e:
        st.error(f"❌ Prediction failed: {e}")
