# main.py

import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Step 1: Load the dataset
data = pd.read_csv("train.csv")  # Make sure train.csv is in the same folder
print("✅ CSV loaded successfully")

# Step 2: Preview the dataset
print("\n🔍 First 5 rows:")
print(data.head())

# Step 3: Print column names
print("\n🧾 Columns in dataset:", data.columns.tolist())

# Step 4.1: Drop 'Loan_ID' (not useful for prediction)
data.drop('Loan_ID', axis=1, inplace=True)

# Step 4.2: Handle missing values (forward fill)
data.ffill(inplace=True)

# Step 4.3: Encode categorical columns
le = LabelEncoder()
for col in data.select_dtypes(include='object').columns:
    data[col] = le.fit_transform(data[col])

# Step 4.4: Split into features (X) and label (y)
X = data.drop('Loan_Status', axis=1)
y = data['Loan_Status']
y = le.fit_transform(y)  # Encode target: Y → 1, N → 0

# Step 4.5: Display data shapes
print("\n✅ Step 4: Data is clean and ready for modeling")
print("🔸 X shape:", X.shape)
print("🔸 y shape:", y.shape)

# Step 5.1: Split dataset for training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# Step 5.2: Train the Random Forest model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Step 5.3: Predict on test data
y_pred = model.predict(X_test)

# Step 5.4: Evaluate performance
print("\n🎯 Model Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
print("\n📊 Classification Report:\n", classification_report(y_test, y_pred))
print("\n🔍 Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Step 6: Predict for a new applicant
new_applicant = pd.DataFrame([{
    'Gender': 1,
    'Married': 1,
    'Dependents': 0,
    'Education': 0,
    'Self_Employed': 0,
    'ApplicantIncome': 5000,
    'CoapplicantIncome': 2000,
    'LoanAmount': 150,
    'Loan_Amount_Term': 360,
    'Credit_History': 1,
    'Property_Area': 2
}])

prediction = model.predict(new_applicant)[0]

# Display result
print("\n🔮 Prediction for new applicant:")
print("🟢 Will Repay" if prediction == 1 else "🔴 Will Default")
