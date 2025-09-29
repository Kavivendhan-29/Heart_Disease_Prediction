import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# ----------------------------
# Load and clean dataset
# ----------------------------
df = pd.read_csv("heart.csv")

# Rename columns to match consistent naming
df = df.rename(columns={
    "trtbps": "trestbps",   # resting blood pressure
    "thalachh": "thalach",  # max heart rate
    "exng": "exang",        # exercise induced angina
    "slp": "slope",         # slope of peak exercise ST
    "caa": "ca",            # number of major vessels
    "thall": "thal"         # thalassemia
})

# ----------------------------
# Features & Target
# ----------------------------
X = df.drop("output", axis=1)
y = df["output"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Accuracy
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

# ----------------------------
# Streamlit UI
# ----------------------------
st.title("❤️ Heart Disease Prediction App")
st.write("This app predicts whether a person has heart disease based on medical data.")

st.sidebar.header("User Input Features")

def user_input():
    age = st.sidebar.slider("Age", 20, 100, 50)
    sex = st.sidebar.selectbox("Sex (1=Male, 0=Female)", [0, 1])
    cp = st.sidebar.slider("Chest Pain Type (0-3)", 0, 3, 1)
    trestbps = st.sidebar.slider("Resting Blood Pressure", 80, 200, 120)
    chol = st.sidebar.slider("Cholesterol", 100, 600, 200)
    fbs = st.sidebar.selectbox("Fasting Blood Sugar > 120 mg/dl (1=True, 0=False)", [0, 1])
    restecg = st.sidebar.slider("Resting ECG (0-2)", 0, 2, 1)
    thalach = st.sidebar.slider("Max Heart Rate", 70, 210, 150)
    exang = st.sidebar.selectbox("Exercise Induced Angina (1=Yes, 0=No)", [0, 1])
    oldpeak = st.sidebar.slider("ST Depression", 0.0, 6.0, 1.0)
    slope = st.sidebar.slider("Slope (0-2)", 0, 2, 1)
    ca = st.sidebar.slider("Number of Major Vessels (0-4)", 0, 4, 0)
    thal = st.sidebar.slider("Thalassemia (1-3)", 1, 3, 2)

    data = {
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal
    }
    features = pd.DataFrame(data, index=[0])
    return features

input_df = user_input()

# ----------------------------
# Prediction
# ----------------------------
st.subheader("User Input Data")
st.write(input_df)

prediction = model.predict(input_df)
prediction_proba = model.predict_proba(input_df)

st.subheader("Prediction Result")
st.write("1 = Heart Disease, 0 = No Heart Disease")
st.write(f"**Prediction:** {int(prediction[0])}")
st.write(f"**Probability:** {prediction_proba}")

st.subheader("Model Accuracy on Test Data")
st.write(f"{acc*100:.2f}%")
