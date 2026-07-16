import streamlit as st
import pandas as pd
import joblib

# ---------------------------------
# Page Configuration
# ---------------------------------
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)

# ---------------------------------
# Load Model
# ---------------------------------
model = joblib.load("heart_disease_model.pkl")

# ---------------------------------
# Sidebar
# ---------------------------------
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Home",
        "Prediction",
        "Model Performance",
        "About"
    ]
)

# =====================================
# HOME
# =====================================

if page == "Home":

    st.title("❤️ Heart Disease Prediction System")

    st.write("""
This application predicts whether a patient is likely to have heart disease using
a Machine Learning model developed with the UCI Heart Disease Dataset.
""")

    st.subheader("Project Overview")

    st.write("""
The system was developed as part of the Advanced Machine Learning module.

The following models were evaluated:

- Logistic Regression
- Decision Tree
- Random Forest
- Support Vector Machine
- K-Nearest Neighbors

The Random Forest model achieved the best performance.
""")

# =====================================
# PREDICTION
# =====================================

elif page == "Prediction":

    st.title("❤️ Heart Disease Prediction")

    age = st.number_input("Age",20,100,50)
    sex = st.selectbox("Sex",[0,1])
    cp = st.selectbox("Chest Pain Type",[0,1,2,3])
    trestbps = st.number_input("Resting Blood Pressure",80,250,120)
    chol = st.number_input("Cholesterol",100,600,200)
    fbs = st.selectbox("Fasting Blood Sugar >120",[0,1])
    restecg = st.selectbox("Rest ECG",[0,1,2])
    thalach = st.number_input("Maximum Heart Rate",70,220,150)
    exang = st.selectbox("Exercise Induced Angina",[0,1])
    oldpeak = st.number_input("Oldpeak",0.0,10.0,1.0)
    slope = st.selectbox("Slope",[0,1,2])
    ca = st.selectbox("Major Vessels",[0,1,2,3,4])
    thal = st.selectbox("Thal",[0,1,2,3])

    if st.button("Predict"):

        patient = [[
            age,
            sex,
            cp,
            trestbps,
            chol,
            fbs,
            restecg,
            thalach,
            exang,
            oldpeak,
            slope,
            ca,
            thal
        ]]

        prediction = model.predict(patient)
        probability = model.predict_proba(patient)

        confidence = probability.max()*100

        st.subheader("Prediction Result")

        if prediction[0] == 1:
            st.error("⚠️ High Risk of Heart Disease")
        else:
            st.success("✅ Low Risk of Heart Disease")

        st.write(f"Confidence: **{confidence:.2f}%**")

# =====================================
# MODEL PERFORMANCE
# =====================================

elif page == "Model Performance":

    st.title("📊 Model Performance")

    performance = pd.DataFrame({
        "Model":[
            "Random Forest",
            "Support Vector Machine",
            "Logistic Regression",
            "K-Nearest Neighbors",
            "Decision Tree"
        ],
        "Accuracy (%)":[
            83.61,
            81.97,
            80.33,
            80.33,
            70.49
        ]
    })

    st.dataframe(performance)

    st.bar_chart(
        performance.set_index("Model")
    )

# =====================================
# ABOUT
# =====================================

elif page == "About":

    st.title("ℹ️ About")

    st.write("""
### Heart Disease Prediction System

Advanced Machine Learning Project

**Dataset**
- UCI Heart Disease Dataset
- 303 Records
- 13 Features

**Final Model**
- Random Forest

**Accuracy**
- 83.61%

**Developed Using**
- Python
- Streamlit
- Scikit-learn
- Pandas
- Joblib
""")