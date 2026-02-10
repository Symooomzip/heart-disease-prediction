# predict_risk.py
import streamlit as st
import pandas as pd
import pickle


def predict_risk():
    # Load the trained model and scaler
    with open("heart_disease_model.pkl", "rb") as model_file:
        model = pickle.load(model_file)

    with open("scaler.pkl", "rb") as scaler_file:
        scaler = pickle.load(scaler_file)

    # User input for prediction
    st.title("Predict Heart Disease Risk")

    # Create the form to take input from the user
    with st.form(key='heart_disease_form'):
        age = st.slider("Age", 18, 100, 50)
        sex = st.selectbox("Sex", ["Male", "Female"])
        chest_pain_type = st.selectbox("Chest Pain Type",
                                       ["Typical Angina", "Atypical Angina", "Non-Anginal Pain", "Asymptomatic"])
        resting_blood_pressure = st.number_input("Resting Blood Pressure (mm Hg)", min_value=90, max_value=200,
                                                 value=120)
        cholesterol = st.number_input("Cholesterol (mg/dl)", min_value=100, max_value=400, value=200)
        blood_sugar = st.selectbox("Fasting Blood Sugar > 120 mg/dl", ["Yes", "No"])
        electrocardiographic_results = st.selectbox("Electrocardiographic Results",
                                                    ["Normal", "Having ST-T wave abnormality",
                                                     "Showing probable or definite left ventricular hypertrophy"])
        maximum_heart_rate = st.number_input("Maximum Heart Rate Achieved", min_value=60, max_value=220, value=150)
        exercise_induced_angina = st.selectbox("Exercise Induced Angina", ["Yes", "No"])
        oldpeak = st.number_input("ST Depression Induced by Exercise Relative to Rest", min_value=0.0, max_value=6.0,
                                  value=1.0)
        slope = st.selectbox("Slope of Peak Exercise ST Segment", ["Up", "Flat", "Down"])
        number_of_major_vessels = st.selectbox("Number of Major Vessels Colored by Fluoroscopy", [0, 1, 2, 3])
        thalassemia = st.selectbox("Thalassemia", ["Normal", "Fixed Defect", "Reversible Defect", "Unknown"])

        # Submit button
        submit_button = st.form_submit_button(label="Predict Risk")

    # If the form is submitted
    if submit_button:
        # Map the input data to appropriate numeric values for the model
        sex = 1 if sex == "Male" else 0
        chest_pain_mapping = {"Typical Angina": 0, "Atypical Angina": 1, "Non-Anginal Pain": 2, "Asymptomatic": 3}
        chest_pain_type = chest_pain_mapping[chest_pain_type]
        blood_sugar = 1 if blood_sugar == "Yes" else 0
        electrocardiographic_results_mapping = {"Normal": 0, "Having ST-T wave abnormality": 1,
                                                "Showing probable or definite left ventricular hypertrophy": 2}
        electrocardiographic_results = electrocardiographic_results_mapping[electrocardiographic_results]
        exercise_induced_angina = 1 if exercise_induced_angina == "Yes" else 0
        slope_mapping = {"Up": 1, "Flat": 0, "Down": 2}
        slope = slope_mapping[slope]
        thalassemia_mapping = {"Normal": 2, "Fixed Defect": 1, "Reversible Defect": 3, "Unknown": 0}
        thalassemia = thalassemia_mapping[thalassemia]

        # Create a dataframe with the input values
        input_data = pd.DataFrame({
            'age': [age],
            'sex': [sex],
            'cp': [chest_pain_type],
            'trestbps': [resting_blood_pressure],
            'chol': [cholesterol],
            'fbs': [blood_sugar],
            'restecg': [electrocardiographic_results],
            'thalach': [maximum_heart_rate],
            'exang': [exercise_induced_angina],
            'oldpeak': [oldpeak],
            'slope': [slope],
            'ca': [number_of_major_vessels],
            'thal': [thalassemia]
        })

        # Standardize the input data using the previously saved scaler
        input_scaled = scaler.transform(input_data)

        # Make a prediction using the trained model
        prediction = model.predict(input_scaled)

        # Output the result
        if prediction == 1:
            st.error("The person is at **High Risk** of heart disease.")
        else:
            st.success("The person is at **Low Risk** of heart disease.")
