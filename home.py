import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from cleaning import run_cleaning

def home_page(df_original):
    st.title("Welcome to the Heart Disease Prediction App")
    
    # Clean the dataset before providing insights
    df_cleaned = run_cleaning(df_original)  # Automatically run the cleaning function

    thal_mapping = {
        0.0: "Unknown",
        1.0: "Fixed Defect",
        2.0: "Normal",
        3.0: "Reversible Defect"
    }

    sex_mapping = {1: "Male", 0: "Female"}
    df_cleaned['sex'] = df_cleaned['sex'].map(sex_mapping)

    # Map the values in the thal column
    df_cleaned['thal'] = df_cleaned['thal'].map(thal_mapping)

    cp_mapping = {
        0: "Typical Angina",
        1: "Atypical Angina",
        2: "Non-Anginal Pain",
        3: "Asymptomatic"
    }
    df_cleaned['cp'] = df_cleaned['cp'].map(cp_mapping)

    # Search bar for the user to enter a question
    query = st.text_input("Ask a Question", "e.g., What age group is most affected by heart disease?")

    if query:
        query = query.lower()  # Convert the query to lowercase to make it case insensitive

        # Age-related queries
        if "age group" in query or "age" in query:
            st.write("### Age and Heart Disease Risk")
            st.write(
                "People between the ages of 50-60 tend to be more at risk for heart disease. The risk increases with age.")
            st.write("Based on the data, the highest number of heart disease cases occur in people over 50 years old.")

            # Use the original age values for analysis
            plt.figure(figsize=(10, 6))
            sns.histplot(df_cleaned, x="age_original", hue="target", kde=True, bins=20, palette="coolwarm")
            plt.title("Age Distribution by Heart Disease (Target 0 = No, 1 = Yes)")
            plt.xlabel("Age (Original Values)")
            plt.ylabel("Count")
            st.pyplot(plt)

        # Gender-related queries
        elif "sex" in query or "gender" in query:
            st.write("### Gender and Heart Disease Risk")
            st.write(
                "Men are generally more likely to be affected by heart disease. However, the risk for women increases after menopause.")

            # Count the occurrences of "Male" and "Female" in the cleaned data
            gender_counts = df_cleaned['sex'].value_counts()
            st.write(f"Male: {gender_counts.get('Male', 0)}, Female: {gender_counts.get('Female', 0)}")

            # Gender Distribution by Heart Disease
            plt.figure(figsize=(8, 6))
            sns.countplot(x="sex", hue="target", data=df_cleaned, palette="Set1")
            plt.title("Gender Distribution by Heart Disease")
            plt.xlabel("Gender")
            plt.ylabel("Count")
            st.pyplot(plt)

        # Cholesterol-related queries
        elif "cholesterol" in query or "serum cholesterol" in query:
            st.write("### Cholesterol and Heart Disease Risk")
            st.write("Higher cholesterol levels (>240 mg/dl) are a strong indicator of heart disease risk.")
            st.write(
                "Based on the data, individuals with cholesterol above 240 mg/dl have a significantly higher risk of heart disease.")

            # Use the original cholesterol values for analysis
            plt.figure(figsize=(10, 6))
            sns.histplot(df_cleaned['chol_original'], kde=True, color="green", bins=20)
            plt.title("Cholesterol Distribution (Original Values)")
            plt.xlabel("Cholesterol (mg/dl)")
            plt.ylabel("Count")
            st.pyplot(plt)

        # Chest pain-related queries
        elif "chest pain" in query or "cp" in query:
            st.write("### Chest Pain and Heart Disease Risk")
            st.write("Chest pain types like 'Typical Angina' are strongly linked to heart disease.")
            st.write("Typical Angina is the most common chest pain type seen in people with heart disease.")

            # Chest Pain Distribution
            plt.figure(figsize=(8, 6))
            sns.countplot(x="cp", hue="target", data=df_cleaned, palette="Set2")
            plt.title("Chest Pain Types Distribution by Heart Disease")
            plt.xlabel("Chest Pain Type")
            plt.ylabel("Count")
            st.pyplot(plt)

        # Thalassemia-related queries
        elif "thalassemia" in query or "thal" in query:
            st.write("### Thalassemia Types and Heart Disease Risk")
            st.write(f"Thalassemia Types Distribution: {df_cleaned['thal'].value_counts().to_dict()}")

            plt.figure(figsize=(10, 6))
            sns.histplot(data=df_cleaned, x="thal", hue="target", multiple="dodge", shrink=0.8, palette="coolwarm")
            plt.title("Thalassemia Types Distribution by Heart Disease")
            plt.xlabel("Thalassemia Types")
            plt.ylabel("Count")
            st.pyplot(plt)

        # Exercise-induced angina-related queries
        elif "exercise" in query or "angina" in query or "exang" in query:
            st.write("### Exercise-Induced Angina and Heart Disease Risk")
            st.write(
                "Exercise-induced angina (Exang) is a condition where chest pain is triggered by physical exertion. It is a strong indicator of heart disease.")
            exang_counts = df_cleaned['exang'].value_counts()
            st.write(f"Number of cases with exercise-induced angina: {exang_counts[1]}, without: {exang_counts[0]}")

            # Exercise Induced Angina Distribution
            plt.figure(figsize=(8, 6))
            sns.countplot(x="exang", hue="target", data=df_cleaned, palette="Set1")
            plt.title("Exercise-Induced Angina Distribution by Heart Disease")
            st.pyplot(plt)

        # ST depression (oldpeak)-related queries
        elif "st depression" in query or "depression" in query or "oldpeak" in query:
            st.write("### ST Depression and Heart Disease Risk")
            st.write(
                "ST depression occurs when the heart's electrical activity is altered during exercise. It is a significant indicator of heart disease.")
            st.write(
                "Higher values of ST depression (oldpeak) are associated with a higher likelihood of heart disease.")

            # Visualizing ST Depression (Oldpeak) vs Heart Disease
            plt.figure(figsize=(10, 6))
            sns.boxplot(x="target", y="oldpeak", data=df_cleaned, palette="coolwarm")
            plt.title("ST Depression (Oldpeak) vs Heart Disease")
            st.pyplot(plt)

        # Slope of the peak exercise ST segment-related queries
        elif "slope" in query or "peak exercise st segment" in query:
            st.write("### Slope of the Peak Exercise ST Segment and Heart Disease Risk")
            st.write(
                "The slope of the peak exercise ST segment indicates the heart's electrical response to exercise. The types are: ")
            st.write("1. Downsloping")
            st.write("2. Flat")
            st.write("3. Upsloping")
            st.write("A downsloping slope is often associated with a higher risk of heart disease.")
            slope_counts = df_cleaned['slope'].value_counts()
            st.write(f"Slope types distribution: {slope_counts}")

            # Slope Distribution by Heart Disease
            plt.figure(figsize=(8, 6))
            sns.countplot(x="slope", hue="target", data=df_cleaned, palette="Set2")
            plt.title("Slope Types Distribution by Heart Disease")
            st.pyplot(plt)

        # Resting Blood Pressure-related queries
        elif "resting blood pressure"in query or "blood pressure" in query or "trestbps" in query:
            st.write("### Resting Blood Pressure and Heart Disease Risk")
            st.write("Higher resting blood pressure (above 140 mmHg) is a strong risk factor for heart disease.")
            st.write("Based on the data, high resting blood pressure increases the likelihood of heart disease.")

            # Visualizing Resting Blood Pressure Distribution
            plt.figure(figsize=(10, 6))
            sns.histplot(df_cleaned['trestbps'], kde=True, color="purple", bins=20)
            plt.title("Resting Blood Pressure Distribution")
            st.pyplot(plt)

        # Maximum heart rate-related queries
        elif "maximum heart rate" in query or "thalach" in query:
            st.write("### Maximum Heart Rate and Heart Disease Risk")
            st.write(
                "A higher maximum heart rate (above 170 bpm) typically shows better cardiovascular health. Lower heart rates during exertion can indicate heart disease.")
            thalach_avg = df_cleaned['thalach'].mean()
            st.write(f"The average maximum heart rate in the dataset is {thalach_avg:.2f} bpm.")

            # Maximum Heart Rate Distribution by Heart Disease
            plt.figure(figsize=(10, 6))
            sns.histplot(df_cleaned['thalach'], kde=True, color="orange", bins=20)
            plt.title("Maximum Heart Rate Distribution")
            st.pyplot(plt)

        # Number of major vessels related queries
        elif "major vessels" in query or "ca" in query:
            st.write("### Number of Major Vessels Colored by Fluoroscopy and Heart Disease Risk")
            st.write(
                "The number of major vessels colored by fluoroscopy is a key diagnostic indicator for heart disease.")
            ca_counts = df_cleaned['ca'].value_counts()
            st.write(f"Number of vessels colored: {ca_counts}")

            # Distribution of Major Vessels by Heart Disease
            plt.figure(figsize=(8, 6))
            sns.countplot(x="ca", hue="target", data=df_cleaned, palette="Set3")
            plt.title("Number of Major Vessels Colored by Fluoroscopy")
            st.pyplot(plt)

        # General queries or unrecognized queries
        else:
            st.write("### We couldn't find a direct match for your query.")
            st.write("However, you can ask questions like:")
            st.write("1. What age group is most affected by heart disease?")
            st.write("2. Is there a gender difference in heart disease risk?")
            st.write("3. How does cholesterol affect heart disease?")
            st.write("4. What is the impact of chest pain types on heart disease?")
            st.write("5. What does thalassemia mean for heart disease risk?")
            st.write("6. How does exercise-induced angina affect heart disease?")
            st.write("7. What is the significance of ST depression and slope in heart disease?")
