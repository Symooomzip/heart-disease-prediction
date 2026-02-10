import streamlit as st
import seaborn as sns
import matplotlib.pyplot as plt

def run_eda(df_cleaned):
    st.title("Exploratory Data Analysis (EDA)")

    # I. Descriptive Statistics
    st.header("I. Descriptive Statistics")
    st.write("Summary statistics for numerical variables like age, cholesterol, and blood pressure:")
    st.write(df_cleaned.describe())  # Displaying original data summary statistics

    # Mode for numerical columns
    st.write("Mode for numerical columns:")
    st.write(df_cleaned.mode().iloc[0])

    # II. Correlation Matrix
    st.header("II. Correlation Matrix")
    st.write("The correlation matrix shows relationships between numerical features like cholesterol, blood pressure, and age:")
    numerical_df = df_cleaned.select_dtypes(include=['float64', 'int64'])
    correlation_matrix = numerical_df.corr()

    # Display correlation matrix
    st.write(correlation_matrix)

    # Heatmap
    st.write("### Correlation Heatmap")
    plt.figure(figsize=(10, 8))
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt='.2f')
    st.pyplot(plt)

    # III. Visualizations
    st.header("III. Visualizations")

    # 1. Histogram and Box Plot: Age
    if 'age' in df_cleaned.columns:
        st.subheader("Age Distribution")
        st.write("Histogram and box plot for **Age**.")
        # Histogram
        plt.figure(figsize=(10, 6))
        sns.histplot(df_cleaned['age'], kde=True, bins=20)
        st.pyplot(plt)

        # Box Plot
        plt.figure(figsize=(10, 6))
        sns.boxplot(x=df_cleaned['age'])
        st.pyplot(plt)

    # 2. Histogram and Box Plot: Cholesterol
    if 'chol' in df_cleaned.columns:
        st.subheader("Cholesterol Distribution")
        st.write("Histogram and box plot for **Cholesterol (chol)** levels.")
        # Histogram
        plt.figure(figsize=(10, 6))
        sns.histplot(df_cleaned['chol'], kde=True, bins=20)
        st.pyplot(plt)

        # Box Plot
        plt.figure(figsize=(10, 6))
        sns.boxplot(x=df_cleaned['chol'])
        st.pyplot(plt)

    # 3. Histogram and Box Plot: Resting Blood Pressure
    if 'trestbps' in df_cleaned.columns:
        st.subheader("Resting Blood Pressure Distribution")
        st.write("Histogram and box plot for **Resting Blood Pressure (trestbps)**.")
        # Histogram
        plt.figure(figsize=(10, 6))
        sns.histplot(df_cleaned['trestbps'], kde=True, bins=20)
        st.pyplot(plt)

        # Box Plot
        plt.figure(figsize=(10, 6))
        sns.boxplot(x=df_cleaned['trestbps'])
        st.pyplot(plt)

    # 4. Histogram and Box Plot: Maximum Heart Rate Achieved
    if 'thalach' in df_cleaned.columns:
        st.subheader("Maximum Heart Rate Achieved Distribution")
        st.write("Histogram and box plot for **Maximum Heart Rate Achieved (thalach)**.")
        # Histogram
        plt.figure(figsize=(10, 6))
        sns.histplot(df_cleaned['thalach'], kde=True, bins=20)
        st.pyplot(plt)

        # Box Plot
        plt.figure(figsize=(10, 6))
        sns.boxplot(x=df_cleaned['thalach'])
        st.pyplot(plt)

    # IV. Pair Plots
    st.header("IV. Pair Plots")
    st.write("Pair plots for numerical variables like age, cholesterol, blood pressure, and maximum heart rate to identify relationships.")
    selected_columns = ['age', 'chol', 'trestbps', 'thalach']
    selected_df = df_cleaned[selected_columns]
    sns.pairplot(selected_df)
    st.pyplot(plt)

    # V. Target Distribution
    st.header("V. Target Distribution")
    if 'target' in df_cleaned.columns:
        st.write("Distribution of the target variable (**Heart Disease**):")
        sns.countplot(x=df_cleaned['target'])
        plt.xlabel("Heart Disease (0 = No, 1 = Yes)")
        st.pyplot(plt)
    else:
        st.write("No 'target' column found for distribution analysis.")

    # VI. Age Group Distribution (Young, Middle-aged, Elderly)
    st.header("VI. Age Group Distribution")
    if 'age_group' in df_cleaned.columns:
        st.write("Distribution of **Age Groups** (Young, Middle-aged, Elderly):")
        # Bar plot for Age Groups
        plt.figure(figsize=(8, 6))
        sns.countplot(x=df_cleaned['age_group'], palette='Set2')
        plt.xlabel("Age Group")
        plt.ylabel("Count")
        st.pyplot(plt)
    else:
        st.write("No 'age_group' column found for distribution analysis.")

    # VII. Risk Level Distribution (High Risk vs Low Risk)
    st.header("VII. Risk Level Distribution")
    if 'risk_level' in df_cleaned.columns:
        st.write("Distribution of **Risk Levels** (High Risk vs Low Risk):")
        # Bar plot for Risk Level
        plt.figure(figsize=(8, 6))
        sns.countplot(x=df_cleaned['risk_level'], palette='Set1')
        plt.xlabel("Risk Level")
        plt.ylabel("Count")
        st.pyplot(plt)
    else:
        st.write("No 'risk_level' column found for distribution analysis.")
