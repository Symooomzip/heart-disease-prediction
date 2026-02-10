import streamlit as st
import pandas as pd
import os
from cleaning import run_cleaning
from eda_analysis import run_eda
from clustering import run_clustering
from predictive_modeling import run_predictive_modeling
from predict_risk import predict_risk

from home import home_page  # Import the home page functionality

# Automatically select heart.csv
file_name = "heart.csv"
file_path = os.path.join(os.getcwd(), file_name)

# Sidebar Navigation
page = st.sidebar.radio("NAVIGATE TO", ["Home", "View Data", "EDA Analysis", "Clustering", "Predictive Modeling", "Predict Heart Disease Risk"])

# Check if the file exists
if not os.path.exists(file_path):
    st.error(f"Error: {file_name} not found in the current directory.")
else:
    # Load the dataset
    df = pd.read_csv(file_path)

    # Home Page
    if page == "Home":
        home_page(df)  # Call home page function with the dataset as argument


    elif page == "View Data":

        st.title("VIEW DATA")

        st.write("### Dataset Overview")

        # Create a tab to toggle between original and cleaned data

        dataset_to_view = st.radio("Choose Dataset to View:", ["Original Data", "Cleaned Data"])

        # Run Data Cleaning (cleaning only done once)

        df_cleaned = run_cleaning(df)

        if dataset_to_view == "Original Data":

            st.write("### Original Dataset")

            st.write(df.head())  # Show the first few rows of the original dataset

        else:

            st.write("### Cleaned Dataset")

            st.write(df_cleaned.head())  # Show the first few rows of the cleaned dataset

        # Add download buttons for both datasets

        st.write("### Download Options")

        col1, col2 = st.columns(2)  # Create two columns for buttons

        with col1:

            st.download_button(

                label="Download Original Dataset",

                data=df.to_csv(index=False).encode('utf-8'),

                file_name='original_heart.csv',

                mime='text/csv'

            )

        with col2:

            st.download_button(

                label="Download Cleaned Dataset",

                data=df_cleaned.to_csv(index=False).encode('utf-8'),

                file_name='cleaned_heart.csv',

                mime='text/csv'

            )


    elif page == "EDA Analysis":
        df_cleaned = run_cleaning(df)  # Automatically run the cleaning function
        run_eda(df_cleaned)  # Automatically run EDA

    elif page == "Clustering":
        df_cleaned = run_cleaning(df)  # Automatically run the cleaning function
        run_clustering(df_cleaned)  # Automatically run clustering

    elif page == "Predictive Modeling":
        df_cleaned = run_cleaning(df)  # Automatically run the cleaning function
        run_predictive_modeling(df_cleaned)  # Automatically run predictive modeling

    elif page == "Predict Heart Disease Risk":
        predict_risk()
