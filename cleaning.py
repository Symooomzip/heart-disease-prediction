# cleaning.py
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler


def run_cleaning(df):
    # Step 2: Check for missing values
    print("Missing values before imputation:")
    print(df.isnull().sum())

    # Step 3: Handle missing data
    # a. Identify numerical and categorical columns
    numerical_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

    # b. Impute missing values
    if len(numerical_cols) > 0:
        num_imputer = SimpleImputer(strategy='mean')  # Replace missing numerical values with the mean
        df[numerical_cols] = num_imputer.fit_transform(df[numerical_cols])

    if len(categorical_cols) > 0:
        cat_imputer = SimpleImputer(strategy='most_frequent')  # Replace missing categorical values with the mode
        df[categorical_cols] = cat_imputer.fit_transform(df[categorical_cols])

    # Step 4: Drop columns or rows with too many missing values
    threshold = 0.4  # 40% threshold
    missing_percent = df.isnull().mean()
    columns_to_drop = missing_percent[missing_percent > threshold].index
    df.drop(columns_to_drop, axis=1, inplace=True)

    # Step 5: Remove duplicate rows
    df = df.drop_duplicates()

    # Step 6: Standardize column names
    df.columns = [col.strip().lower().replace(" ", "_") for col in df.columns]

    # Step 7: Create new features
    # a. Age Groups: Categorize age into bins
    bins = [0, 35, 55, np.inf]
    labels = ['Young', 'Middle-aged', 'Elderly']
    if 'age' in df.columns:
        df['age_group'] = pd.cut(df['age'], bins=bins, labels=labels)

    # b. Risk Level: Categorize based on cholesterol and age
    if 'chol' in df.columns and 'age' in df.columns:
        df['risk_level'] = np.where((df['chol'] > 240) | (df['age'] > 55), 'High Risk', 'Low Risk')

    # Step 8: Rescale/Normalize Numerical Data
    # Save original values for 'age' and 'chol'
    if 'age' in df.columns:
        df['age_original'] = df['age']  # Save original 'age' values

    if 'chol' in df.columns:
        df['chol_original'] = df['chol']  # Save original 'chol' values

    # Use Min-Max Scaling for numerical features
    numerical_cols_to_scale = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']  # Example columns
    numerical_cols_to_scale = [col for col in numerical_cols_to_scale if col in df.columns]

    if numerical_cols_to_scale:
        scaler = MinMaxScaler()  # Min-Max scaling (0 to 1)
        df[numerical_cols_to_scale] = scaler.fit_transform(df[numerical_cols_to_scale])

    return df  # Return the cleaned dataset
