import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
import shap
import matplotlib.pyplot as plt
import seaborn as sns


def run_predictive_modeling(df_cleaned):
    st.title("Predictive Modeling: Heart Disease Risk")

    # 1. Data Preprocessing
    target = 'target'  # Assuming 'target' is the column indicating heart disease presence (1 = Yes, 0 = No)

    if target not in df_cleaned.columns:
        st.error(f"Error: '{target}' column not found.")
        return

    # Separate the features (X) and target (y)
    X = df_cleaned.drop(columns=[target])
    y = df_cleaned[target]

    # Encode categorical columns
    # Handling age_group using LabelEncoder (since it's ordinal)
    if 'age_group' in X.columns:
        label_encoder = LabelEncoder()
        X['age_group'] = label_encoder.fit_transform(X['age_group'])

    # One-hot encoding for other categorical variables (if any)
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()

    if categorical_cols:
        X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)  # One-hot encoding

    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 2. Logistic Regression (Binary Classification)
    st.write("### 1. Logistic Regression (Heart Disease Classification)")

    # Logistic Regression Model
    logistic_regressor = LogisticRegression(max_iter=1000)
    logistic_regressor.fit(X_train, y_train)

    # Predicting on the test set
    y_pred_logistic = logistic_regressor.predict(X_test)

    # Model Evaluation: Accuracy, Precision, Recall, F1 Score
    accuracy = accuracy_score(y_test, y_pred_logistic)
    precision = precision_score(y_test, y_pred_logistic)
    recall = recall_score(y_test, y_pred_logistic)
    f1 = f1_score(y_test, y_pred_logistic)
    auc_roc = roc_auc_score(y_test, y_pred_logistic)

    st.write(f"Accuracy: {accuracy:.2f}")
    st.write(f"Precision: {precision:.2f}")
    st.write(f"Recall: {recall:.2f}")
    st.write(f"F1 Score: {f1:.2f}")
    st.write(f"AUC-ROC: {auc_roc:.2f}")

    # Confusion Matrix
    # Confusion Matrix
    st.write("Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred_logistic)
    fig, ax = plt.subplots(figsize=(6, 6))  # Create the figure and axis
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, xticklabels=['No', 'Yes'], yticklabels=['No', 'Yes'], ax=ax)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    st.pyplot(fig)  # Pass the figure explicitly to st.pyplot

    # 3. Random Forest Classifier (Ensemble Method)
    st.write("### 2. Random Forest Classifier")

    rf_classifier = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_classifier.fit(X_train, y_train)

    y_pred_rf = rf_classifier.predict(X_test)

    accuracy_rf = accuracy_score(y_test, y_pred_rf)
    precision_rf = precision_score(y_test, y_pred_rf)
    recall_rf = recall_score(y_test, y_pred_rf)
    f1_rf = f1_score(y_test, y_pred_rf)
    auc_roc_rf = roc_auc_score(y_test, y_pred_rf)

    st.write(f"Accuracy: {accuracy_rf:.2f}")
    st.write(f"Precision: {precision_rf:.2f}")
    st.write(f"Recall: {recall_rf:.2f}")
    st.write(f"F1 Score: {f1_rf:.2f}")
    st.write(f"AUC-ROC: {auc_roc_rf:.2f}")

    # Feature Importance
    feature_importances = rf_classifier.feature_importances_
    feature_importance_df = pd.DataFrame({
        'Feature': X.columns,
        'Importance': feature_importances
    })
    feature_importance_df = feature_importance_df.sort_values(by='Importance', ascending=False)

    st.write("Feature Importance (Random Forest):")
    st.write(feature_importance_df)

    # Plot Feature Importance
    st.write("Feature Importance Plot:")
    fig, ax = plt.subplots(figsize=(10, 6))  # Create the figure and axis
    sns.barplot(x='Importance', y='Feature', data=feature_importance_df, ax=ax)
    st.pyplot(fig)  # Pass the figure explicitly to st.pyplot

    # 4. XGBoost Classifier
    st.write("### 3. XGBoost Classifier")

    xgb_classifier = XGBClassifier(n_estimators=100, random_state=42)
    xgb_classifier.fit(X_train, y_train)

    y_pred_xgb = xgb_classifier.predict(X_test)

    accuracy_xgb = accuracy_score(y_test, y_pred_xgb)
    precision_xgb = precision_score(y_test, y_pred_xgb)
    recall_xgb = recall_score(y_test, y_pred_xgb)
    f1_xgb = f1_score(y_test, y_pred_xgb)
    auc_roc_xgb = roc_auc_score(y_test, y_pred_xgb)

    st.write(f"Accuracy: {accuracy_xgb:.2f}")
    st.write(f"Precision: {precision_xgb:.2f}")
    st.write(f"Recall: {recall_xgb:.2f}")
    st.write(f"F1 Score: {f1_xgb:.2f}")
    st.write(f"AUC-ROC: {auc_roc_xgb:.2f}")

    # Feature Importance for XGBoost
    feature_importances_xgb = xgb_classifier.feature_importances_
    feature_importance_df_xgb = pd.DataFrame({
        'Feature': X.columns,
        'Importance': feature_importances_xgb
    })
    feature_importance_df_xgb = feature_importance_df_xgb.sort_values(by='Importance', ascending=False)

    st.write("Feature Importance (XGBoost):")
    st.write(feature_importance_df_xgb)

    # Plot Feature Importance
    st.write("Feature Importance Plot (XGBoost):")
    fig, ax = plt.subplots(figsize=(10, 6))  # Create the figure and axis
    sns.barplot(x='Importance', y='Feature', data=feature_importance_df_xgb, ax=ax)
    st.pyplot(fig)  # Pass the figure explicitly to st.pyplot

