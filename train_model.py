# train_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
import pickle
import os

def train_model():
    # Load the dataset (assuming heart.csv is in the same directory as this script)
    file_name = "heart.csv"
    if not os.path.exists(file_name):
        print(f"Error: {file_name} not found in the current directory.")
        return

    df = pd.read_csv(file_name)

    # Features and target variable
    X = df.drop('target', axis=1)  # All columns except 'target'
    y = df['target']  # Target column

    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Standardize the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train the model (Logistic Regression)
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_scaled, y_train)

    # Evaluate the model
    y_pred = model.predict(X_test_scaled)
    print(classification_report(y_test, y_pred))  # Print classification report

    # Save the model and scaler using pickle
    with open("heart_disease_model.pkl", "wb") as model_file:
        pickle.dump(model, model_file)

    with open("scaler.pkl", "wb") as scaler_file:
        pickle.dump(scaler, scaler_file)

    print("Model and scaler saved!")

# Call the function to train the model when running the script
if __name__ == "__main__":
    train_model()
