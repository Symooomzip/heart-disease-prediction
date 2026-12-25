# Heart Disease Prediction App 🫀

A comprehensive Streamlit web application for heart disease prediction and analysis using machine learning.

## 🌟 Features

- **Interactive Home Page** - Q&A interface about heart disease risk factors
- **Data Visualization** - View and download original/cleaned datasets
- **EDA Analysis** - Exploratory data analysis with statistical visualizations
- **Clustering** - K-Means and Hierarchical clustering analysis
- **Predictive Modeling** - Compare ML models (Logistic Regression, Random Forest, XGBoost)
- **Risk Prediction** - Predict individual heart disease risk with pre-trained models

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

1. **Clone the repository**

   ```bash
   git clone https://github.com/Symooomzip/heart-disease-prediction.git
   cd heart-disease-prediction
   ```

2. **Create virtual environment**

   ```bash
   python -m venv .venv
   ```

3. **Activate virtual environment**
   - Windows:
     ```powershell
     .\.venv\Scripts\Activate.ps1
     ```
   - Linux/Mac:
     ```bash
     source .venv/bin/activate
     ```

4. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

5. **Run the application**

   ```bash
   streamlit run app.py
   ```

6. **Access the app**
   - Open your browser at `http://localhost:8501`

## 📁 Project Structure

```
heart-disease-prediction/
├── app.py                      # Main Streamlit application
├── home.py                     # Home page with Q&A
├── cleaning.py                 # Data cleaning functions
├── eda_analysis.py             # Exploratory data analysis
├── clustering.py               # Clustering algorithms
├── predictive_modeling.py      # ML model training
├── predict_risk.py             # Risk prediction interface
├── train_model.py              # Model training script
├── heart.csv                   # Original dataset
├── cleaned_heart.csv           # Preprocessed dataset
├── heart_disease_model.pkl     # Pre-trained model
├── scaler.pkl                  # Pre-trained scaler
└── requirements.txt            # Python dependencies
```

## 📊 Dataset

The application uses a heart disease classification dataset with features including:

- Age, sex, chest pain type
- Blood pressure, cholesterol levels
- Maximum heart rate, exercise-induced angina
- ST depression, slope of peak exercise ST segment
- Number of major vessels, thalassemia type

**Target:** Binary classification (0 = No disease, 1 = Disease)

## 🤖 Machine Learning Models

- **Logistic Regression**
- **Random Forest Classifier**
- **XGBoost Classifier**

Models include SHAP explainability for interpretable predictions.

## 💡 Usage Examples

### Ask Questions on Home Page

- "What age group is most affected by heart disease?"
- "How does cholesterol affect heart disease?"
- "Is there a gender difference in heart disease risk?"

### Predict Individual Risk

Navigate to "Predict Heart Disease Risk" and input patient data to get risk assessment.

## 🛠️ Technologies Used

- **Streamlit** - Web framework
- **Pandas & NumPy** - Data manipulation
- **Scikit-learn** - Machine learning
- **XGBoost** - Gradient boosting
- **SHAP** - Model explainability
- **Matplotlib & Seaborn** - Visualization
- **SciPy** - Scientific computing

## 📝 License

This project is for educational purposes.

## 👤 Author

FAKIR mohammed - S7 Python Project

## 🙏 Acknowledgments

- Heart disease dataset contributors
- Streamlit community
