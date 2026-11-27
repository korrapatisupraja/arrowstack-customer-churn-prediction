# Customer Churn Prediction Using Machine Learning

## 1. Project Overview
Customer Churn Prediction is a Machine Learning project that predicts whether a customer is likely to leave a service or continue using it.

This project uses customer information such as tenure, monthly charges, total charges, and contract type to make predictions.

## 2. Objectives
- Analyze customer data.
- Preprocess and clean the dataset.
- Build a Machine Learning classification model.
- Predict customer churn.
- Provide predictions through a Flask web application.

## 3. Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Flask
- HTML and CSS
- Joblib

## 4. Project Features
- Customer churn prediction.
- Individual customer prediction.
- Bulk CSV prediction.
- Machine Learning model integration.
- Web-based user interface using Flask.

## 5. Project Structure

```text
arrowstack-customer-churn-prediction/
│
├── app.py
├── main.py
├── requirements.md
├── .gitignore
│
├── models/
│   ├── churn_model.pkl
│   └── model_columns.pkl
│
├── templates/
│   └── index.html
│
└── Project_1_Customer_Churn/
    ├── README.md
    ├── requirements.txt
    ├── data/
    ├── models/
    ├── notebooks/
    └── src/
```

## 6. How to Run the Project

### Step 1: Clone the Repository

```bash
git clone https://github.com/korrapatisupraja/arrowstack-customer-churn-prediction.git
```

### Step 2: Open the Project Folder

```bash
cd arrowstack-customer-churn-prediction
```

### Step 3: Install Dependencies

```bash
pip install pandas numpy scikit-learn flask joblib
```

### Step 4: Run the Flask Application

```bash
python app.py
```

### Step 5: Open in Browser

```text
http://127.0.0.1:5000
```

## 7. Machine Learning Model
The project uses a Logistic Regression classification model to predict customer churn.

The trained model and feature columns are saved using Joblib.

## 8. Expected Output
The application provides predictions indicating whether a customer may leave or stay.

## 9. Future Improvements
- Compare multiple Machine Learning algorithms.
- Improve model performance.
- Add detailed model evaluation.
- Perform error analysis.
- Improve the user interface.

## 10. Author
Machine Learning Internship Project – Customer Churn Prediction.