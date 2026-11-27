print("Arrowstack Machine Learning Internship")
print("Project 1: Customer Churn Prediction")
print("My first ML project started!")

import pandas as pd
# Load the customer churn dataset
df = pd.read_csv("Project_1_Customer_Churn/data/Telco-Customer-Churn.csv")
# Display first 5 rows
print("\nFirst 5 rows of the dataset:")
print(df.head())
# Display dataset information
print("\nDataset shape:")
print(df.shape)
print("\nColumn names:")
print(df.columns.tolist())
# Check dataset information
print("\nDataset Information:")
print(df.info())
# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())
# Check duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())
# Statistical summary
print("\nStatistical Summary:")
print(df.describe())

# Dataset information
print("\n--- Dataset Information ---")
df.info()
# Check missing values
print("\n--- Missing Values ---")
print(df.isnull().sum())
# Check duplicate records
print("\n--- Duplicate Records ---")
print(df.duplicated().sum())
# Statistical summary
print("\n--- Statistical Summary ---")
print(df.describe())

# Convert TotalCharges into numeric format
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Check missing values again
print("\nMissing values after conversion:")
print(df.isnull().sum())

# Check TotalCharges data type
print("\nTotalCharges data type:")
print(df["TotalCharges"].dtype)

# Step 2: Data Cleaning

# Fill missing TotalCharges values with 0
df["TotalCharges"] = df["TotalCharges"].fillna(0)

# Remove customerID column
df = df.drop("customerID", axis=1)

# Check missing values again
print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# Display cleaned dataset
print("\nCleaned Dataset:")
print(df.head())

print("\nCleaned Dataset Shape:")
print(df.shape)

# STEP 2: DATA CLEANING
# Fill missing values
df["TotalCharges"] = df["TotalCharges"].fillna(0)
# Remove customer ID
# Check missing values
print("\nMissing Values After Cleaning:")
print(df.isnull().sum())
# Display cleaned dataset
print("\nCleaned Dataset:")
print(df.head())
# Display new shape
print("\nCleaned Dataset Shape:")
print(df.shape)
# STEP 3: CATEGORICAL DATA ENCODING

# Convert categorical columns into numerical values
df = pd.get_dummies(df, drop_first=True, dtype=int)

# Display encoded dataset
print("\nEncoded Dataset:")
print(df.head())

# Display new shape
print("\nEncoded Dataset Shape:")
print(df.shape)

# Display column names
print("\nEncoded Column Names:")
print(df.columns.tolist())
# STEP 4: SPLIT DATA INTO FEATURES AND TARGET

from sklearn.model_selection import train_test_split

# Separate input features and target
X = df.drop("Churn_Yes", axis=1)
y = df["Churn_Yes"]

# Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Display dataset sizes
print("\nTraining and Testing Data:")
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)
# STEP 4: TRAIN-TEST SPLIT

from sklearn.model_selection import train_test_split

# Separate input and output
X = df.drop("Churn_Yes", axis=1)
y = df["Churn_Yes"]

# Split data into 80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Print the shapes
print("\nTraining and Testing Data:")
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)
# STEP 5: MODEL TRAINING

from sklearn.linear_model import LogisticRegression

# Create the model
model = LogisticRegression(max_iter=1000)

# Train the model
model.fit(X_train, y_train)

print("\nModel Training Completed Successfully!")

# STEP 6: MODEL EVALUATION

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Predict test data
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Evaluation Results:")
print("Accuracy:", accuracy * 100, "%")

# Classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
# STEP 7: SAVE TRAINED MODEL

import joblib

joblib.dump(model, "models/churn_model.pkl")

print("\nModel Saved Successfully!")
# STEP 8: LOAD AND TEST SAVED MODEL

loaded_model = joblib.load("models/churn_model.pkl")

sample_customer = X_test.iloc[[0]]

prediction = loaded_model.predict(sample_customer)

print("\nCustomer Churn Prediction:")

if prediction[0] == 1:
    print("Customer may leave (Churn: Yes)")
else:
    print("Customer may stay (Churn: No)")
    joblib.dump(model, "models/churn_model.pkl")
    # Save feature column names
joblib.dump(X.columns.tolist(), "models/model_columns.pkl")

print("Model columns saved successfully!")