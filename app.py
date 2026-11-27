
from flask import Flask, render_template, request
import pandas as pd
import joblib
import os

app = Flask(__name__)

# Load trained model and feature columns
model = joblib.load("models/churn_model.pkl")
model_columns = joblib.load("models/model_columns.pkl")


@app.route("/")
def home():
    return render_template("index.html")


# INDIVIDUAL CUSTOMER PREDICTION
@app.route("/predict", methods=["POST"])
def predict():

    input_data = {column: 0 for column in model_columns}

    tenure = float(request.form["tenure"])
    monthly_charges = float(request.form["MonthlyCharges"])
    total_charges = float(request.form["TotalCharges"])

    contract = request.form["Contract"]
    internet = request.form["InternetService"]

    input_data["tenure"] = tenure
    input_data["MonthlyCharges"] = monthly_charges
    input_data["TotalCharges"] = total_charges

    if contract == "One year":
        input_data["Contract_One year"] = 1
    elif contract == "Two year":
        input_data["Contract_Two year"] = 1

    if internet == "Fiber optic":
        input_data["InternetService_Fiber optic"] = 1
    elif internet == "No":
        input_data["InternetService_No"] = 1

    input_df = pd.DataFrame([input_data], columns=model_columns)

    prediction = model.predict(input_df)

    if prediction[0] == 1:
        result = "Customer may leave (Churn: Yes)"
    else:
        result = "Customer may stay (Churn: No)"

    return render_template("index.html", prediction=result)


# CSV BULK PREDICTION
@app.route("/upload", methods=["POST"])
def upload():

    try:
        if "file" not in request.files:
            return render_template(
                "index.html",
                error="Please select a CSV file."
            )

        file = request.files["file"]

        if file.filename == "":
            return render_template(
                "index.html",
                error="No file selected."
            )

        if not file.filename.lower().endswith(".csv"):
            return render_template(
                "index.html",
                error="Please upload a CSV file only."
            )

        # Read uploaded CSV
        df = pd.read_csv(file)

        if df.empty:
            return render_template(
                "index.html",
                error="The uploaded CSV file is empty."
            )

        # Check required columns
        required_columns = [
            "tenure",
            "MonthlyCharges",
            "TotalCharges",
            "Contract",
            "InternetService"
        ]

        missing = [
            col for col in required_columns
            if col not in df.columns
        ]

        if missing:
            return render_template(
                "index.html",
                error="Missing columns: " + ", ".join(missing)
            )

        # Keep customer ID for displaying results
        if "customerID" in df.columns:
            customer_ids = df["customerID"].copy()
        else:
            customer_ids = pd.Series(
                range(1, len(df) + 1),
                name="Customer"
            )

        # Data cleaning
        df["TotalCharges"] = pd.to_numeric(
            df["TotalCharges"], errors="coerce"
        )
        df["TotalCharges"] = df["TotalCharges"].fillna(0)

        # Remove ID and actual target column if present
        df = df.drop(
            columns=["customerID", "Churn"],
            errors="ignore"
        )

        # Categorical encoding
        df = pd.get_dummies(
            df,
            drop_first=True,
            dtype=int
        )

        # Match training model columns
        df = df.reindex(
            columns=model_columns,
            fill_value=0
        )

        # Predict all customers
        predictions = model.predict(df)

        results = pd.DataFrame({
            "Customer ID": customer_ids,
            "Churn Prediction": [
                "Yes" if value == 1 else "No"
                for value in predictions
            ],
            "Result": [
                "Customer may leave"
                if value == 1
                else "Customer may stay"
                for value in predictions
            ]
        })

        # Summary
        total = len(results)
        churn_yes = int((predictions == 1).sum())
        churn_no = int((predictions == 0).sum())

        return render_template(
            "index.html",
            bulk_results=results.to_dict(orient="records"),
            total=total,
            churn_yes=churn_yes,
            churn_no=churn_no
        )

    except Exception as e:
        return render_template(
            "index.html",
            error="Error processing CSV: " + str(e)
        )


if __name__ == "__main__":
    app.run(debug=True)
