from fastapi import FastAPI, Form 
from schema import Schema
import pandas as pd
import joblib
from typing import Literal
app = FastAPI(
    title = "Churn Prediction Model",
    description = "A churn Prediction Model to predict the customer chances to leave the company."
)

model = joblib.load("Churn_Predictor.pkl")
training_columns = joblib.load("training_columns.pkl")

@app.get("/")
def Home():
    return {"message" : "Happy Prediction"}

@app.post("/predictor")
def Predictor(
    gender: Literal["Male", "Female"] = Form(...),
    SeniorCitizen: int = Form(...),
    Partner: Literal["Yes", "No"] = Form(...),
    Dependents: Literal["Yes", "No"] = Form(...),
    tenure: int = Form(...),
    PhoneService: Literal["Yes", "No"] = Form(...),
    MultipleLines: str = Form(...),
    InternetService: str = Form(...),
    OnlineSecurity: str = Form(...),
    OnlineBackup: str = Form(...),
    DeviceProtection: str = Form(...),
    TechSupport: str = Form(...),
    StreamingTV: str = Form(...),
    StreamingMovies: str = Form(...),
    Contract: str = Form(...),
    PaperlessBilling: Literal["Yes", "No"] = Form(...),
    PaymentMethod: str = Form(...),
    MonthlyCharges: float = Form(...),
    TotalCharges: float = Form(...)
):

    input_data = {
        "SeniorCitizen": SeniorCitizen,
        "gender": gender,
        "Partner": Partner,
        "Dependents": Dependents,
        "tenure": tenure,
        "PhoneService": PhoneService,
        "MultipleLines": MultipleLines,
        "InternetService": InternetService,
        "OnlineSecurity": OnlineSecurity,
        "OnlineBackup": OnlineBackup,
        "DeviceProtection": DeviceProtection,
        "TechSupport": TechSupport,
        "StreamingTV": StreamingTV,
        "StreamingMovies": StreamingMovies,
        "Contract": Contract,
        "PaperlessBilling": PaperlessBilling,
        "PaymentMethod": PaymentMethod,
        "MonthlyCharges": MonthlyCharges,
        "TotalCharges": TotalCharges
    }

    input_df = pd.DataFrame([input_data])

    input_df = pd.get_dummies(input_df)

    for col in training_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    input_df = input_df[training_columns]

    predict = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0][1]

    return {"Prediction" : (
        "Customer will churn"    
        if predict == 1

        else "Customer will stay"

    )}


