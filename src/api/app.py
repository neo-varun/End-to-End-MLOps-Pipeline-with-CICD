from fastapi import FastAPI
import joblib
import pandas as pd
import logging
import os

app = FastAPI()

os.makedirs("logs", exist_ok=True)

logging.basicConfig(
    filename="logs/predictions.log",
    level=logging.INFO,
    format="%(asctime)s - %(message)s",
)

model = joblib.load("models/model.pkl")


@app.get("/")
def home():
    return {"status": "API running"}


@app.post("/predict")
def predict(data: dict):
    df = pd.DataFrame([data])
    prediction = model.predict(df)[0]

    logging.info(f"Input: {data} | Prediction: {prediction}")

    return {"prediction": float(prediction)}
