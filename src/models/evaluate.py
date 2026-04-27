import pandas as pd
import joblib
import numpy as np
import logging
import os

from sklearn.metrics import mean_absolute_error, mean_squared_error

os.makedirs("logs", exist_ok=True)

logging.basicConfig(
    filename="logs/training.log", level=logging.INFO, format="%(asctime)s - %(message)s"
)


def evaluate():
    df = pd.read_csv("data/processed/data.csv")

    X = df[["Product_ID", "Price", "Promotion", "Day", "Month"]]
    y = df["Sales_Quantity"]

    model = joblib.load("models/model.pkl")

    preds = model.predict(X)

    mae = mean_absolute_error(y, preds)
    rmse = np.sqrt(mean_squared_error(y, preds))

    logging.info(f"Evaluation | MAE: {mae}, RMSE: {rmse}")

    print(f"Evaluation | MAE: {mae:.2f}, RMSE: {rmse:.2f}")


if __name__ == "__main__":
    evaluate()
