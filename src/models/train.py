import pandas as pd
import mlflow
import mlflow.sklearn
import joblib
import numpy as np
import os
import logging
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    filename="logs/training.log", level=logging.INFO, format="%(asctime)s - %(message)s"
)

mlflow.set_tracking_uri("file:./mlruns")
mlflow.set_experiment("demand_forecasting")


def train():
    df = pd.read_csv("data/processed/data.csv")

    X = df[["Product_ID", "Price", "Promotion", "Day", "Month"]]
    y = df["Sales_Quantity"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    os.makedirs("models", exist_ok=True)

    with mlflow.start_run():
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)

        preds = model.predict(X_test)

        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))

        mlflow.log_param("model", "RandomForest")
        mlflow.log_param("n_estimators", 100)

        mlflow.log_metric("mae", mae)
        mlflow.log_metric("rmse", rmse)

        mlflow.sklearn.log_model(model, "model")

        joblib.dump(model, "models/model.pkl")

        logging.info(f"Model trained | MAE: {mae}, RMSE: {rmse}")

        print(f"Training complete | MAE: {mae:.2f}, RMSE: {rmse:.2f}")


if __name__ == "__main__":
    train()
