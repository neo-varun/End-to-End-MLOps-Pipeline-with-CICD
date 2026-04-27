import pandas as pd
import os


def preprocess():
    os.makedirs("data/processed", exist_ok=True)

    df = pd.read_csv("data/raw/demand_data.csv")

    df["Date"] = pd.to_datetime(df["Date"])
    df["Day"] = df["Date"].dt.day
    df["Month"] = df["Date"].dt.month

    df.to_csv("data/processed/data.csv", index=False)

    print("Preprocessing completed")


if __name__ == "__main__":
    preprocess()
