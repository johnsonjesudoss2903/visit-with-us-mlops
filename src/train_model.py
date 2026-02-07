import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib

def train():
    df = pd.read_csv("data/train.csv")

    X = df.drop("ProdTaken", axis=1)
    y = df["ProdTaken"]

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)

    joblib.dump(model, "models/best_wellness_model.pkl")
    print("Model trained and saved.")

if __name__ == "__main__":
    train()
