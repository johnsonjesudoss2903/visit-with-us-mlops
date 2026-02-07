import pandas as pd
import joblib
from sklearn.metrics import accuracy_score

def evaluate():
    test_df = pd.read_csv("data/test.csv")

    X_test = test_df.drop("ProdTaken", axis=1)
    y_test = test_df["ProdTaken"]

    model = joblib.load("models/best_wellness_model.pkl")

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)

    print("Model Accuracy:", acc)

    if acc < 0.70:
        raise Exception("Model accuracy too low!")

if __name__ == "__main__":
    evaluate()
