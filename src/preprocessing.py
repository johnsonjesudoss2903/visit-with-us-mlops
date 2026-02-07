import pandas as pd

def preprocess():
    df = pd.read_csv("data/train.csv")
    print("Preprocessing completed. Shape:", df.shape)

if __name__ == "__main__":
    preprocess()
