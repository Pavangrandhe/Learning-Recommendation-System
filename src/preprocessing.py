import pandas as pd
import os

RAW_DATA_PATH = "data/raw/u.data"
RAW_ITEM_PATH = "data/raw/u.item"
OUT_PATH = "data/interactions.csv"

def load_raw():
    # u.data format: user_id, item_id, rating, timestamp (tab separated)
    df = pd.read_csv(
        RAW_DATA_PATH,
        sep="\t",
        names=["user_id", "item_id", "rating", "timestamp"]
    )
    return df

def save_interactions(df):
    os.makedirs("data", exist_ok=True)
    df[["user_id", "item_id", "timestamp"]].to_csv(
        OUT_PATH, index=False
    )
    print(f"Saved interactions to {OUT_PATH}")

def main():
    df = load_raw()
    print("Raw shape:", df.shape)
    print(df.head())

    # remove duplicates & sort
    df = df.sort_values(by=["user_id","timestamp"])

    save_interactions(df)

if __name__ == "__main__":
    main()
