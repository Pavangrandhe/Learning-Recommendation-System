import pandas as pd

DATA_PATH = "data/interactions.csv"

def recommend(user_id, top_k=10):
    df = pd.read_csv(DATA_PATH)
    items = (
        df["item_id"]
        .value_counts()
        .head(top_k)
        .index
        .tolist()
    )
    return items

def main():
    user = 10
    recs = recommend(user)
    print(f"Recommendations for user {user}:")
    print(recs)

if __name__ == "__main__":
    main()
