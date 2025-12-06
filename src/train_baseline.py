import pandas as pd

DATA_PATH = "data/interactions.csv"

def most_popular(df, top_k=10):
    pop = (
        df["item_id"]
        .value_counts()
        .head(top_k)
        .index
        .tolist()
    )
    return pop

def main():
    df = pd.read_csv(DATA_PATH)
    top10 = most_popular(df)

    print("Top 10 most popular items:")
    print(top10)

if __name__ == "__main__":
    main()
