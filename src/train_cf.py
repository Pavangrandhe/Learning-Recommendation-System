import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

DATA_PATH = "data/interactions.csv"

def build_item_similarity(df):
    # create user-item matrix (implicit)
    mat = pd.pivot_table(
        df,
        index="user_id",
        columns="item_id",
        aggfunc="size",
        fill_value=0
    )

    # cosine similarity
    sim = cosine_similarity(mat.T)
    sim_df = pd.DataFrame(sim, index=mat.columns, columns=mat.columns)

    return sim_df

def recommend_cf(user_id, top_k=10):
    df = pd.read_csv(DATA_PATH)
    sim_df = build_item_similarity(df)

    # get items user interacted with
    user_items = (
        df[df["user_id"] == user_id]["item_id"]
        .unique()
        .tolist()
    )

    # scores for all items
    scores = {}
    for item in user_items:
        similar = sim_df[item].sort_values(ascending=False).head(top_k)
        for other_item, score in similar.items():
            if other_item not in user_items:
                scores[other_item] = scores.get(other_item, 0) + score

    # top recommendations
    recs = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    recs = [item for item, score in recs][:top_k]

    return recs

def main():
    user = 10
    recs = recommend_cf(user)
    print(f"CF Recommendations for user {user}:")
    print(recs)

if __name__ == "__main__":
    main()
