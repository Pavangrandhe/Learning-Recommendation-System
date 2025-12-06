import streamlit as st
import pandas as pd
import sys
import os

# Add parent folder to path so src/ is importable
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.train_cf import recommend_cf
from src.sasrec_inference import recommend_sasrec

# -----------------------------
# Constants
# -----------------------------
DATA_PATH = "data/interactions.csv"
TOP_K = 10  # Number of recommendations

# -----------------------------
# Load Data
# -----------------------------
@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

df = load_data()

# -----------------------------
# Metrics
# -----------------------------
def precision_recall_at_k(user_id, recs, k=TOP_K):
    user_items = df[df["user_id"] == user_id]["item_id"].unique()
    if len(user_items) == 0:
        return 0.0, 0.0  # Cold-start user
    recs_at_k = recs[:k]
    hits = len(set(recs_at_k) & set(user_items))
    precision = hits / k
    recall = hits / len(user_items)
    return precision, recall

# -----------------------------
# Streamlit UI
# -----------------------------
st.title("📚 Learning Recommendation System with Metrics")

user_id = st.number_input("Enter user ID", min_value=1, max_value=1000, step=1)

model_type = st.selectbox("Select model", ["Popular", "Collaborative Filtering", "SASRec"])

if st.button("Recommend"):
    # Generate recommendations
    if model_type == "Popular":
        recs = df["item_id"].value_counts().head(TOP_K).index.tolist()
    elif model_type == "Collaborative Filtering":
        recs = recommend_cf(user_id)
        recs = [int(i) for i in recs]
    else:
        recs = recommend_sasrec(user_id)
        recs = [int(i) for i in recs]

    st.subheader("Recommended items:")
    st.write(recs)

    # Compute Precision@K and Recall@K
    precision, recall = precision_recall_at_k(user_id, recs, k=TOP_K)
    st.subheader(f"Evaluation metrics for user {user_id}:")
    st.write(f"Precision@{TOP_K}: {precision:.3f}")
    st.write(f"Recall@{TOP_K}: {recall:.3f}")
