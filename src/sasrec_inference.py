import torch
import torch.nn as nn
import pandas as pd
import os

SEQ_LEN = 50
EMB_DIM = 64
NUM_HEADS = 2
NUM_BLOCKS = 2
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# 1. Load model
# -----------------------------
MODEL_PATH = "models/sasrec.pth"
DATA_PATH = "data/interactions.csv"

checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)

user2id = checkpoint["user2id"]
item2id = checkpoint["item2id"]
num_items = len(item2id)

class SASRec(nn.Module):
    def __init__(self, num_items, emb_dim=EMB_DIM, num_blocks=NUM_BLOCKS, num_heads=NUM_HEADS):
        super().__init__()
        self.item_emb = nn.Embedding(num_items + 1, emb_dim, padding_idx=0)
        self.pos_emb = nn.Embedding(SEQ_LEN, emb_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=emb_dim, nhead=num_heads, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_blocks)
        self.output = nn.Linear(emb_dim, num_items + 1)

    def forward(self, x):
        positions = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        x = self.item_emb(x) + self.pos_emb(positions)
        x = self.transformer(x)
        logits = self.output(x)
        return logits

model = SASRec(num_items=num_items).to(DEVICE)
model.load_state_dict(checkpoint["model_state"])
model.eval()

# -----------------------------
# 2. Load data
# -----------------------------
df = pd.read_csv(DATA_PATH)

# -----------------------------
# 3. Recommend function
# -----------------------------
def recommend_sasrec(user_id, top_k=10):
    if user_id not in user2id:
        # Cold-start: fallback to popular items
        return df["item_id"].value_counts().head(top_k).index.tolist()

    # get user's sequence
    user_items = df[df["user_id"] == user_id].sort_values("timestamp")["item_id"].tolist()
    item_indices = [item2id[i] for i in user_items[-SEQ_LEN:]]
    if len(item_indices) < SEQ_LEN:
        item_indices = [0]*(SEQ_LEN - len(item_indices)) + item_indices  # pad

    input_seq = torch.LongTensor([item_indices]).to(DEVICE)
    with torch.no_grad():
        logits = model(input_seq)[0]  # (seq_len, num_items+1)
        scores = logits[-1]  # take last position

    top_indices = torch.topk(scores, top_k).indices.cpu().numpy()
    # convert back to original item IDs
    inv_item2id = {v:k for k,v in item2id.items()}
    top_items = [inv_item2id[i] for i in top_indices if i in inv_item2id]
    return top_items[:top_k]

# -----------------------------
# 4. Test
# -----------------------------
if __name__ == "__main__":
    user = 50
    recs = recommend_sasrec(user)
    print(f"SASRec Recommendations for user {user}:")
    print(recs)
