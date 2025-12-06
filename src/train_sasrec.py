import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import os

# -----------------------------
# 1. Hyperparameters
# -----------------------------
SEQ_LEN = 50
EMB_DIM = 64
NUM_HEADS = 2
NUM_BLOCKS = 2
BATCH_SIZE = 128
EPOCHS = 3
LR = 0.001

DATA_PATH = "data/interactions.csv"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# 2. Dataset
# -----------------------------
class SASRecDataset(Dataset):
    def __init__(self, df, user2id, item2id, seq_len=SEQ_LEN):
        self.seq_len = seq_len
        self.user2id = user2id
        self.item2id = item2id
        self.user_seqs = []

        # Build user sequences
        for user, group in df.groupby("user_id"):
            items = [item2id[i] for i in group.sort_values("timestamp")["item_id"].tolist()]
            if len(items) < 2:
                continue
            self.user_seqs.append(items)

    def __len__(self):
        return len(self.user_seqs)

    def __getitem__(self, idx):
        seq = self.user_seqs[idx]
        if len(seq) > self.seq_len:
            seq = seq[-self.seq_len:]
        input_seq = seq[:-1]
        target = seq[1:]
        input_seq = [0]*(self.seq_len - len(input_seq)) + input_seq  # pad
        target = [0]*(self.seq_len - len(target)) + target
        return torch.LongTensor(input_seq), torch.LongTensor(target)

# -----------------------------
# 3. Model
# -----------------------------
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

# -----------------------------
# 4. Prepare Data
# -----------------------------
df = pd.read_csv(DATA_PATH)

# Encode user/item ids
user2id = {u: idx for idx, u in enumerate(df["user_id"].unique(), start=1)}
item2id = {i: idx for idx, i in enumerate(df["item_id"].unique(), start=1)}


dataset = SASRecDataset(df, user2id, item2id)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

model = SASRec(num_items=len(item2id)).to(DEVICE)
criterion = nn.CrossEntropyLoss(ignore_index=0)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# -----------------------------
# 5. Training Loop
# -----------------------------
for epoch in range(EPOCHS):
    total_loss = 0
    for batch_x, batch_y in loader:
        batch_x = batch_x.to(DEVICE)
        batch_y = batch_y.to(DEVICE)
        optimizer.zero_grad()
        logits = model(batch_x)
        loss = criterion(logits.view(-1, logits.size(-1)), batch_y.view(-1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {total_loss/len(loader):.4f}")

# -----------------------------
# 6. Save Model
# -----------------------------
os.makedirs("models", exist_ok=True)
torch.save({
    "model_state": model.state_dict(),
    "user2id": user2id,
    "item2id": item2id
}, "models/sasrec.pth")

print("Model saved to models/sasrec.pth")
