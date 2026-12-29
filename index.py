"""Step 2: turn every photo into an embedding. Run once after downloading."""
import os

import numpy as np
import pandas as pd
from PIL import Image
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("clip-ViT-B-32")
rows, chunks, pictures = [], [], []


def encode_batch():
    if pictures:
        chunks.append(model.encode(pictures, normalize_embeddings=True))
        pictures.clear()
        print(len(rows), "photos done")


for _, row in pd.read_csv("sample.csv").iterrows():
    path = f"images/{row.photo_id}.jpg"
    if not os.path.exists(path):
        continue
    try:
        pictures.append(Image.open(path).convert("RGB"))
    except OSError:
        print("unreadable, skipped:", path)
        continue
    rows.append(row)
    if len(pictures) == 100:
        encode_batch()
encode_batch()

np.save("vectors.npy", np.vstack(chunks))
pd.DataFrame(rows).to_csv("index.csv", index=False)
print("Index saved.")
