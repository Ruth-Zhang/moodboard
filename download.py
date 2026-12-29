"""Step 1: download a sample of Unsplash Lite photos. Safe to re-run."""
import argparse
import glob
import os
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests


def fetch(row):
    path = f"images/{row.photo_id}.jpg"
    if os.path.exists(path):
        return
    try:
        r = requests.get(row.photo_image_url + "?w=400", timeout=20)
        r.raise_for_status()
        with open(path, "wb") as f:
            f.write(r.content)
    except requests.RequestException as error:
        print("skipped", row.photo_id, error)


parser = argparse.ArgumentParser()
parser.add_argument("--count", type=int, default=3000)
args = parser.parse_args()

files = glob.glob("data/**/photos.*sv000", recursive=True)
if not files:
    raise SystemExit("Unzip the Unsplash Lite dataset into the data/ folder first.")

photos = pd.read_csv(files[0], sep="\t")
sample = photos.sample(min(args.count, len(photos)), random_state=1)
os.makedirs("images", exist_ok=True)

with ThreadPoolExecutor(max_workers=8) as pool:  # 8 downloads at a time
    list(pool.map(fetch, sample.itertuples()))

sample.to_csv("sample.csv", index=False)
print(len(os.listdir("images")), "photos in images/")
