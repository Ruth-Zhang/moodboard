"""Step 3: the web app."""
import time

import gradio as gr
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from moodboard import CONTROLS, MoodBoard

model = SentenceTransformer("clip-ViT-B-32")
photos = pd.read_csv("index.csv").fillna("")
board = MoodBoard(np.load("vectors.npy"), model.encode)


def search(image, mood_weight, *sliders):
    if image is None:
        return [], "Add a picture to start your board."
    start = time.perf_counter()
    vector = model.encode(image.convert("RGB"))
    results = []
    for i, why in board.search(vector, sliders, mood_weight):
        p = photos.iloc[i]
        name = f"{p.photographer_first_name} {p.photographer_last_name}".strip()
        results.append((f"images/{p.photo_id}.jpg", f"{why}. Photo: {name}, Unsplash"))
    return results, f"Searched {len(photos)} photos in {time.perf_counter() - start:.2f} s"


with gr.Blocks(title="Moodboard") as demo:
    gr.Markdown("# Moodboard\nAdd one picture, then pull the mood around.")
    with gr.Row():
        with gr.Column(scale=1):
            image = gr.Image(type="pil", label="Your picture")
            sliders = [gr.Slider(-1, 1, value=0, step=0.1, label=n) for n in CONTROLS]
            weight = gr.Slider(0, 1, value=0.6, step=0.1, label="Mood over subject")
            status = gr.Markdown()
        with gr.Column(scale=3):
            gallery = gr.Gallery(columns=4, label="Board")

    inputs = [image, weight, *sliders]
    image.change(search, inputs, [gallery, status])
    for slider in [weight, *sliders]:
        slider.release(search, inputs, [gallery, status])

demo.launch()
