# Moodboard

Drop in one picture and get back others that share its mood. Sliders make the board warmer, calmer or stranger, and each result says why it was picked.

## Run it
1. Install Python 3.10 or newer.
2. `python -m venv venv`, then `source venv/bin/activate` (Windows: `venv\Scripts\activate`).
3. `pip install -r requirements.txt`
4. Download [Unsplash Lite](https://github.com/unsplash/datasets) and unzip it into `data/`.
5. `python download.py` (add `--count 1000` or more; default 3000)
6. `python index.py`
7. `python app.py`, then open the printed link.

Search logic check: `python test_moodboard.py`

## How it works
- CLIP (`clip-ViT-B-32`) turns each photo into a list of numbers, once, in advance.
- Each photo is also scored against 20 mood words. Results mix mood-score similarity with overall CLIP similarity.
- Sliders nudge the query along a "text direction", such as warm minus cold.
- Results too similar to the upload or to each other are skipped.

## Picture credits
Photos come from the [Unsplash Lite Dataset](https://unsplash.com/data), by the photographers named under each result. The photos are not included in this repository.

## Limitations
The dataset is mostly nature photos. Explanations are estimates from mood words, not real reasoning.

## A match that went wrong
_To be written after testing: the upload, what came back, why, and what changed._

## Next steps
_Ideas: add indoor and clothing photos; tune the duplicate limits; save boards._
