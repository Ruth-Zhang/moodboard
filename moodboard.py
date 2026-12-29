"""The search logic. No web code here, so it is easy to read and test."""
import numpy as np

MOODS = ["lonely", "cozy", "serene", "gloomy", "playful", "mysterious",
         "nostalgic", "energetic", "dreamy", "tense", "joyful", "melancholy",
         "quiet", "dramatic", "fresh", "warm", "cold", "romantic", "harsh", "soft"]

# Each slider moves the search from the second description toward the first.
CONTROLS = {
    "Warmer": ("a warm cozy photo", "a cold chilly photo"),
    "Calmer": ("a calm quiet photo", "a busy energetic photo"),
    "Stranger": ("a strange surreal photo", "an ordinary everyday photo"),
}


def unit(x):
    """Scale vectors to length 1, so a dot product measures similarity."""
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


class MoodBoard:
    def __init__(self, vectors, encode_text):
        self.vectors = unit(vectors)
        self.directions = []
        for more, less in CONTROLS.values():
            a, b = unit(encode_text([more, less]))
            self.directions.append(unit(a - b))

        self.mood_vectors = unit(encode_text([f"a {m} photo" for m in MOODS]))
        raw = self.vectors @ self.mood_vectors.T       # photos x moods
        self.mean, self.std = raw.mean(axis=0), raw.std(axis=0) + 1e-8
        self.profiles = (raw - self.mean) / self.std   # how unusual each mood is

    def search(self, image_vector, sliders, mood_weight=0.6, count=12,
               same_as_upload=0.97, same_as_result=0.92):
        """Return a list of (photo number, explanation)."""
        original = unit(image_vector)
        query = original.copy()
        for value, direction in zip(sliders, self.directions):
            query += 0.5 * value * direction
        query = unit(query)

        wanted = (query @ self.mood_vectors.T - self.mean) / self.std
        mood = unit(self.profiles) @ unit(wanted)
        content = self.vectors @ query
        scores = mood_weight * mood + (1 - mood_weight) * content

        picked = []
        for i in np.argsort(-scores):
            if self.vectors[i] @ original > same_as_upload:
                continue
            if any(self.vectors[i] @ self.vectors[j] > same_as_result for j, _ in picked):
                continue
            why = self.explain(wanted, self.profiles[i])
            if why == "similar content":
                continue
            picked.append((int(i), why))
            if len(picked) == count:
                break
        return picked

    @staticmethod
    def explain(wanted, profile):
        shared = np.minimum(wanted, profile)   # high only if both are high
        words = [MOODS[k] for k in np.argsort(-shared)[:2] if shared[k] > 0]
        if not words:
            return "similar content"
        return "both feel " + " and ".join(words)
