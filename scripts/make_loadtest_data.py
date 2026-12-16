"""Generate ~50 varied JPEGs and ~200 varied sentences into loadtest/data/ (deterministic)."""
import random
from pathlib import Path

from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parent.parent / "loadtest" / "data"

POS = ["loved", "adored", "enjoyed", "admired", "was moved by"]
NEG = ["hated", "regretted watching", "was bored by", "could not stand", "was disappointed by"]
NEU = ["watched", "saw", "heard about", "read a review of", "discussed"]
THINGS = ["this film", "the new album", "that restaurant", "the sequel", "this book", "the hotel", "the play",
          "this game", "the documentary", "that phone"]
TAILS = ["", " and would tell everyone", " from start to finish", ", honestly", " last weekend with friends",
         ", although the middle dragged on for far too long and the ending felt rushed and unearned"]


def sentences(rng):
    out = set()
    while len(out) < 200:
        verb = rng.choice([POS, NEG, NEU])
        out.add(f"I {rng.choice(verb)} {rng.choice(THINGS)}{rng.choice(TAILS)}.")
    return sorted(out)


def images(rng):
    for i in range(50):
        w, h = rng.randint(200, 600), rng.randint(200, 600)
        img = Image.effect_noise((w, h), rng.randint(10, 80)).convert("RGB")
        tint = Image.new("RGB", (w, h), tuple(rng.randint(0, 255) for _ in range(3)))
        img = Image.blend(img, tint, rng.random())
        d = ImageDraw.Draw(img)
        for _ in range(rng.randint(1, 6)):
            x, y = rng.randint(0, w), rng.randint(0, h)
            d.ellipse([x, y, x + rng.randint(10, 200), y + rng.randint(10, 200)], fill=tuple(rng.randint(0, 255) for _ in range(3)))
        img.save(OUT / f"img_{i:02d}.jpg", quality=85)


if __name__ == "__main__":
    rng = random.Random(0)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sentences.txt").write_text("\n".join(sentences(rng)) + "\n", encoding="utf-8")
    images(rng)
