"""Download the labelled samples for the Phase 4 accuracy check and INT8 calibration into data/ (gitignored).

- Imagenette (fast.ai, 10 ImageNet classes, 320 px, ~330 MB download, streamed): the whole validation split
  (3,925 images) -> data/imagenette/val/<wnid>/, and 10 training images per class (100) ->
  data/imagenette/calib/<wnid>/ for ResNet-50 static quantization. Calibration and evaluation never overlap.
- SST-2 validation (872 labelled sentences) from the Hugging Face datasets-server API -> data/sst2_validation.jsonl.

Usage: uv run python -m scripts.fetch_eval_data
"""
import json
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
IMAGENETTE_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz"
SST2_URL = "https://datasets-server.huggingface.co/rows?dataset=stanfordnlp/sst2&config=default&split=validation"
CALIB_PER_CLASS = 10


def fetch_imagenette():
    out = DATA / "imagenette"
    calib_counts = {}
    with urllib.request.urlopen(IMAGENETTE_URL, timeout=60) as resp, tarfile.open(fileobj=resp, mode="r|gz") as tar:
        for member in tar:  # streamed: members arrive in archive order, nothing seeks
            parts = Path(member.name).parts  # imagenette2-320/<split>/<wnid>/<file>.JPEG
            if not member.isfile() or len(parts) != 4 or not parts[3].endswith(".JPEG"):
                continue
            split, wnid, fname = parts[1:]
            if not wnid.isalnum():  # e.g. "..": archive names are not trusted
                continue
            if split == "train":
                if calib_counts.get(wnid, 0) >= CALIB_PER_CLASS:
                    continue
                calib_counts[wnid] = calib_counts.get(wnid, 0) + 1
                dest = out / "calib" / wnid / fname
            elif split == "val":
                dest = out / "val" / wnid / fname
            else:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(tar.extractfile(member).read())
    print("imagenette:", sum(1 for _ in (out / "val").rglob("*.JPEG")), "val,",
          sum(1 for _ in (out / "calib").rglob("*.JPEG")), "calib")


def fetch_sst2():
    rows, offset = [], 0
    while True:
        page = json.load(urllib.request.urlopen(f"{SST2_URL}&offset={offset}&length=100", timeout=60))
        rows += [{"sentence": r["row"]["sentence"], "label": r["row"]["label"]} for r in page["rows"]]
        offset += 100
        if offset >= page["num_rows_total"]:
            break
    assert len(rows) == 872, len(rows)
    with open(DATA / "sst2_validation.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print("sst2:", len(rows), "sentences")


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    fetch_sst2()
    fetch_imagenette()
