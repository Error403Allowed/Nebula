#!/usr/bin/env python3
"""Merge Roboflow COCO zips into dataset_raw/ with clean class folders.

Reads _annotations.coco.json from each zip's train/valid/test splits,
maps category names to your class scheme, assigns each image to its
primary class, samples, and copies into dataset_raw/<class>/.

Run: python3 build_dataset.py
"""
import json, random, shutil, zipfile
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).parent
RAW = ROOT / "dataset_raw"
SAMPLE_CAP = 400
random.seed(42)

# Map Roboflow category names -> your class names
CLASS_MAP = {
    "comet": "comet",
    "galaxy": "galaxy",
    "nebula": "nebula",
    "globular_cluster": "star",
    "globular cluster": "star",
    "asteroid": "asteroid",
    "black-hole": "black_hole",
    "black_hole": "black_hole",
    "black hole": "black_hole",
    "planet": "planet",
    "sun-star": "star",
    "sun_star": "star",
    "sun star": "star",
    "meteoroid": "comet_asteroid",
    "meteor": "comet_asteroid",
    "supernova": "supernova",
    "moon": "moon",
    "first quarter moon": "moon",
    "full moon": "moon",
    "new moon": "moon",
    "third quarter moon": "moon",
    "waning gibbous moon": "moon",
    "wanning cresent moon": "moon",
    "waxing cresent moon": "moon",
    "waxing gibbous moon": "moon",
}

# Classes we skip entirely (not in your final set)
SKIP = {"satellite", "satellites"}

# Zip filename -> dataset tag
ZIP_TAGS = {
    "cosmica.zip": "cosmica",
    "supernova.zip": "supernova",
    "cel_bodies.zip": "celbodies",
    "moon.zip": "moon",
}

def process_zip(zip_path, tag):
    tmp = ROOT / f"_tmp_{tag}"
    if tmp.exists():
        shutil.rmtree(tmp)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(tmp)

    by_class = defaultdict(list)
    for split in ["train", "valid", "test"]:
        ann_file = tmp / split / "_annotations.coco.json"
        if not ann_file.exists():
            continue
        with open(ann_file) as f:
            coco = json.load(f)

        cat_map = {c["id"]: c["name"] for c in coco.get("categories", [])}
        img_map = {i["id"]: i["file_name"] for i in coco.get("images", [])}

        img_cats = defaultdict(Counter)
        for a in coco.get("annotations", []):
            img_id = a["image_id"]
            cat_name = cat_map.get(a["category_id"], "").lower()
            if cat_name in SKIP:
                continue
            img_cats[img_id][cat_name] += 1

        for img_id, cat_counts in img_cats.items():
            fname = img_map.get(img_id)
            if not fname:
                continue
            img_path = tmp / split / fname
            if not img_path.exists():
                continue
            primary = cat_counts.most_common(1)[0][0]
            mapped = CLASS_MAP.get(primary)
            if mapped:
                by_class[mapped].append(img_path)

    counts = {}
    for cls, imgs in by_class.items():
        random.shuffle(imgs)
        taken = imgs[:SAMPLE_CAP]
        dest = RAW / cls
        dest.mkdir(parents=True, exist_ok=True)
        for i, img in enumerate(taken):
            out = dest / f"{cls}_rf_{tag}_{i:04d}{img.suffix}"
            shutil.copy2(img, out)
        counts[cls] = len(taken)
        print(f"  {cls}: {len(taken)} (from {len(imgs)} available)")

    shutil.rmtree(tmp)
    return counts

def main():
    RAW.mkdir(exist_ok=True)
    zips = [ROOT / n for n in ZIP_TAGS if (ROOT / n).exists()]
    if not zips:
        print("No matching zips found.")
        return

    total = defaultdict(int)
    for zp in sorted(zips):
        tag = ZIP_TAGS[zp.name]
        print(f"\n=== {zp.name} ===")
        counts = process_zip(zp, tag)
        for k, v in counts.items():
            total[k] += v

    print("\n=== TOTALS ADDED ===")
    for k, v in sorted(total.items()):
        print(f"{k}: {v}")
    print("\nDone. Now run: python3 prepare_dataset.py")

if __name__ == "__main__":
    main()
