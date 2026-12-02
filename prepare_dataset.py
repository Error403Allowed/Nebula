#!/usr/bin/env python3
"""Prepare the 8-class dataset for training.

Uses only the cleaned, capped folders in dataset_raw/ (Roboflow COCO merge).
Legacy cosmos_extracted data is skipped to preserve the class balance.

Run: python3 prepare_dataset.py
"""
import csv
import json
import random
import shutil
from pathlib import Path

import imagehash
from PIL import Image

RAW_ROOT = Path('dataset_raw')
OUT_ROOT = Path('dataset')
SEED = 42
VAL_FRACTION = 0.2
MIN_SIDE = 200
DUP_DISTANCE = 4
MIN_CLASS_SIZE = 30

SKIP_FOLDERS = {'cosmos_extracted'}
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp'}


def list_images(folder):
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and not p.name.startswith('.')
    )


def collect_sources():
    sources = {}
    for folder in sorted(RAW_ROOT.iterdir()):
        if folder.is_dir() and folder.name not in SKIP_FOLDERS and not folder.name.startswith('.'):
            sources.setdefault(folder.name, []).extend(list_images(folder))
    return sources


def inspect_image(path):
    try:
        with Image.open(path) as im:
            im.load()
            if min(im.size) < MIN_SIDE:
                return None, 'too_small'
            rgb = im.convert('RGB')
            return int(str(imagehash.phash(rgb)), 16), None
    except Exception:
        return None, 'unreadable'


def hamming(a, b):
    return bin(a ^ b).count('1')


def clean(sources):
    kept = {}
    seen = []
    rejected = []
    for cls in sorted(sources):
        kept[cls] = []
        for path in sources[cls]:
            h, reason = inspect_image(path)
            if reason:
                rejected.append((str(path), cls, reason, ''))
                continue
            match = next((p for (sh, p) in seen if hamming(h, sh) <= DUP_DISTANCE), None)
            if match:
                rejected.append((str(path), cls, 'duplicate', str(match)))
                continue
            seen.append((h, path))
            kept[cls].append(path)
    return kept, rejected


def save_jpeg(src, dest):
    with Image.open(src) as im:
        im.convert('RGB').save(dest, 'JPEG', quality=95)


def main():
    rng = random.Random(SEED)
    sources = collect_sources()
    print(f'Found {len(sources)} classes before cleaning.')

    kept, rejected = clean(sources)

    with open('rejected.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['path', 'class', 'reason', 'duplicate_of'])
        writer.writerows(rejected)
    print(f'Rejected {len(rejected)} images (see rejected.csv). Originals in dataset_raw were not touched.')

    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)

    class_names = []
    total_train = 0
    total_val = 0

    for cls in sorted(kept):
        images = kept[cls]
        if not images:
            raise RuntimeError(f'No usable images for class {cls}')
        if len(images) < MIN_CLASS_SIZE:
            print(f'WARNING: {cls} has only {len(images)} images after cleaning.')

        rng.shuffle(images)
        val_count = max(1, int(len(images) * VAL_FRACTION))
        val_images = images[:val_count]
        train_images = images[val_count:]

        train_dir = OUT_ROOT / 'train' / cls
        val_dir = OUT_ROOT / 'val' / cls
        train_dir.mkdir(parents=True, exist_ok=True)
        val_dir.mkdir(parents=True, exist_ok=True)

        for i, src in enumerate(train_images):
            save_jpeg(src, train_dir / f'{cls}_{i:05d}.jpg')
        for i, src in enumerate(val_images):
            save_jpeg(src, val_dir / f'{cls}_{i:05d}.jpg')

        class_names.append(cls)
        total_train += len(train_images)
        total_val += len(val_images)
        print(f'{cls}: {len(train_images)} train, {len(val_images)} val')

    with open('class_names.json', 'w') as f:
        json.dump(class_names, f, indent=2)

    print(f'\nTotal: {total_train} train, {total_val} val across {len(class_names)} classes.')
    print('Wrote dataset/ and class_names.json')


if __name__ == '__main__':
    main()
