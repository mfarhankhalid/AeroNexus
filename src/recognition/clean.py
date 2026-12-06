# src/recognition/clean.py
"""
Stage 1 for Module 3 (Recognition): parse MAR20 annotations into a
canonical manifest + split assignment.

Run from D:\\AeroNexus:
    python -m src.recognition.clean

Inputs (all confirmed present, 3,842 images = 3,842 XMLs):
    data/raw/mar20/Annotations/Horizontal Bounding Boxes/*.xml
    data/raw/mar20/JPEGImages/*.jpg
    data/raw/mar20/ImageSets/Main/train.txt    (1,331 entries)
    data/raw/mar20/ImageSets/Main/test.txt     (2,511 entries)

Outputs:
    data/processed/recognition/manifest.csv
        image_id, class_name, class_id, xmin, ymin, xmax, ymax,
        image_w, image_h, split

    data/processed/recognition/split_assignment.csv
        image_id, split

    outputs/metrics/m3_dataset_stats.json
"""
import os
import re
import json
import random
from pathlib import Path
from collections import Counter, defaultdict
import xml.etree.ElementTree as ET

import pandas as pd

RAW_DIR     = Path("data/raw/mar20")
ANN_DIR     = RAW_DIR / "Annotations" / "Horizontal Bounding Boxes"
IMG_DIR     = RAW_DIR / "JPEGImages"
SPLIT_DIR   = RAW_DIR / "ImageSets" / "Main"
OUT_DIR     = Path("data/processed/recognition")
MET_DIR     = Path("outputs/metrics")
OUT_DIR.mkdir(parents=True, exist_ok=True)
MET_DIR.mkdir(parents=True, exist_ok=True)

# Class order: alphabetical (YOLO uses this order in data.yaml)
CLASSES = sorted([
    "A1","A2","A3","A4","A5","A6","A7","A8","A9","A10",
    "A11","A12","A13","A14","A15","A16","A17","A18","A19","A20",
])
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}

VAL_FRACTION = 0.15    # take 15% of official train.txt for our val split
SEED = 42


def _read_split(path: Path) -> list[str]:
    """Read a split file — one image_id per line, no extension."""
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def _find_image(image_id: str) -> Path | None:
    """Locate image by id; handle .jpg/.JPG/.jpeg case mismatches."""
    for ext in (".jpg", ".JPG", ".jpeg", ".JPEG"):
        p = IMG_DIR / f"{image_id}{ext}"
        if p.exists():
            return p
    return None


def _parse_xml(xml_path: Path) -> tuple[int, int, list[dict]]:
    """Return (width, height, objects). Each object: class_name, xmin, ymin, xmax, ymax."""
    try:
        tree = ET.parse(xml_path)
    except ET.ParseError as e:
        raise ValueError(f"Malformed XML {xml_path}: {e}")

    root = tree.getroot()
    size = root.find("size")
    if size is None:
        raise ValueError(f"No <size> in {xml_path}")
    width  = int(size.findtext("width",  default="0"))
    height = int(size.findtext("height", default="0"))
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image size {width}x{height} in {xml_path}")

    objects = []
    for obj in root.findall("object"):
        name = obj.findtext("name")
        if name is None:
            continue
        name = name.strip()
        if name not in CLASS_TO_ID:
            print(f"  [warn] unknown class {name!r} in {xml_path.name} — skipping")
            continue
        box = obj.find("bndbox")
        if box is None:
            continue
        try:
            xmin = int(float(box.findtext("xmin")))
            ymin = int(float(box.findtext("ymin")))
            xmax = int(float(box.findtext("xmax")))
            ymax = int(float(box.findtext("ymax")))
        except (TypeError, ValueError):
            continue

        # Clip to image bounds
        xmin = max(0, min(xmin, width))
        ymin = max(0, min(ymin, height))
        xmax = max(0, min(xmax, width))
        ymax = max(0, min(ymax, height))

        if xmax <= xmin or ymax <= ymin:
            continue  # zero-area after clip

        objects.append({
            "class_name": name,
            "class_id":   CLASS_TO_ID[name],
            "xmin": xmin, "ymin": ymin,
            "xmax": xmax, "ymax": ymax,
        })
    return width, height, objects


def main():
    print("[clean] reading official split files")
    train_ids = _read_split(SPLIT_DIR / "train.txt")
    test_ids  = _read_split(SPLIT_DIR / "test.txt")
    print(f"  official train: {len(train_ids)}")
    print(f"  official test:  {len(test_ids)}")

    # Split official train 85/15 into our_train / our_val
    rng = random.Random(SEED)
    shuffled = train_ids.copy()
    rng.shuffle(shuffled)
    n_val = int(round(len(shuffled) * VAL_FRACTION))
    our_val   = shuffled[:n_val]
    our_train = shuffled[n_val:]

    split_assignment: dict[str, str] = {}
    for iid in our_train: split_assignment[iid] = "train"
    for iid in our_val:   split_assignment[iid] = "val"
    for iid in test_ids:  split_assignment[iid] = "test"
    print(f"  our split: train={len(our_train)}, val={len(our_val)}, test={len(test_ids)}")

    # Parse every XML once
    print("\n[clean] parsing annotations")
    xml_files = sorted(ANN_DIR.glob("*.xml"))
    print(f"  found {len(xml_files)} XML files")

    rows = []
    missing_images = []
    missing_annotations = []
    empty_objects = []
    class_counter = Counter()
    objects_per_image = []

    seen_images = set()
    for xml_path in xml_files:
        image_id = xml_path.stem
        seen_images.add(image_id)

        img_path = _find_image(image_id)
        if img_path is None:
            missing_images.append(image_id)
            continue

        try:
            w, h, objs = _parse_xml(xml_path)
        except ValueError as e:
            print(f"  [skip] {e}")
            continue

        if not objs:
            empty_objects.append(image_id)

        split = split_assignment.get(image_id)
        if split is None:
            # Image not in either split file — put it in train by default
            split = "train"

        objects_per_image.append(len(objs))
        for o in objs:
            class_counter[o["class_name"]] += 1
            rows.append({
                "image_id":   image_id,
                "class_name": o["class_name"],
                "class_id":   o["class_id"],
                "xmin": o["xmin"], "ymin": o["ymin"],
                "xmax": o["xmax"], "ymax": o["ymax"],
                "image_w":    w,
                "image_h":    h,
                "split":      split,
            })

    # Check for split-file entries that have no annotation
    all_ids = set(split_assignment.keys())
    for iid in all_ids:
        if iid not in seen_images:
            missing_annotations.append(iid)

    print(f"\n[clean] results:")
    print(f"  images parsed: {len(seen_images) - len(missing_images)}")
    print(f"  missing images: {len(missing_images)}")
    print(f"  missing annotations: {len(missing_annotations)}")
    print(f"  images with 0 objects: {len(empty_objects)}")
    print(f"  total objects written: {len(rows):,}")

    if missing_images[:5]:
        print(f"  first missing images: {missing_images[:5]}")
    if missing_annotations[:5]:
        print(f"  first missing annotations: {missing_annotations[:5]}")

    # Write manifest
    df = pd.DataFrame(rows)
    manifest_path = OUT_DIR / "manifest.csv"
    df.to_csv(manifest_path, index=False)
    print(f"\n[clean] saved manifest -> {manifest_path}  ({len(df):,} rows)")

    # Write split assignment (all images in split files, not just those with objects)
    sa_rows = [{"image_id": k, "split": v} for k, v in split_assignment.items()]
    sa_df = pd.DataFrame(sa_rows)
    sa_path = OUT_DIR / "split_assignment.csv"
    sa_df.to_csv(sa_path, index=False)
    print(f"[clean] saved split assignment -> {sa_path}  ({len(sa_df):,} rows)")

    # Stats
    split_counts = sa_df["split"].value_counts().to_dict()
    stats = {
        "total_images":          int(len(sa_df)),
        "total_objects":         int(len(df)),
        "total_classes":         len(CLASSES),
        "class_names":           CLASSES,
        "class_id_map":          CLASS_TO_ID,
        "class_counts":          dict(sorted(class_counter.items())),
        "split_sizes":           split_counts,
        "objects_per_image_mean": float(sum(objects_per_image) / max(len(objects_per_image), 1)),
        "objects_per_image_max":  int(max(objects_per_image) if objects_per_image else 0),
        "objects_per_image_min":  int(min(objects_per_image) if objects_per_image else 0),
        "images_with_no_objects": len(empty_objects),
        "missing_images":        len(missing_images),
        "missing_annotations":   len(missing_annotations),
        "split_seed":            SEED,
        "val_fraction_of_official_train": VAL_FRACTION,
        "note": "Official MAR20 split: 1331 train / 2511 test. We split official train 85/15 into our train/val. Official test held out.",
    }
    stats_path = MET_DIR / "m3_dataset_stats.json"
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"[clean] saved stats -> {stats_path}")

    print(f"\n[clean] class distribution:")
    for c in CLASSES:
        print(f"  {c:>4s}: {class_counter.get(c, 0):>5d}")

    print(f"\n[clean] split sizes: {split_counts}")
    print("\nDONE.")


if __name__ == "__main__":
    main()