# src/recognition/preprocessing.py
"""
Stage 2 for Module 3 (Recognition): convert manifest.csv into YOLO's
expected folder structure + data.yaml.

Run from D:\\AeroNexus:
    python -m src.recognition.preprocessing
"""
import os
import shutil
from pathlib import Path
import pandas as pd

IN_DIR  = Path("data/processed/recognition")
RAW_IMG = Path("data/raw/mar20/JPEGImages")
OUT_DIR = Path("data/processed/recognition")

MANIFEST = IN_DIR / "manifest.csv"
SPLITS   = IN_DIR / "split_assignment.csv"

CLASSES = sorted([
    "A1","A2","A3","A4","A5","A6","A7","A8","A9","A10",
    "A11","A12","A13","A14","A15","A16","A17","A18","A19","A20",
])
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}

SPLIT_NAMES = ["train", "val", "test"]


def _find_image(image_id: str) -> Path | None:
    for ext in (".jpg", ".JPG", ".jpeg", ".JPEG"):
        p = RAW_IMG / f"{image_id}{ext}"
        if p.exists():
            return p
    return None


def _link_or_copy(src: Path, dst: Path):
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    print("[preprocessing] loading manifest + split assignment")
    manifest = pd.read_csv(MANIFEST)
    split_assignment = pd.read_csv(SPLITS)
    print(f"  manifest rows: {len(manifest):,}")
    print(f"  split assignment rows: {len(split_assignment):,}")

    # --- Cast image_id to str ONCE (fix: groupby must use same dtype as split_map) ---
    manifest["image_id"] = manifest["image_id"].astype(str)
    split_assignment["image_id"] = split_assignment["image_id"].astype(str)

    for split in SPLIT_NAMES:
        (OUT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    images_in_manifest = set(manifest["image_id"].unique())
    print(f"  unique images with annotations: {len(images_in_manifest)}")

    split_map = dict(zip(split_assignment["image_id"], split_assignment["split"]))
    to_process = [(iid, split_map.get(iid, "train")) for iid in images_in_manifest]

    grouped = manifest.groupby("image_id")
    print(f"[preprocessing] writing YOLO labels + linking images")
    counts = {"train": {"images": 0, "objects": 0},
              "val":   {"images": 0, "objects": 0},
              "test":  {"images": 0, "objects": 0}}
    skipped_images = []

    for iid, split in to_process:
        img_src = _find_image(iid)
        if img_src is None:
            skipped_images.append(iid)
            continue

        rows = grouped.get_group(iid)
        w = float(rows.iloc[0]["image_w"])
        h = float(rows.iloc[0]["image_h"])
        if w <= 0 or h <= 0:
            skipped_images.append(iid)
            continue

        label_path = OUT_DIR / "labels" / split / f"{iid}.txt"
        lines = []
        for _, r in rows.iterrows():
            cx = ((r["xmin"] + r["xmax"]) / 2.0) / w
            cy = ((r["ymin"] + r["ymax"]) / 2.0) / h
            bw = (r["xmax"] - r["xmin"]) / w
            bh = (r["ymax"] - r["ymin"]) / h
            cx = max(0.0, min(1.0, cx))
            cy = max(0.0, min(1.0, cy))
            bw = max(0.0, min(1.0, bw))
            bh = max(0.0, min(1.0, bh))
            lines.append(f"{int(r['class_id'])} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        label_path.write_text("\n".join(lines))

        dst_img = OUT_DIR / "images" / split / f"{iid}{img_src.suffix}"
        _link_or_copy(img_src, dst_img)

        counts[split]["images"] += 1
        counts[split]["objects"] += len(rows)

    print(f"\n[preprocessing] results:")
    for split in SPLIT_NAMES:
        print(f"  {split:>5s}: {counts[split]['images']:>4d} images, "
              f"{counts[split]['objects']:>5d} objects")
    if skipped_images:
        print(f"  skipped (no image file): {len(skipped_images)}")
        print(f"    first 5: {skipped_images[:5]}")

    yaml_path = OUT_DIR / "data.yaml"
    yaml_lines = [
        f"path:  {OUT_DIR.resolve().as_posix()}",
        "train: images/train",
        "val:   images/val",
        "test:  images/test",
        "",
        f"nc:    {len(CLASSES)}",
        "names:",
    ]
    for i, c in enumerate(CLASSES):
        yaml_lines.append(f"  {i}: {c}")
    yaml_path.write_text("\n".join(yaml_lines) + "\n")
    print(f"\n[preprocessing] saved data.yaml -> {yaml_path}")

    print("\n[preprocessing] sanity check on label files:")
    sample = next((OUT_DIR / "labels" / "train").glob("*.txt"), None)
    if sample:
        content = sample.read_text().splitlines()
        print(f"  sample: {sample.name} ({len(content)} boxes)")
        for line in content[:3]:
            print(f"    {line}")

    print("\nDONE.")


if __name__ == "__main__":
    main()