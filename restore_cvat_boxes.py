#!/usr/bin/env python3
"""Restore CVAT YOLO normalized boxes to pixel coordinates and draw them."""
from pathlib import Path
import os

import cv2

ROOT = Path(__file__).resolve().parent
TARGETS = ("rt-150", "plos02-055")
SIZE_TARGETS = ("rt-125", "rt-150", "rt-200", "plos02-055")
SKIP_DIRS = {".venv", ".git", "runs", "__pycache__"}


def find_label(stem):
    for base in (ROOT, ROOT / "Task2" / "labels" / "train", ROOT / "labels" / "train"):
        path = base / f"{stem}.txt"
        if path.is_file():
            return path
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        if f"{stem}.txt" in filenames:
            return Path(dirpath) / f"{stem}.txt"
    return None


def parse_boxes(path):
    boxes = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 5:
            raise ValueError(f"{path}:{lineno}: expected 5 fields, got {len(fields)}")
        class_id = int(fields[0])
        cx, cy, bw, bh = (float(v) for v in fields[1:])
        for name, value in zip(("cx", "cy", "w", "h"), (cx, cy, bw, bh)):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{path}:{lineno}: {name}={value} not normalized")
        boxes.append((class_id, cx, cy, bw, bh))
    return boxes


for stem in TARGETS:
    label_path = find_label(stem)
    if label_path is None:
        print(f"[skip] {stem}.txt: not found")
        continue
    if label_path.stat().st_size == 0:
        print(f"[skip] {label_path}: empty")
        continue

    image_path = ROOT / f"{stem}.jpg"
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"[skip] {image_path}: cannot read image")
        continue
    height, width = image.shape[:2]
    boxes = parse_boxes(label_path)
    print(f"{label_path}  image={width}x{height}  boxes={len(boxes)}")

    thickness = 3 if width >= 1000 else 2
    for class_id, cx, cy, bw, bh in boxes:
        x1 = (cx - bw / 2) * width
        y1 = (cy - bh / 2) * height
        x2 = (cx + bw / 2) * width
        y2 = (cy + bh / 2) * height
        print(f"  class={class_id} xyxy=({x1:.2f}, {y1:.2f}, {x2:.2f}, {y2:.2f})")
        p1 = (max(0, int(round(x1))), max(0, int(round(y1))))
        p2 = (min(width - 1, int(round(x2))), min(height - 1, int(round(y2))))
        cv2.rectangle(image, p1, p2, (0, 0, 255), thickness)

    output_path = ROOT / f"{stem}-restored.jpg"
    if not cv2.imwrite(str(output_path), image, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise OSError(f"cannot write {output_path}")
    print(f"saved: {output_path}")

print("image sizes:")
for stem in SIZE_TARGETS:
    path = ROOT / f"{stem}.jpg"
    image = cv2.imread(str(path))
    if image is None:
        print(f"  {path.name}: cannot read")
        continue
    height, width = image.shape[:2]
    print(f"  {path.name}: width={width} height={height}")
