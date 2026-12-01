#!/usr/bin/env python3
"""YOLO11n single-frame smoke test: sports-ball boxes only, 0-based frame index."""
import argparse
import json
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent


def read_frame(path, index):
    reader = cv2.VideoCapture(str(path))
    if not reader.isOpened():
        raise SystemExit(f"无法打开视频: {path}")
    try:
        fps = reader.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            raise SystemExit(f"视频帧率无效: {path}")
        frame = None
        for _ in range(index + 1):
            ok, frame = reader.read()
            if not ok:
                raise SystemExit(f"无法解码第 {index} 帧: {path}")
    finally:
        reader.release()
    return frame, fps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("basketball.mp4"), help="输入视频")
    parser.add_argument("--frame", type=int, default=100, help="0 起的帧号")
    parser.add_argument("--weights", type=Path, default=ROOT / "yolo11n.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=.25)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs/smoke")
    args = parser.parse_args()

    frame, fps = read_frame(args.source, args.frame)
    model = YOLO(str(args.weights))
    target = next(i for i, name in model.names.items() if name.lower() == "sports ball")
    started = time.perf_counter()
    result = model.predict(
        frame, imgsz=args.imgsz, conf=args.conf, classes=[target],
        device="cpu", verbose=False,
    )[0]
    elapsed = round((time.perf_counter() - started) * 1000, 2)
    detections = [
        {
            "bbox_xyxy": [round(float(v), 2) for v in box.xyxy[0].tolist()],
            "class": result.names[int(box.cls[0])],
            "confidence": round(float(box.conf[0]), 4),
        }
        for box in result.boxes
    ]

    stem = f"frame-{args.frame:04d}"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pictures = {
        "input": args.output_dir / f"{stem}-input.jpg",
        "detected": args.output_dir / f"{stem}-detected.jpg",
    }
    if not cv2.imwrite(str(pictures["input"]), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise OSError(f"无法写图: {pictures['input']}")
    if not cv2.imwrite(str(pictures["detected"]), result.plot(), [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise OSError(f"无法写图: {pictures['detected']}")

    record = {
        "source": str(args.source),
        "frame": args.frame,
        "time_s": round(args.frame / fps, 4),
        "width": frame.shape[1],
        "height": frame.shape[0],
        "weights": str(args.weights),
        "imgsz": args.imgsz,
        "conf": args.conf,
        "classes": [result.names[target]],
        "elapsed_ms": elapsed,
        "detections": detections,
    }
    (args.output_dir / f"{stem}.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(record, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
