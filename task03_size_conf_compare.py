#!/usr/bin/env python3
"""Task 3: compare YOLO11n input size / confidence on the 14 validation frames."""
from collections import defaultdict
import csv
import json
from pathlib import Path

import cv2
import numpy as np

import lab

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "runs" / "task03"
VAL_DIR = lab.DATA / "images" / "val"
CONFIGS = (("A", 640, 0.10), ("B", 320, 0.10), ("C", 320, 0.25))
FOCUS_FRAMES = (25, 275)
MATCH_IOU = lab.MATCH_IOU


def draw_panel(image, frame, config_name, imgsz, conf, detections, best_iou, matched):
    panel = image.copy()
    height, width = panel.shape[:2]
    overlay = panel.copy()
    cv2.rectangle(overlay, (0, 0), (width, 58), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.72, panel, 0.28, 0, panel)

    cv2.putText(
        panel, f"rt-{frame:03d} | {config_name}: {imgsz}/{conf:.2f}", (6, 20),
        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA,
    )
    status = "HIT" if matched else "MISS"
    status_color = (0, 255, 0) if matched else (0, 0, 255)
    cv2.putText(
        panel, f"det={len(detections)}  IoU={best_iou:.2f}  {status}", (6, 46),
        cv2.FONT_HERSHEY_SIMPLEX, 0.48, status_color, 1, cv2.LINE_AA,
    )

    for detection in detections:
        x1, y1, x2, y2 = (int(round(v)) for v in detection["bbox_xyxy"])
        p1 = (max(0, x1), max(58, y1))
        p2 = (min(width - 1, x2), min(height - 1, y2))
        cv2.rectangle(panel, p1, p2, (0, 0, 255), 2)
        text = f"{detection['confidence']:.2f}"
        tx, ty = p1[0] + 2, max(74, p1[1] - 5)
        cv2.putText(panel, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(panel, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 0, 255), 1, cv2.LINE_AA)
    return panel


def main():
    rows = [row for row in lab.read_annotations() if row["split"] == "val"]
    if len(rows) != 14:
        raise SystemExit(f"expected 14 val rows, got {len(rows)}")
    for row in rows:
        if not (VAL_DIR / f"{row['stem']}.jpg").is_file():
            raise SystemExit(f"missing validation image: {row['stem']}.jpg")

    OUT.mkdir(parents=True, exist_ok=True)
    model, target = lab.load_detector(lab.WEIGHTS)

    summaries = {}
    focus = {}
    for name, imgsz, conf in CONFIGS:
        stats = defaultdict(lambda: {"frames": 0, "hits": 0, "false_alarm_frames": 0})
        records = []
        for row in rows:
            image = cv2.imread(str(VAL_DIR / f"{row['stem']}.jpg"))
            detections, elapsed = lab.predict_frame(model, target, image, imgsz, conf)
            label = row["box"]
            best_iou = max((lab.iou(label, d["bbox_xyxy"]) for d in detections), default=0) if label else 0
            matched = bool(label) and best_iou >= MATCH_IOU
            category = lab.group(row)
            group_stats = stats[category]
            group_stats["frames"] += 1
            group_stats["hits"] += matched
            group_stats["false_alarm_frames"] += (not label) and bool(detections)

            records.append({
                "frame": row["frame"],
                "stem": row["stem"],
                "group": category,
                "annotation_xyxy": label,
                "detections": detections,
                "best_iou": round(best_iou, 4),
                "matched": matched,
                "elapsed_ms": elapsed,
            })
            if row["frame"] in FOCUS_FRAMES:
                focus[(name, row["frame"])] = {
                    "image": image,
                    "detections": detections,
                    "best_iou": best_iou,
                    "matched": matched,
                }

        path = OUT / f"{name}-imgsz{imgsz}-conf{conf:.2f}.jsonl".replace(".", "_", 1)
        with path.open("w", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")

        ball_categories = ("edge", "small", "regular")
        summaries[name] = {
            "imgsz": imgsz,
            "conf": conf,
            "groups": {key: dict(value) for key, value in stats.items()},
            "ball": {
                "hits": sum(stats[key]["hits"] for key in ball_categories),
                "frames": sum(stats[key]["frames"] for key in ball_categories),
            },
            "empty": {
                "false_alarm_frames": stats["empty"]["false_alarm_frames"],
                "frames": stats["empty"]["frames"],
            },
            "jsonl": path.name,
        }

    summary = {
        "weights": str(lab.WEIGHTS),
        "split": "val",
        "images": str(VAL_DIR),
        "frames": len(rows),
        "match_iou": MATCH_IOU,
        "edge_frames": [row["frame"] for row in rows if lab.group(row) == "edge"],
        "empty_frames": [row["frame"] for row in rows if lab.group(row) == "empty"],
        "configs": summaries,
    }
    (OUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    with (OUT / "config-stats.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["config", "imgsz", "conf", "ball_hits", "ball_frames",
                         "edge_hits", "edge_frames", "regular_hits", "regular_frames",
                         "false_alarm_frames", "empty_frames"])
        for name, imgsz, conf in CONFIGS:
            item = summaries[name]
            regular = item["groups"].get("regular", {"hits": 0, "frames": 0})
            edge = item["groups"].get("edge", {"hits": 0, "frames": 0})
            writer.writerow([name, imgsz, conf, item["ball"]["hits"], item["ball"]["frames"],
                             edge["hits"], edge["frames"], regular["hits"], regular["frames"],
                             item["empty"]["false_alarm_frames"], item["empty"]["frames"]])

    # 2 rows (frames) x 3 columns (configs)
    rows_images = []
    for frame in FOCUS_FRAMES:
        row_images = []
        for name, imgsz, conf in CONFIGS:
            item = focus[(name, frame)]
            row_images.append(draw_panel(
                item["image"], frame, name, imgsz, conf, item["detections"],
                item["best_iou"], item["matched"],
            ))
        rows_images.append(np.hstack(row_images))
    comparison = np.vstack(rows_images)
    comparison_path = OUT / "frames-025-275-compare.jpg"
    if not cv2.imwrite(str(comparison_path), comparison, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise OSError(f"cannot write {comparison_path}")

    print(f"validation images: {len(rows)}  ({VAL_DIR})")
    print(f"match rule: IoU >= {MATCH_IOU:.2f}; edge={summary['edge_frames']}; empty={summary['empty_frames']}")
    print()
    print(f"{'config':6s} {'imgsz':>5s} {'conf':>5s}  {'ball':>9s}  {'edge':>7s}  {'regular':>9s}  {'false_alarm':>11s}")
    for name, imgsz, conf in CONFIGS:
        item = summaries[name]
        regular = item["groups"].get("regular", {"hits": 0, "frames": 0})
        edge = item["groups"].get("edge", {"hits": 0, "frames": 0})
        print(f"{name:6s} {imgsz:5d} {conf:5.2f}  "
              f"{item['ball']['hits']:2d}/{item['ball']['frames']:<2d}     "
              f"{edge['hits']:2d}/{edge['frames']:<2d}    "
              f"{regular['hits']:2d}/{regular['frames']:<2d}     "
              f"{item['empty']['false_alarm_frames']:2d}/{item['empty']['frames']:<2d}")
    print()
    for frame in FOCUS_FRAMES:
        print(f"frame {frame}:")
        for name, _, _ in CONFIGS:
            item = focus[(name, frame)]
            print(f"  {name}: det={len(item['detections'])} IoU={item['best_iou']:.4f} "
                  f"matched={item['matched']} confs={[round(d['confidence'], 4) for d in item['detections']]}")
    print()
    print(f"summary: {OUT / 'summary.json'}")
    print(f"csv:     {OUT / 'config-stats.csv'}")
    print(f"compare: {comparison_path}")


if __name__ == "__main__":
    main()
