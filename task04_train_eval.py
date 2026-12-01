#!/usr/bin/env python3
"""Task 4: full fine-tune vs freeze-first-10-layers, then evaluate on 14 val frames."""
import csv
import json
import shutil
import time
from pathlib import Path

import cv2

import lab

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "runs" / "task04"
DATA = ROOT / "data.yaml"
BASE_WEIGHTS = ROOT / "yolo11n.pt"
IMGSZ = 640
EPOCHS = 5
EVAL_CONF = 0.25
MATCH_IOU = lab.MATCH_IOU


def export_training_log(source, destination):
    with source.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.reader(stream))
    header = [cell.strip() for cell in rows[0]]
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows[1:])
    return header, rows[1:]


def print_training_log(tag, header, rows):
    wanted = ["epoch", "train/box_loss", "train/cls_loss", "train/dfl_loss",
              "val/box_loss", "val/cls_loss", "val/dfl_loss",
              "metrics/mAP50(B)", "metrics/mAP50-95(B)"]
    present = [name for name in wanted if name in header]
    print(f"\n[{tag}] per-epoch log: {'  '.join(present)}")
    for row in rows:
        values = dict(zip(header, row))
        print("  " + "  ".join(f"{name}={values[name]}" for name in present))


def train_one(name, freeze=None):
    from ultralytics import YOLO

    model = YOLO(str(BASE_WEIGHTS))
    kwargs = {
        "data": str(DATA),
        "epochs": EPOCHS,
        "imgsz": IMGSZ,
        "device": "cpu",
        "project": str(OUT / "train"),
        "name": name,
        "exist_ok": True,
    }
    if freeze is not None:
        kwargs["freeze"] = freeze

    print(f"\n=== training {name} (freeze={freeze}) ===", flush=True)
    started = time.perf_counter()
    model.train(**kwargs)
    elapsed = round(time.perf_counter() - started, 1)

    save_dir = Path(model.trainer.save_dir)
    best_source = save_dir / "weights" / "best.pt"
    if not best_source.is_file():
        raise FileNotFoundError(best_source)
    best_target = OUT / f"best_{name}.pt"
    shutil.copy2(best_source, best_target)

    log_source = save_dir / "results.csv"
    log_target = OUT / f"{name}-training-log.csv"
    header, rows = export_training_log(log_source, log_target)
    print_training_log(name, header, rows)
    print(f"[{name}] best={best_target}  log={log_target}  elapsed={elapsed}s")
    return best_target


def evaluate(weights, name):
    from ultralytics import YOLO

    rows = [row for row in lab.read_annotations() if row["split"] == "val"]
    if len(rows) != 14:
        raise SystemExit(f"expected 14 val rows, got {len(rows)}")

    model = YOLO(str(weights), task=None)
    names = {str(label).lower(): index for index, label in model.names.items()}
    target = names.get("basketball", names.get("sports ball"))
    if target is None:
        raise SystemExit(f"{weights} has no basketball/sports ball class: {model.names}")

    groups = {}
    false_alarm_boxes = 0
    extra_boxes = 0
    best_ious = []
    records = []

    for row in rows:
        image_path = lab.DATA / "images" / "val" / f"{row['stem']}.jpg"
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(image_path)
        detections, elapsed = lab.predict_frame(model, target, image, IMGSZ, EVAL_CONF)
        label = row["box"]
        best_iou = max((lab.iou(label, d["bbox_xyxy"]) for d in detections), default=0) if label else 0
        matched = bool(label) and best_iou >= MATCH_IOU
        category = lab.group(row)
        stats = groups.setdefault(category, {"frames": 0, "hits": 0, "misses": 0,
                                             "false_alarm_frames": 0, "false_alarm_boxes": 0,
                                             "extra_boxes": 0})
        stats["frames"] += 1
        stats["hits"] += matched
        stats["misses"] += bool(label) and not matched
        if not label:
            stats["false_alarm_frames"] += bool(detections)
            stats["false_alarm_boxes"] += len(detections)
            false_alarm_boxes += len(detections)
        added = len(detections) - int(matched)
        stats["extra_boxes"] += added
        extra_boxes += added
        if label:
            best_ious.append(best_iou)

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

    eval_path = OUT / f"eval-{name}.jsonl"
    with eval_path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    ball_categories = ("edge", "small", "regular")
    ball_frames = sum(groups.get(key, {}).get("frames", 0) for key in ball_categories)
    ball_hits = sum(groups.get(key, {}).get("hits", 0) for key in ball_categories)
    empty = groups.get("empty", {"frames": 0, "false_alarm_frames": 0})
    summary = {
        "model": name,
        "weights": str(weights),
        "imgsz": IMGSZ,
        "conf": EVAL_CONF,
        "match_iou": MATCH_IOU,
        "groups": groups,
        "ball_hits": ball_hits,
        "ball_frames": ball_frames,
        "missed_ball_frames": ball_frames - ball_hits,
        "edge_hits": groups.get("edge", {}).get("hits", 0),
        "edge_frames": groups.get("edge", {}).get("frames", 0),
        "regular_hits": groups.get("regular", {}).get("hits", 0),
        "regular_frames": groups.get("regular", {}).get("frames", 0),
        "false_alarm_frames": empty["false_alarm_frames"],
        "empty_frames": empty["frames"],
        "false_alarm_boxes": false_alarm_boxes,
        "extra_boxes": extra_boxes,
        "mean_best_iou": round(sum(best_ious) / len(best_ious), 4) if best_ious else 0.0,
        "jsonl": eval_path.name,
    }
    return summary


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if not DATA.is_file():
        raise SystemExit(f"missing {DATA}")
    if not BASE_WEIGHTS.is_file():
        raise SystemExit(f"missing {BASE_WEIGHTS}")

    full_weights = train_one("full", freeze=None)
    freeze_weights = train_one("freeze", freeze=10)

    summaries = {
        "full": evaluate(full_weights, "full"),
        "freeze": evaluate(freeze_weights, "freeze"),
    }
    comparison = {
        "base_weights": str(BASE_WEIGHTS),
        "data": str(DATA),
        "epochs": EPOCHS,
        "imgsz": IMGSZ,
        "eval_conf": EVAL_CONF,
        "match_iou": MATCH_IOU,
        "models": summaries,
    }
    (OUT / "comparison.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    columns = ["model", "ball_hits", "ball_frames", "edge_hits", "edge_frames",
               "regular_hits", "regular_frames", "missed_ball_frames",
               "false_alarm_frames", "empty_frames", "false_alarm_boxes",
               "extra_boxes", "mean_best_iou"]
    with (OUT / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for name in ("full", "freeze"):
            item = summaries[name]
            writer.writerow([item.get(column, "") for column in columns])

    print("\n=== evaluation on 14 val frames (imgsz=640, conf=0.25, IoU>=0.50) ===")
    print(f"{'metric':24s} {'best_full.pt':>16s} {'best_freeze.pt':>16s}")
    rows_to_print = [
        ("ball match", "ball_hits", "ball_frames"),
        ("edge ball match", "edge_hits", "edge_frames"),
        ("regular ball match", "regular_hits", "regular_frames"),
        ("missed ball frames", "missed_ball_frames", None),
        ("false alarm frames", "false_alarm_frames", "empty_frames"),
        ("false alarm boxes", "false_alarm_boxes", None),
        ("extra boxes", "extra_boxes", None),
        ("mean best IoU", "mean_best_iou", None),
    ]
    for label, numerator, denominator in rows_to_print:
        cells = []
        for name in ("full", "freeze"):
            item = summaries[name]
            value = item[numerator]
            cells.append(f"{value}/{item[denominator]}" if denominator else str(value))
        print(f"{label:24s} {cells[0]:>16s} {cells[1]:>16s}")
    print(f"\ncomparison: {OUT / 'comparison.json'}")
    print(f"comparison csv: {OUT / 'comparison.csv'}")


if __name__ == "__main__":
    main()
