#!/usr/bin/env python3
"""Task 5: YOLO11n (416, conf=0.10) on the 8 held-out Jackson test frames."""
import csv
from pathlib import Path

import cv2

import lab

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "runs" / "jackson-eval"
WEIGHTS = ROOT / "yolo11n.pt"
IMGSZ = 416
CONF = 0.10
MATCH_IOU = lab.MATCH_IOU


def main():
    from ultralytics import YOLO

    OUT.mkdir(parents=True, exist_ok=True)
    rows = [row for row in lab.read_annotations() if row["split"] == "test"]
    if len(rows) != 8:
        raise SystemExit(f"expected 8 test rows, got {len(rows)}")

    model = YOLO(str(WEIGHTS))
    target = next(index for index, name in model.names.items() if name.lower() == "sports ball")

    results = []
    chosen = None
    for row in rows:
        image = cv2.imread(str(lab.DATA / "images" / "test" / f"{row['stem']}.jpg"))
        if image is None:
            raise FileNotFoundError(row["stem"])
        prediction = model.predict(
            image, imgsz=IMGSZ, conf=CONF, classes=[target], device="cpu", verbose=False
        )[0]
        detections = sorted(
            (
                {"bbox_xyxy": [float(v) for v in box], "confidence": float(conf)}
                for box, conf in zip(prediction.boxes.xyxy.tolist(), prediction.boxes.conf.tolist())
            ),
            key=lambda item: item["confidence"],
            reverse=True,
        )

        label = row["box"]
        ious = [lab.iou(label, item["bbox_xyxy"]) for item in detections] if label else []
        best_iou = max(ious, default=0.0)
        matched = bool(label) and best_iou >= MATCH_IOU
        # One detection may be the true positive; every other detection is a false positive.
        true_positives = int(matched)
        false_positives = len(detections) - true_positives
        missed = bool(label) and not matched
        false_alarm = false_positives > 0
        result = {
            "stem": row["stem"],
            "frame": row["frame"],
            "has_gt": bool(label),
            "annotation_xyxy": label,
            "detections": detections,
            "best_iou": round(best_iou, 4),
            "matched": matched,
            "missed": missed,
            "false_positives": false_positives,
            "false_alarm": false_alarm,
            "image": image,
        }
        results.append(result)
        if chosen is None and detections:
            chosen = result

    columns = ["stem", "frame", "has_gt", "num_detections", "best_iou",
               "matched", "missed", "false_positives", "false_alarm"]
    with (OUT / "frames.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for item in results:
            writer.writerow([
                item["stem"], item["frame"], item["has_gt"], len(item["detections"]),
                item["best_iou"], item["matched"], item["missed"],
                item["false_positives"], item["false_alarm"],
            ])

    print(f"weights={WEIGHTS} imgsz={IMGSZ} conf={CONF} match_iou={MATCH_IOU}")
    print(f"{'file':14s} {'frame':>5s} {'GT':>4s} {'dets':>5s} {'IoU':>7s} "
          f"{'match':>6s} {'miss':>5s} {'FP':>3s} {'false_alarm':>12s}")
    for item in results:
        print(f"{item['stem']:14s} {item['frame']:5d} {str(item['has_gt']):>4s} "
              f"{len(item['detections']):5d} {item['best_iou']:7.4f} "
              f"{str(item['matched']):>6s} {str(item['missed']):>5s} "
              f"{item['false_positives']:3d} {str(item['false_alarm']):>12s}")

    review = [item for item in results if item["missed"] or item["false_alarm"]]
    print("\n需人工复核（漏检或误报）：")
    if review:
        for item in review:
            reasons = []
            if item["missed"]:
                reasons.append("漏检")
            if item["false_alarm"]:
                reasons.append(f"误报 {item['false_positives']} 框")
            print(f"  {item['stem']} (frame {item['frame']}): {' + '.join(reasons)}")
    else:
        print("  无")

    if chosen is None:
        raise SystemExit("no detections on any of the 8 frames; cannot draw prediction box")

    image = chosen["image"].copy()
    height, width = image.shape[:2]
    gt = [int(round(v)) for v in chosen["annotation_xyxy"]]
    prediction_box = [int(round(v)) for v in chosen["detections"][0]["bbox_xyxy"]]
    cv2.rectangle(image, tuple(gt[:2]), tuple(gt[2:]), (0, 0, 255), 5)
    cv2.rectangle(image, tuple(prediction_box[:2]), tuple(prediction_box[2:]), (0, 255, 0), 5)
    cv2.putText(image, "GT", (gt[0] + 6, max(30, gt[1] - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(image, "GT", (gt[0] + 6, max(30, gt[1] - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.putText(image, "pred", (prediction_box[0] + 6, max(30, prediction_box[1] - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(image, "pred", (prediction_box[0] + 6, max(30, prediction_box[1] - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA)
    text = f"frame {chosen['frame']}  IoU={chosen['best_iou']:.4f}"
    cv2.putText(image, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 6, cv2.LINE_AA)
    cv2.putText(image, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)

    annotated_path = OUT / f"{chosen['stem']}-gt-pred.jpg"
    if not cv2.imwrite(str(annotated_path), image, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise OSError(f"cannot write {annotated_path}")

    print(f"\nchosen: {chosen['stem']} (frame {chosen['frame']})")
    print(f"  GT   xyxy={gt}  red")
    print(f"  pred xyxy={prediction_box}  conf={chosen['detections'][0]['confidence']:.4f}  green")
    print(f"  IoU={chosen['best_iou']:.4f}")
    print(f"  image: {annotated_path}")
    print(f"  table: {OUT / 'frames.csv'}")
    print(f"review frames: {len(review)}/{len(results)}")


if __name__ == "__main__":
    main()
