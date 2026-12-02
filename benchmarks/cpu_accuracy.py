"""Phase 1 accuracy at the deployment threshold.

Copy of the cv_eval.py accuracy path for one 500-image pass at
conf 0.25, nms 0.45, max_det 100, intra-op 8. Adds precision, recall,
and F1 at IoU 0.50 (greedy class-aware matching). Also runs COCOeval
for mAP so the new pass can be placed beside the published mAP figures.

Author: Arpan Bom
Date: 2026-12-01
This is a new labeled round. It does not replace published table numbers.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from coco_paths import add_repo_src, D, ANN, coco_image, coco_ann, default_model, set_coco_dir
add_repo_src()
from edge_vision.detector import OnnxDetector

from coco_paths import add_repo_src, D, ANN, coco_image, coco_ann, default_model, set_coco_dir
add_repo_src()
MODEL = str(default_model())
OUT_DIR = Path("results")


def sess(threads: int):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    return ort.InferenceSession(MODEL, so, providers=["CPUExecutionProvider"])


def iou_xyxy(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between boxes a (N,4) and b (M,4) in x1,y1,x2,y2."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)
    ax1, ay1, ax2, ay2 = a[:, 0:1], a[:, 1:2], a[:, 2:3], a[:, 3:4]
    bx1, by1, bx2, by2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    ix1 = np.maximum(ax1, bx1)
    iy1 = np.maximum(ay1, by1)
    ix2 = np.minimum(ax2, bx2)
    iy2 = np.minimum(ay2, by2)
    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = area_a + area_b - inter
    return np.where(union > 0, inter / union, 0.0)


def coco_bbox_to_xyxy(bbox) -> tuple[float, float, float, float]:
    x, y, w, h = bbox
    return (float(x), float(y), float(x + w), float(y + h))


def greedy_prf1(coco: COCO, ids: list[int], cat_ids: list[int], res: list[dict], iou_thr: float) -> dict:
    """Greedy class-aware matching at a fixed IoU threshold.

    Crowds: a detection that best-matches a crowd region at IoU >= iou_thr
    and does not match a non-crowd GT is ignored (not TP, not FP), following
    the usual COCO treatment of iscrowd.
    """
    by_img: dict[int, list[dict]] = {}
    for d in res:
        by_img.setdefault(int(d["image_id"]), []).append(d)

    tp = 0
    fp = 0
    fn = 0
    ignored = 0
    for img_id in ids:
        anns = coco.loadAnns(coco.getAnnIds(imgIds=[img_id], catIds=cat_ids))
        gt_regular = [a for a in anns if int(a.get("iscrowd", 0)) == 0 and a.get("ignore", 0) in (0, None)]
        gt_crowd = [a for a in anns if int(a.get("iscrowd", 0)) == 1]
        preds = sorted(by_img.get(img_id, []), key=lambda d: -float(d["score"]))

        # Match independently per category
        cats = set(int(a["category_id"]) for a in anns) | set(int(d["category_id"]) for d in preds)
        matched_gt_ids: set[int] = set()
        for cat in cats:
            gt_cat = [a for a in gt_regular if int(a["category_id"]) == cat]
            crowd_cat = [a for a in gt_crowd if int(a["category_id"]) == cat]
            pred_cat = [d for d in preds if int(d["category_id"]) == cat]
            if gt_cat:
                gt_boxes = np.array([coco_bbox_to_xyxy(a["bbox"]) for a in gt_cat], dtype=np.float64)
            else:
                gt_boxes = np.zeros((0, 4), dtype=np.float64)
            if crowd_cat:
                crowd_boxes = np.array([coco_bbox_to_xyxy(a["bbox"]) for a in crowd_cat], dtype=np.float64)
            else:
                crowd_boxes = np.zeros((0, 4), dtype=np.float64)
            taken = [False] * len(gt_cat)
            for d in pred_cat:
                x, y, w, h = d["bbox"]
                box = np.array([[x, y, x + w, y + h]], dtype=np.float64)
                best_j = -1
                best_iou = 0.0
                if len(gt_boxes):
                    ious = iou_xyxy(box, gt_boxes)[0]
                    for j, val in enumerate(ious):
                        if taken[j]:
                            continue
                        if val >= iou_thr and val > best_iou:
                            best_iou = val
                            best_j = j
                if best_j >= 0:
                    taken[best_j] = True
                    matched_gt_ids.add(int(gt_cat[best_j]["id"]))
                    tp += 1
                    continue
                # No regular GT match: ignore if it overlaps a crowd
                if len(crowd_boxes):
                    cious = iou_xyxy(box, crowd_boxes)[0]
                    if float(np.max(cious)) >= iou_thr:
                        ignored += 1
                        continue
                fp += 1
        fn += len(gt_regular) - sum(1 for a in gt_regular if int(a["id"]) in matched_gt_ids)

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {
        "iou_thr": iou_thr,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "ignored_crowd": ignored,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "n_predictions_considered": tp + fp + ignored,
        "n_regular_gt": tp + fn,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(default_model()))
    ap.add_argument("--coco-dir", default=None)
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()
    set_coco_dir(args.coco_dir)
    global MODEL, OUT_DIR
    MODEL = args.model
    OUT_DIR = Path(args.out_dir)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(
        "python",
        platform.python_version(),
        "onnxruntime",
        ort.__version__,
        "opencv",
        cv2.__version__,
        "cpus",
        os.cpu_count(),
        "executable",
        sys.executable,
        flush=True,
    )
    coco = COCO(str(coco_ann()))
    ids = sorted(coco.getImgIds())[:500]
    cat_ids = sorted(coco.getCatIds())
    conf = 0.25
    nms = 0.45
    max_det = 100
    threads = 8
    print(
        f"ACCURACY model=yolov8n.onnx conf={conf} nms={nms} max_det={max_det} "
        f"threads={threads} n_images={len(ids)} first_id={ids[0]} last_id={ids[-1]}",
        flush=True,
    )
    det = OnnxDetector(
        MODEL,
        (640, 640),
        conf,
        nms,
        ["CPUExecutionProvider"],
        max_det=max_det,
        session=sess(threads),
    )
    res = []
    t0 = time.perf_counter()
    for i in ids:
        info = coco.loadImgs(i)[0]
        img = cv2.imread(str(coco_image(info['file_name'])))
        if img is None:
            raise SystemExit(f"failed to read {info['file_name']}")
        dets, _ = det.detect(img)
        for d in dets:
            x1, y1, x2, y2 = d.bbox
            res.append(
                {
                    "image_id": i,
                    "category_id": cat_ids[d.class_id],
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "score": d.score,
                }
            )
    t1 = time.perf_counter()
    print(f"detect_pass_s={t1 - t0:.2f} detections={len(res)}", flush=True)

    E = COCOeval(coco, coco.loadRes(res), "bbox")
    E.params.imgIds = ids
    E.evaluate()
    E.accumulate()
    E.summarize()
    stats = [float(x) for x in E.stats]
    print(
        f"RESULT conf={conf} nms={nms} max_det={max_det}: "
        f"mAP50-95={stats[0]:.4f} mAP50={stats[1]:.4f} mAP75={stats[2]:.4f} "
        f"AR100={stats[8]:.4f} detections={len(res)}",
        flush=True,
    )

    prf = {}
    for thr in (0.50, 0.75):
        prf[str(thr)] = greedy_prf1(coco, ids, cat_ids, res, thr)
        r = prf[str(thr)]
        print(
            f"PRF1 iou={thr:.2f} P={r['precision']:.4f} R={r['recall']:.4f} "
            f"F1={r['f1']:.4f} TP={r['tp']} FP={r['fp']} FN={r['fn']} "
            f"ignored_crowd={r['ignored_crowd']}",
            flush=True,
        )

    payload = {
        "author": "Arpan Bom",
        "tag": "yolov8n_accuracy_conf0.25_nms0.45_maxdet100",
        "model": MODEL,
        "conf": conf,
        "nms": nms,
        "max_det": max_det,
        "threads": threads,
        "n_images": len(ids),
        "image_ids_first_last": [ids[0], ids[-1]],
        "detections": len(res),
        "detect_pass_s": t1 - t0,
        "coco_stats": {
            "mAP50-95": stats[0],
            "mAP50": stats[1],
            "mAP75": stats[2],
            "AR100": stats[8],
            "all_stats": stats,
        },
        "prf1_greedy": prf,
        "python": platform.python_version(),
        "onnxruntime": ort.__version__,
        "opencv": cv2.__version__,
    }
    out = OUT_DIR / "yolov8n_accuracy_conf025.json"
    # Save detections separately for audit
    (OUT_DIR / "yolov8n_accuracy_conf025_detections.json").write_text(json.dumps(res), encoding="utf-8")
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"WROTE {out}", flush=True)


if __name__ == "__main__":
    main()
