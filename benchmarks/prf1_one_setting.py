"""Phase 4: one-setting-at-a-time P/R/F1 for the paper case study.

First exactly reproduces the phase 1 deployment operating point
(conf 0.25, nms 0.45, max_det 100) as the baseline, then changes one
setting at a time while holding the others at deployment.

P/R/F1 use the same greedy class-aware matcher as phase 1 (not COCOeval AP).
COCOeval mAP is also reported at each setting, as in phase 1.

This is a new labeled round. It does not replace published table numbers.
No stress tool is used.

Author: Arpan Bom
Date: 2026-12-01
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
import onnxruntime as ort
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

sys.path.insert(0, str(Path(__file__).resolve().parent))
# Reuse the phase 1 matcher and session helper (unmodified copy).
import cpu_accuracy as p1  # noqa: E402

from coco_paths import add_repo_src, D, ANN, coco_image, coco_ann, default_model, set_coco_dir
add_repo_src()
from edge_vision.detector import OnnxDetector  # noqa: E402

MODEL = p1.MODEL
D = p1.D
OUT_DIR = Path("results")
THREADS = 8

# Deployment baseline, then one change at a time. 0.25/0.45/100 is run first
# and is not repeated in the later groups.
SETTINGS = [
    {"name": "baseline_deployment", "conf": 0.25, "nms": 0.45, "max_det": 100,
     "changed": "none (exact phase 1 deployment settings)"},
    {"name": "conf_0.001", "conf": 0.001, "nms": 0.45, "max_det": 100,
     "changed": "conf"},
    {"name": "conf_0.1", "conf": 0.1, "nms": 0.45, "max_det": 100,
     "changed": "conf"},
    {"name": "conf_0.5", "conf": 0.5, "nms": 0.45, "max_det": 100,
     "changed": "conf"},
    {"name": "nms_0.3", "conf": 0.25, "nms": 0.3, "max_det": 100,
     "changed": "nms"},
    {"name": "nms_0.6", "conf": 0.25, "nms": 0.6, "max_det": 100,
     "changed": "nms"},
    {"name": "maxdet_300", "conf": 0.25, "nms": 0.45, "max_det": 300,
     "changed": "max_det"},
]


def now_local() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S %Z")


def run_one(coco: COCO, ids: list[int], cat_ids: list[int], setting: dict) -> dict:
    conf = setting["conf"]
    nms = setting["nms"]
    max_det = setting["max_det"]
    print(
        f"START {setting['name']} conf={conf} nms={nms} max_det={max_det} "
        f"threads={THREADS} {now_local()}",
        flush=True,
    )
    det = OnnxDetector(
        MODEL,
        (640, 640),
        conf,
        nms,
        ["CPUExecutionProvider"],
        max_det=max_det,
        session=p1.sess(THREADS),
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
    print(
        f"detect_pass_s={t1 - t0:.2f} detections={len(res)} setting={setting['name']}",
        flush=True,
    )

    E = COCOeval(coco, coco.loadRes(res), "bbox")
    E.params.imgIds = ids
    E.evaluate()
    E.accumulate()
    E.summarize()
    stats = [float(x) for x in E.stats]
    print(
        f"RESULT name={setting['name']} conf={conf} nms={nms} max_det={max_det}: "
        f"mAP50-95={stats[0]:.4f} mAP50={stats[1]:.4f} mAP75={stats[2]:.4f} "
        f"AR100={stats[8]:.4f} detections={len(res)}",
        flush=True,
    )

    prf: dict[str, dict] = {}
    for thr in (0.50, 0.75):
        prf[str(thr)] = p1.greedy_prf1(coco, ids, cat_ids, res, thr)
        r = prf[str(thr)]
        print(
            f"PRF1 name={setting['name']} iou={thr:.2f} "
            f"P={r['precision']:.4f} R={r['recall']:.4f} F1={r['f1']:.4f} "
            f"TP={r['tp']} FP={r['fp']} FN={r['fn']} "
            f"ignored_crowd={r['ignored_crowd']}",
            flush=True,
        )

    det_path = OUT_DIR / f"yolov8n_accuracy_{setting['name']}_detections.json"
    det_path.write_text(json.dumps(res), encoding="utf-8")
    rec = {
        "name": setting["name"],
        "changed": setting["changed"],
        "conf": conf,
        "nms": nms,
        "max_det": max_det,
        "threads": THREADS,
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
        "detections_path": str(det_path),
        "ended_local": now_local(),
    }
    print(f"END {setting['name']} {now_local()}", flush=True)
    return rec


def compare_baseline(rec: dict, phase1_path: Path) -> dict:
    """Exact numeric comparison against the phase 1 deployment JSON."""
    p1j = json.loads(phase1_path.read_text(encoding="utf-8"))
    checks = {}

    def same(a, b, key):
        checks[key] = {"phase1": a, "this_round": b, "match": a == b}

    same(p1j["conf"], rec["conf"], "conf")
    same(p1j["nms"], rec["nms"], "nms")
    same(p1j["max_det"], rec["max_det"], "max_det")
    same(p1j["threads"], rec["threads"], "threads")
    same(p1j["n_images"], rec["n_images"], "n_images")
    same(p1j["image_ids_first_last"], rec["image_ids_first_last"], "image_ids_first_last")
    same(p1j["detections"], rec["detections"], "detections")
    same(p1j["coco_stats"]["mAP50-95"], rec["coco_stats"]["mAP50-95"], "mAP50-95")
    same(p1j["coco_stats"]["mAP50"], rec["coco_stats"]["mAP50"], "mAP50")
    same(p1j["coco_stats"]["mAP75"], rec["coco_stats"]["mAP75"], "mAP75")
    same(p1j["coco_stats"]["AR100"], rec["coco_stats"]["AR100"], "AR100")
    for thr in ("0.5", "0.75"):
        for k in ("tp", "fp", "fn", "ignored_crowd", "precision", "recall", "f1"):
            same(
                p1j["prf1_greedy"][thr][k],
                rec["prf1_greedy"][thr][k],
                f"prf1_iou{thr}_{k}",
            )
    exact = all(v["match"] for v in checks.values())
    return {"exact_match": exact, "checks": checks}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="Defaults to the model used by cpu_accuracy")
    ap.add_argument("--coco-dir", default=None)
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--baseline-json", default=None, help="Optional prior accuracy JSON to compare against")
    args = ap.parse_args()
    set_coco_dir(args.coco_dir)
    global MODEL, OUT_DIR, baseline_json
    if args.model:
        MODEL = args.model
    OUT_DIR = Path(args.out_dir)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    baseline_json = Path(args.baseline_json) if args.baseline_json else None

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
    print(f"PHASE4 START {now_local()}", flush=True)
    coco = COCO(str(coco_ann()))
    ids = sorted(coco.getImgIds())[:500]
    cat_ids = sorted(coco.getCatIds())
    print(
        f"ACCURACY model=yolov8n.onnx threads={THREADS} "
        f"n_images={len(ids)} first_id={ids[0]} last_id={ids[-1]} "
        f"n_settings={len(SETTINGS)}",
        flush=True,
    )

    t_all0 = time.perf_counter()
    results = []
    for setting in SETTINGS:
        rec = run_one(coco, ids, cat_ids, setting)
        if setting["name"] == "baseline_deployment" and baseline_json is not None:
            rec["phase1_baseline_comparison"] = compare_baseline(rec, baseline_json)
            print(
                f"BASELINE_VS_PHASE1 exact_match="
                f"{rec['phase1_baseline_comparison']['exact_match']}",
                flush=True,
            )
        results.append(rec)

    t_all1 = time.perf_counter()
    payload = {
        "author": "Arpan Bom",
        "tag": "yolov8n_prf1_one_setting_at_a_time",
        "model": MODEL,
        "threads": THREADS,
        "spinning": "unset",
        "n_images": len(ids),
        "image_ids_first_last": [ids[0], ids[-1]],
        "settings": SETTINGS,
        "wall_s_all": t_all1 - t_all0,
        "results": results,
        "python": platform.python_version(),
        "onnxruntime": ort.__version__,
        "opencv": cv2.__version__,
        "ended_local": now_local(),
    }
    out = OUT_DIR / "yolov8n_prf1_one_setting.json"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"WROTE {out} wall_s_all={t_all1 - t_all0:.2f}", flush=True)
    print(f"PHASE4 END {now_local()}", flush=True)


if __name__ == "__main__":
    main()
