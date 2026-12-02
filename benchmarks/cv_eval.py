"""Accuracy at two COCO operating points, then a 1/2/4/8-thread latency sweep (run A).

This is the first case-study script in the paper (Section 4 and Sections 5.2-5.5).
It uses the repository detector, inter-op threads = 1, and CPUExecutionProvider only.
COCO val2017 images and YOLOv8n weights are not in this repository.
"""
from __future__ import annotations

import argparse
import os
import platform
import statistics as st
import time

import cv2
import numpy as np
import onnxruntime as ort
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from coco_paths import add_repo_src, coco_ann, coco_image, default_model, set_coco_dir

add_repo_src()
from edge_vision.detector import OnnxDetector  # noqa: E402


def make_session(model: str, threads: int):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    return ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(default_model()))
    ap.add_argument("--coco-dir", default=None)
    ap.add_argument("--n-images", type=int, default=500)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--timed", type=int, default=200)
    args = ap.parse_args()
    set_coco_dir(args.coco_dir)
    model = args.model
    if not os.path.isfile(model):
        raise SystemExit(f"model not found: {model}. Obtain a YOLOv8n ONNX export; weights are not in this repository.")

    coco = COCO(str(coco_ann()))
    ids = sorted(coco.getImgIds())[: args.n_images]
    cat_ids = sorted(coco.getCatIds())
    print(
        "python", platform.python_version(),
        "onnxruntime", ort.__version__,
        "opencv", cv2.__version__,
        "cpus", os.cpu_count(),
    )

    for conf in (0.001, 0.25):
        nms = 0.45 if conf >= 0.25 else 0.7
        max_det = 100 if conf >= 0.25 else 300
        det = OnnxDetector(
            model, (640, 640), conf, nms, ["CPUExecutionProvider"],
            max_det=max_det, session=make_session(model, 8),
        )
        res = []
        for i in ids:
            info = coco.loadImgs(i)[0]
            img = cv2.imread(str(coco_image(info["file_name"])))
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
        ev = COCOeval(coco, coco.loadRes(res), "bbox")
        ev.params.imgIds = ids
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
        print(
            f"RESULT conf={conf}: mAP50-95={ev.stats[0]:.4f} "
            f"mAP50={ev.stats[1]:.4f} mAP75={ev.stats[2]:.4f} "
            f"AR100={ev.stats[8]:.4f} detections={len(res)}"
        )

    frames = []
    use_ids = ids[: args.warmup + args.timed]
    for i in use_ids:
        info = coco.loadImgs(i)[0]
        im = cv2.imread(str(coco_image(info["file_name"])))
        if im is None:
            raise SystemExit(f"failed to read {info['file_name']}")
        frames.append(im)
    warmup, timed = frames[: args.warmup], frames[args.warmup :]

    def pct(v, p):
        return float(np.percentile(v, p))

    for th in (1, 2, 4, 8):
        det = OnnxDetector(
            model, (640, 640), 0.25, 0.45, ["CPUExecutionProvider"],
            session=make_session(model, th),
        )
        for f in warmup:
            det.detect(f)
        pre, inf, post, tot = [], [], [], []
        for f in timed:
            t0 = time.perf_counter()
            _, t = det.detect(f)
            t1 = time.perf_counter()
            pre.append(t.preprocess_s * 1e3)
            inf.append(t.inference_s * 1e3)
            post.append(t.postprocess_s * 1e3)
            tot.append((t1 - t0) * 1e3)
        print(
            f"RESULT threads={th}: n={len(tot)} total mean={st.mean(tot):.2f} "
            f"p50={pct(tot,50):.2f} p95={pct(tot,95):.2f} p99={pct(tot,99):.2f} "
            f"max={max(tot):.2f} ms | infer p50={pct(inf,50):.2f} p99={pct(inf,99):.2f} "
            f"| pre p50={pct(pre,50):.2f} | post p50={pct(post,50):.2f} "
            f"p99={pct(post,99):.2f} | FPS(1/mean)={1000/st.mean(tot):.1f}"
        )


if __name__ == "__main__":
    main()
