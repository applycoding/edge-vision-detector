"""Phase 12 (M5 and M1): Jetson Thor TensorRT FP16/FP32 with clocks locked and balanced precision order, paper 01.
Author: Arpan Bom. Date: 2026-12-02. New labeled round; replaces nothing.
Same shim session (phase 9 TrtSession, existing engines loaded read only, never rebuilt), same OnnxDetector path, same
image rule and timed loop. Conditions A (no load) and B (one single-thread burner), 3 repeats each.
Precision order is ALTERNATED, not shuffled: the first precision of A repeat 1 is drawn from random.Random(seed); it then
alternates every repeat (p, q, p); condition B starts with the other precision (q, p, q). Across the 6 repeats each precision
runs first three times. Counts run back to back within a repeat, with a settle before each.
A separate clock_power_logger.py process records tegrastats (100 ms), sysfs CPU/GPU/EMC frequency (100 ms) and VIN power."""
from __future__ import annotations
import argparse, json, os, platform, random, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src")); sys.path.insert(0, str(HERE))
import cv2, numpy as np, tensorrt as trt
import phase9_thor_driver as base
import phase9_thor_trt_driver as trtmod
import p12common as C
from edge_vision.detector import OnnxDetector

log = base.log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", default="20261202t")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--thr-a", type=float, default=10.0)
    ap.add_argument("--window-s", type=float, default=10.0)
    ap.add_argument("--max-wait-s", type=float, default=300.0)
    ap.add_argument("--burner-calib-s", type=float, default=30.0)
    ap.add_argument("--deadline-s", type=float, default=7200.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    base.LOG = str(out.with_suffix(".log"))
    t_start = time.monotonic()
    model = str(HERE / "yolov8n.onnx")
    meta = json.loads((HERE / "image_ids_500.json").read_text())
    images = [cv2.imread(str(HERE / "images" / f)) for f in meta["files"]]
    assert len(images) == 500 and all(i is not None for i in images)
    frames = images[:20] + images + images
    rng = random.Random(a.seed)
    first = rng.choice(["fp16", "fp32"]); other = "fp32" if first == "fp16" else "fp16"
    def alt(start, n):
        seq = []
        for r in range(n):
            s = start if r % 2 == 0 else (other if start == first else first)
            t = "fp32" if s == "fp16" else "fp16"
            seq.append([s, t])
        return seq
    orders = {"A": alt(first, a.repeats), "B": alt(other, a.repeats)}
    for p in ("fp16", "fp32"):
        if not (HERE / f"yolov8n_{p}.engine").exists():
            raise SystemExit(f"engine for {p} missing; this round never builds engines")
    logger = C.start_logger(HERE, out.parent / (out.stem + "_clockpower.tsv"))
    payload = {"tag": "phase12_thor_locked_tensorrt", "author": "Arpan Bom", "seed": a.seed, "orders": orders,
               "order_rule": "alternating precision order by repeat; B starts with the precision A did not start with",
               "tensorrt": trt.__version__, "python": platform.python_version(), "numpy": np.__version__,
               "opencv": cv2.__version__, "machine": platform.machine(), "platform": platform.platform(),
               "cpu_count": os.cpu_count(), "started_local": time.strftime("%Y-%m-%d %H:%M:%S"), "started_epoch": time.time(),
               "image_rule": "warmup first 20 of 500 sorted val2017 ids; timed those 500 ids in order, twice (1000 frames)",
               "engines": {}, "conditions": {}, "runs": [], "stopped_reason": None}
    def flush(): out.write_text(json.dumps(payload))
    sessions = {}
    for p in ("fp16", "fp32"):
        t0 = time.perf_counter(); ep = HERE / f"yolov8n_{p}.engine"
        s = trtmod.TrtSession(model, str(ep), p == "fp16")
        payload["engines"][p] = {"build_s": s.build_s, "load_s": time.perf_counter() - t0, "engine_bytes": ep.stat().st_size}
        sessions[p] = OnnxDetector(model, (640, 640), 0.25, 0.45, [], max_det=100, session=s)
        log(f"ENGINE {p} loaded (build_s={s.build_s})")
    flush()
    burner = None
    try:
        for cond in ("A", "B"):
            cinfo = {"condition": cond}
            if cond == "A":
                thr = a.thr_a; cinfo["baseline_cpu_pct_30s"] = base.measure_cpu(30.0)
            else:
                cinfo["pre_burner_cpu_pct_30s"] = base.measure_cpu(30.0)
                burner = subprocess.Popen([sys.executable, str(HERE / "burner.py"), "7200"], stdin=subprocess.DEVNULL)
                cinfo["burner_pid"] = burner.pid; cinfo["burner_start_epoch"] = time.time(); time.sleep(5.0)
                cinfo["burner_calib_cpu_pct"] = base.measure_cpu(a.burner_calib_s)
                thr = cinfo["burner_calib_cpu_pct"] + 4.0
            cinfo["threshold_pct"] = thr; payload["conditions"][cond] = cinfo; flush(); log(f"COND {cond} thr={thr}")
            for rep, order in enumerate(orders[cond], start=1):
                for pos, p in enumerate(order, start=1):
                    if time.monotonic() - t_start > a.deadline_s:
                        payload["stopped_reason"] = f"deadline at {cond} rep{rep}"; raise StopIteration
                    if burner is not None and burner.poll() is not None:
                        payload["stopped_reason"] = "burner died"; raise StopIteration
                    label = f"{cond}_rep{rep}_pos{pos}_{p}"
                    before = base.top_procs()
                    w = base.settle(thr, a.window_s, a.max_wait_s, label)
                    start_local = time.strftime("%Y-%m-%d %H:%M:%S")
                    r = C.timed_loop(sessions[p], frames, 20, 1000)
                    after3 = base.measure_cpu(3.0); after = base.top_procs()
                    r.update({"condition": cond, "repeat": rep, "position": pos, "precision": p, "order": order,
                              "start_local": start_local, "settle": w, "procs_before": before, "procs_after": after,
                              "cpu_pct_3s_after": after3, "burner_alive": None if burner is None else burner.poll() is None})
                    payload["runs"].append(r); flush()
                    log(f"RESULT {label} mean={r['total_mean_ms']:.2f} p50={r['total_p50_ms']:.2f} p95={r['total_p95_ms']:.2f} p99={r['total_p99_ms']:.2f} max={r['total_max_ms']:.2f} fps={r['fps_1_over_mean']:.2f} infer_p50={r['infer_p50_ms']:.2f}")
            if burner is not None:
                burner.kill(); burner.wait(timeout=30)
                cinfo["burner_returncode"] = burner.returncode; cinfo["burner_stop_epoch"] = time.time(); burner = None
                log("BURNER stopped")
        payload["stopped_reason"] = "completed"
    except StopIteration:
        pass
    except Exception as e:
        payload["stopped_reason"] = f"error {type(e).__name__}: {e}"; log(payload["stopped_reason"])
    finally:
        if burner is not None:
            burner.kill()
            try: burner.wait(timeout=30)
            except Exception: pass
            log("BURNER killed in finally")
        payload["logger_returncode"] = C.stop_logger(logger)
        payload["finished_local"] = time.strftime("%Y-%m-%d %H:%M:%S"); payload["finished_epoch"] = time.time(); flush()
        log(f"DONE {payload['stopped_reason']} runs={len(payload['runs'])}")


if __name__ == "__main__":
    main()
