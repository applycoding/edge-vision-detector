"""Phase 12 (M1 to M3): Jetson Thor CPUExecutionProvider sweep with clocks locked, paper 01. Author: Arpan Bom. 2026-12-02.

New labeled round; replaces nothing. Same model, same 500 images, same OnnxDetector path and same timed loop as phase 9
(20 warmup + 1,000 timed frames, 500 sorted val2017 ids twice, perf_counter around det.detect, one-count-per-settle on
/proc/stat total CPU %, 10 s window, threshold 10 % for A, calibrated burner CPU % + 4 for B).
Differences from phase 9: intra_op threads 1..14 plus 0 (ORT default), clocks locked by the launcher (jetson_clocks)
before this process starts, and a separate logger (clock_power_logger.py) records tegrastats at 100 ms, sysfs CPU/GPU/EMC
current frequency at 100 ms and VIN power. This driver stamps epoch start/end of every timed loop. For every count it also
records how many OS threads the process gained when the session was created (what ORT actually used).
Conditions A (no load) and B (one single-thread burner). 3 repeats per condition; order of the 15 thread settings is an
independent shuffle per (condition, repeat) from random.Random(seed): draws 1-3 for A, 4-6 for B.
No setting is changed by this process."""
from __future__ import annotations
import argparse, json, os, platform, random, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src")); sys.path.insert(0, str(HERE))
import cv2, numpy as np
import onnxruntime as ort
import phase9_thor_driver as base
import p12common as C
from edge_vision.detector import OnnxDetector

log = base.log


def run_count(model, threads, frames, warmup, timed):
    so = ort.SessionOptions(); so.intra_op_num_threads = threads; so.inter_op_num_threads = 1
    n0 = C.os_threads(); c0 = C.thread_comms()
    sess = ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])
    n1 = C.os_threads(); c1 = C.thread_comms()
    det = OnnxDetector(model, (640, 640), 0.25, 0.45, ["CPUExecutionProvider"], max_det=100, session=sess)
    r = C.timed_loop(det, frames, warmup, timed)
    n2 = C.os_threads()
    newc = {k: c1.get(k, 0) - c0.get(k, 0) for k in c1 if c1.get(k, 0) != c0.get(k, 0)}
    r.update({"threads": threads, "intra_op_option": so.intra_op_num_threads, "inter_op": 1, "spinning": "unset",
              "providers": list(det.providers), "os_threads_before_session": n0, "os_threads_after_session": n1,
              "os_threads_after_loop": n2, "os_threads_gained_by_session": n1 - n0, "new_thread_comms": newc})
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", default="20261202t")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--threads", default="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14")
    ap.add_argument("--thr-a", type=float, default=10.0)
    ap.add_argument("--window-s", type=float, default=10.0)
    ap.add_argument("--max-wait-s", type=float, default=300.0)
    ap.add_argument("--burner-calib-s", type=float, default=30.0)
    ap.add_argument("--deadline-s", type=float, default=21600.0)
    ap.add_argument("--conditions", default="A,B")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    base.LOG = str(out.with_suffix(".log"))
    t_start = time.monotonic()
    tlist = [int(x) for x in a.threads.split(",")]
    rng = random.Random(a.seed)
    orders = []
    for _ in range(2 * a.repeats):
        o = list(tlist); rng.shuffle(o); orders.append(o)
    model = str(HERE / "yolov8n.onnx")
    meta = json.loads((HERE / "image_ids_500.json").read_text())
    images = [cv2.imread(str(HERE / "images" / f)) for f in meta["files"]]
    assert len(images) == 500 and all(i is not None for i in images)
    frames = images[:20] + images + images
    try: nice = os.getpriority(os.PRIO_PROCESS, 0)
    except OSError: nice = None
    logger = C.start_logger(HERE, out.parent / (out.stem + "_clockpower.tsv"))
    payload = {"tag": "phase12_thor_locked_cpu", "author": "Arpan Bom", "seed": a.seed, "threads_list": tlist,
               "orders": {"A": orders[:a.repeats], "B": orders[a.repeats:]},
               "python": platform.python_version(), "onnxruntime": ort.__version__, "opencv": cv2.__version__,
               "numpy": np.__version__, "platform": platform.platform(), "machine": platform.machine(),
               "cpu_model": base.cpu_model(), "cpu_count": os.cpu_count(), "pid": os.getpid(),
               "started_local": time.strftime("%Y-%m-%d %H:%M:%S"), "started_epoch": time.time(), "niceness": nice,
               "image_rule": "warmup: first 20 of 500 sorted val2017 ids; timed: those 500 ids in order, twice (1000 frames)",
               "settle": {"window_s": a.window_s, "max_wait_s": a.max_wait_s, "thr_A": a.thr_a, "source": "/proc/stat"},
               "conditions": {}, "runs": [], "stopped_reason": None}
    def flush(): out.write_text(json.dumps(payload), encoding="utf-8")
    log(f"START pid={os.getpid()} ort={ort.__version__} orders={payload['orders']}")
    burner = None
    try:
        for cond in a.conditions.split(","):
            cinfo = {"condition": cond}
            if cond == "A":
                thr = a.thr_a; cinfo["baseline_cpu_pct_30s"] = base.measure_cpu(30.0)
                log(f"COND A baseline cpu%={cinfo['baseline_cpu_pct_30s']}")
            else:
                cinfo["pre_burner_cpu_pct_30s"] = base.measure_cpu(30.0)
                cmd = [sys.executable, str(HERE / "burner.py"), "20000"]
                burner = subprocess.Popen(cmd, stdin=subprocess.DEVNULL)
                cinfo["burner_pid"] = burner.pid; cinfo["burner_start_epoch"] = time.time()
                time.sleep(5.0)
                cinfo["burner_calib_cpu_pct"] = base.measure_cpu(a.burner_calib_s)
                thr = cinfo["burner_calib_cpu_pct"] + 4.0
                log(f"COND B burner pid={burner.pid} calib={cinfo['burner_calib_cpu_pct']} thr={thr}")
            cinfo["threshold_pct"] = thr; payload["conditions"][cond] = cinfo; flush()
            for rep, order in enumerate(payload["orders"][cond], start=1):
                for pos, th in enumerate(order, start=1):
                    if time.monotonic() - t_start > a.deadline_s:
                        payload["stopped_reason"] = f"deadline at {cond} rep{rep} pos{pos}"; raise StopIteration
                    if burner is not None and burner.poll() is not None:
                        payload["stopped_reason"] = "burner died"; raise StopIteration
                    label = f"{cond}_rep{rep}_pos{pos}_t{th}"
                    before = base.top_procs()
                    w = base.settle(thr, a.window_s, a.max_wait_s, label)
                    start_local = time.strftime("%Y-%m-%d %H:%M:%S")
                    r = run_count(model, th, frames, 20, 1000)
                    after3 = base.measure_cpu(3.0); after = base.top_procs()
                    r.update({"condition": cond, "repeat": rep, "position": pos, "order": order, "start_local": start_local,
                              "settle": w, "procs_before": before, "cpu_pct_3s_after": after3, "procs_after": after,
                              "burner_alive": None if burner is None else burner.poll() is None})
                    payload["runs"].append(r); flush()
                    log(f"RESULT {label} mean={r['total_mean_ms']:.2f} p50={r['total_p50_ms']:.2f} p95={r['total_p95_ms']:.2f} p99={r['total_p99_ms']:.2f} max={r['total_max_ms']:.2f} fps={r['fps_1_over_mean']:.2f} gained_thr={r['os_threads_gained_by_session']} settle_avg={w['final_avg_cpu_pct_10s']}")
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
