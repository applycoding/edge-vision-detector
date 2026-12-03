"""Phase 10: Jetson Thor energy per frame, paper 01. Author: Arpan Bom. Date: 2026-12-02.

New labeled round; replaces nothing. Reuses (as copies) the phase 9 CPU driver helpers and the phase 9
TensorRT shim, the same model file, the same 500 images, and the same timing path:
20 warmup frames, then 1,000 timed frames (500 sorted val2017 ids twice), perf_counter around det.detect,
one-count-per-settle on /proc/stat total CPU % (10 s window, threshold 10%, max wait 300 s).
Configurations: CPU EP at 8 intra-op threads (inter-op 1), TensorRT FP16 engine, TensorRT FP32 engine
(existing engines, read only; never rebuilt). No burner. 3 repeats; order of the three configurations is an
independent shuffle per repeat from random.Random(seed). Idle baseline windows before and after the counts.

A separate power_logger.py process samples board power (tegrastats rails and the VIN power sensor) with
epoch timestamps. This driver stamps the epoch start and end of every timed loop and idle window so power
can be joined to counts offline. No power-mode, clock, or other system setting is changed. The logger is
stopped when the run ends.
"""
from __future__ import annotations
import argparse, json, os, platform, random, signal, statistics as st, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src")); sys.path.insert(0, str(HERE))
import numpy as np, cv2
import onnxruntime as ort
import phase9_thor_driver as base
import phase9_thor_trt_driver as trtmod
from edge_vision.detector import OnnxDetector

log = base.log


def read1(p):
    try:
        return Path(p).read_text().strip()
    except Exception:
        return None


def hw_snapshot():
    snap = {}
    try:
        snap["nvpmodel_q"] = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True, timeout=15).stdout.strip().replace("\n", " | ")
    except Exception as e:
        snap["nvpmodel_q"] = f"err {e}"
    cpus = sorted(Path("/sys/devices/system/cpu").glob("cpu[0-9]*"))
    snap["cpu_governors"] = sorted({read1(c / "cpufreq/scaling_governor") for c in cpus} - {None})
    snap["cpu_cur_khz"] = [read1(c / "cpufreq/scaling_cur_freq") for c in cpus]
    snap["cpu_min_khz"] = sorted({read1(c / "cpufreq/scaling_min_freq") for c in cpus} - {None})
    snap["cpu_max_khz"] = sorted({read1(c / "cpufreq/scaling_max_freq") for c in cpus} - {None})
    snap["gpu_devfreq"] = {}
    for d in Path("/sys/class/devfreq").glob("*"):
        snap["gpu_devfreq"][d.name] = {k: read1(d / k) for k in ("cur_freq", "min_freq", "max_freq", "governor")}
    snap["gpu_snapshot"] = trtmod.gpu_snapshot()
    return snap


def timed_loop(det, frames, warmup, timed):
    for f in frames[:warmup]:
        det.detect(f)
    s0 = base.sys_times(); ep0 = time.time(); w0 = time.perf_counter()
    pre, inf, post, tot = [], [], [], []
    for f in frames[warmup:warmup + timed]:
        t0 = time.perf_counter(); _, t = det.detect(f); t1 = time.perf_counter()
        pre.append(t.preprocess_s * 1e3); inf.append(t.inference_s * 1e3)
        post.append(t.postprocess_s * 1e3); tot.append((t1 - t0) * 1e3)
    w1 = time.perf_counter(); ep1 = time.time(); s1 = base.sys_times()
    q = lambda v, p: float(np.percentile(v, p))
    return {"n": len(tot), "warmup": warmup, "wall_s_timed": w1 - w0, "epoch_start": ep0, "epoch_end": ep1,
            "total_cpu_pct_during_timed": base.cpu_pct(s0, s1),
            "total_mean_ms": float(st.mean(tot)), "total_p50_ms": q(tot, 50), "total_p95_ms": q(tot, 95),
            "total_p99_ms": q(tot, 99), "total_max_ms": float(max(tot)),
            "fps_1_over_mean": 1000.0 / float(st.mean(tot)),
            "infer_p50_ms": q(inf, 50), "infer_p99_ms": q(inf, 99),
            "total_ms": tot, "pre_ms": pre, "infer_ms": inf, "post_ms": post}


def idle_window(seconds, label):
    log(f"IDLE {label} start {seconds}s")
    ep0 = time.time(); c0 = base.sys_times()
    time.sleep(seconds)
    ep1 = time.time(); c1 = base.sys_times()
    rec = {"label": label, "epoch_start": ep0, "epoch_end": ep1, "seconds": ep1 - ep0, "cpu_pct": base.cpu_pct(c0, c1)}
    log(f"IDLE {label} done cpu%={rec['cpu_pct']}")
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", default="20261202e")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--idle-s", type=float, default=60.0)
    ap.add_argument("--thr-a", type=float, default=10.0)
    ap.add_argument("--window-s", type=float, default=10.0)
    ap.add_argument("--max-wait-s", type=float, default=300.0)
    ap.add_argument("--deadline-s", type=float, default=3600.0)
    ap.add_argument("--tg-ms", type=int, default=100)
    ap.add_argument("--hw-ms", type=int, default=25)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    base.LOG = str(out.with_suffix(".log"))
    powcsv = out.with_name(out.stem + "_power.tsv")
    t_start = time.monotonic()
    model = str(HERE / "yolov8n.onnx")
    meta = json.loads((HERE / "image_ids_500.json").read_text())
    images = [cv2.imread(str(HERE / "images" / f)) for f in meta["files"]]
    assert len(images) == 500 and all(i is not None for i in images)
    frames = images[:20] + images + images
    rng = random.Random(a.seed)
    configs = ["cpu8", "trt_fp16", "trt_fp32"]
    payload = {"tag": "phase10_thor_energy", "author": "Arpan Bom", "seed": a.seed, "python": platform.python_version(),
               "onnxruntime": ort.__version__, "tensorrt": trtmod.trt.__version__, "numpy": np.__version__,
               "opencv": cv2.__version__, "machine": platform.machine(), "platform": platform.platform(),
               "cpu_model": base.cpu_model(), "cpu_count": os.cpu_count(),
               "started_local": time.strftime("%Y-%m-%d %H:%M:%S"), "started_epoch": time.time(),
               "cpu_threads": a.threads, "configs": configs, "sampling": {"tegrastats_interval_ms": a.tg_ms, "hwmon_interval_ms": a.hw_ms},
               "hw_before": hw_snapshot(), "image_rule": "warmup first 20 of 500 sorted val2017 ids; timed those 500 ids in order, twice (1000 frames)",
               "engines": {}, "idle": [], "runs": [], "stopped_reason": None,
               "note": "no burner; other board services keep running, so idle includes them"}
    def flush(): out.write_text(json.dumps(payload))
    sessions = {}
    for p in ("fp16", "fp32"):
        ep = HERE / f"yolov8n_{p}.engine"
        if not ep.exists():
            raise SystemExit(f"engine missing, refusing to build: {ep.name}")
        t0 = time.perf_counter()
        s = trtmod.TrtSession(model, str(ep), p == "fp16")
        assert s.build_s is None
        payload["engines"][p] = {"load_s": time.perf_counter() - t0, "engine_bytes": ep.stat().st_size}
        sessions[p] = OnnxDetector(model, (640, 640), 0.25, 0.45, [], max_det=100, session=s)
        log(f"ENGINE {p} loaded bytes={ep.stat().st_size}")
    flush()
    logger = subprocess.Popen([sys.executable, str(HERE / "power_logger.py"), "--out", str(powcsv),
                               "--tg-ms", str(a.tg_ms), "--hw-ms", str(a.hw_ms)])
    payload["logger_pid"] = logger.pid
    try:
        time.sleep(4.0)
        payload["procs_before"] = base.top_procs()
        payload["idle"].append(idle_window(a.idle_s, "idle_pre")); flush()
        base_cpu = base.measure_cpu(10.0)
        thr = a.thr_a
        payload["threshold_pct"] = thr; payload["baseline_cpu_pct_10s"] = base_cpu
        orders = []
        for _ in range(a.repeats):
            o = list(configs); rng.shuffle(o); orders.append(o)
        payload["orders"] = orders
        log(f"START seed={a.seed} orders={orders} thr={thr}")
        for rep, order in enumerate(orders, start=1):
            for pos, cfg in enumerate(order, start=1):
                if time.monotonic() - t_start > a.deadline_s:
                    payload["stopped_reason"] = f"deadline at rep{rep} pos{pos}"; raise StopIteration
                label = f"rep{rep}_pos{pos}_{cfg}"
                w = base.settle(thr, a.window_s, a.max_wait_s, label)
                gs0 = trtmod.gpu_snapshot()
                start_local = time.strftime("%Y-%m-%d %H:%M:%S")
                if cfg == "cpu8":
                    so = ort.SessionOptions(); so.intra_op_num_threads = a.threads; so.inter_op_num_threads = 1
                    sess = ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])
                    det = OnnxDetector(model, (640, 640), 0.25, 0.45, ["CPUExecutionProvider"], max_det=100, session=sess)
                else:
                    det = sessions[cfg.split("_")[1]]
                r = timed_loop(det, frames, 20, 1000)
                gs1 = trtmod.gpu_snapshot()
                after3 = base.measure_cpu(3.0)
                r.update({"repeat": rep, "position": pos, "config": cfg, "order": order, "start_local": start_local,
                          "settle": w, "cpu_pct_3s_after": after3, "gpu_before": gs0, "gpu_after": gs1})
                payload["runs"].append(r); flush()
                log(f"RESULT {label} mean={r['total_mean_ms']:.2f} p50={r['total_p50_ms']:.2f} p99={r['total_p99_ms']:.2f} max={r['total_max_ms']:.2f} fps={r['fps_1_over_mean']:.2f} wall_s={r['wall_s_timed']:.2f}")
        time.sleep(5.0)
        payload["idle"].append(idle_window(a.idle_s, "idle_post")); flush()
        payload["procs_after"] = base.top_procs()
        payload["stopped_reason"] = "completed"
    except StopIteration:
        pass
    except Exception as e:
        payload["stopped_reason"] = f"error {type(e).__name__}: {e}"; log(payload["stopped_reason"])
    finally:
        try:
            logger.send_signal(signal.SIGTERM); logger.wait(timeout=15)
        except Exception:
            try: logger.kill()
            except Exception: pass
        payload["logger_returncode"] = logger.returncode
        payload["hw_after"] = hw_snapshot()
        payload["finished_local"] = time.strftime("%Y-%m-%d %H:%M:%S"); payload["finished_epoch"] = time.time()
        flush()
        log(f"DONE {payload['stopped_reason']} runs={len(payload['runs'])} logger_rc={logger.returncode}")


if __name__ == "__main__":
    main()
