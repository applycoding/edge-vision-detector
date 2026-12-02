"""Phase 7 second-machine latency round (Windows), the paper.

Mirror of the phase 6 / original harness timing path on a Windows 11 PC:
YOLOv8n ONNX, CPUExecutionProvider, intra_op 1..8, inter_op=1, spinning
unset (ORT default), OnnxDetector(640x640, conf 0.25, nms 0.45, max_det 100),
perf_counter around det.detect. Frames: first 220 of the 500 sorted val2017
ids (20 warmup, 200 timed), same as the original harness.

Condition A: idle (no burner). Condition B: one single-thread Python burner.
3 repeats each; orders from random.Random(seed): draws 1-3 for A, 4-6 for B.
Settle before EVERY count: wait until the 10 s average total CPU % (from
GetSystemTimes) is below the condition threshold; max wait 300 s; if not
reached, the count still runs and is flagged settle_ok=false.
Top processes by CPU (2 s delta of Get-Process CPU seconds) and total CPU % are
logged before and after every count. No affinity, priority or power setting
is changed.

Author: Arpan Bom. Date: 2026-12-01. New labeled round; does not replace any
published number.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import random
import statistics as st
import subprocess
import sys
import time
from ctypes import wintypes
from pathlib import Path

HERE = Path(__file__).resolve().parent
from coco_paths import add_repo_src, default_model, set_coco_dir, coco_dir, coco_ann, coco_image
add_repo_src()
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
from edge_vision.detector import OnnxDetector  # noqa: E402

LOG = None


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    if LOG is not None:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")


class FILETIME(ctypes.Structure):
    _fields_ = [("lo", wintypes.DWORD), ("hi", wintypes.DWORD)]


def sys_times():
    idle, kern, user = FILETIME(), FILETIME(), FILETIME()
    ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user))
    v = lambda f: (f.hi << 32) | f.lo
    return v(idle), v(kern), v(user)  # kernel includes idle


def cpu_pct(a, b):
    di, dk, du = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    tot = dk + du
    return None if tot <= 0 else 100.0 * (tot - di) / tot


PS_TOP = r"""
$a=@{}; Get-Process | % { if($_.CPU -ne $null){ $a[$_.Id]=$_.CPU } }
Start-Sleep -Milliseconds 2000
$n=[Environment]::ProcessorCount
$r=@(); Get-Process | % { if($_.CPU -ne $null -and $a.ContainsKey($_.Id)){ $d=$_.CPU-$a[$_.Id]; $r+= [pscustomobject]@{name=$_.ProcessName;id=$_.Id;cpu_s_2s=[math]::Round($d,3);pct_machine=[math]::Round(100*$d/2/$n,2)} } }
$r | Sort-Object cpu_s_2s -Descending | Select-Object -First 10 | ConvertTo-Json -Compress
"""


def top_procs():
    t0 = sys_times()
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", PS_TOP], capture_output=True,
                             text=True, timeout=60, creationflags=0x08000000).stdout.strip()
        procs = json.loads(out) if out else []
        if isinstance(procs, dict):
            procs = [procs]
    except Exception as e:  # record, do not fail the run
        procs = [{"error": f"{type(e).__name__}: {e}"}]
    t1 = sys_times()
    return {"t_local": time.strftime("%Y-%m-%d %H:%M:%S"), "total_cpu_pct_over_snapshot": cpu_pct(t0, t1),
            "top10": procs}


def settle(threshold: float, window_s: float, max_wait_s: float, label: str):
    t0 = time.monotonic()
    hist = [(time.monotonic(), sys_times())]
    samples = []
    ok = False
    while True:
        time.sleep(1.0)
        now = time.monotonic()
        hist.append((now, sys_times()))
        while len(hist) > 2 and now - hist[1][0] >= window_s:
            hist.pop(0)
        span = now - hist[0][0]
        avg = cpu_pct(hist[0][1], hist[-1][1])
        if span >= window_s - 0.05:
            samples.append({"elapsed_s": round(now - t0, 2), "avg_cpu_pct_10s": avg})
            if avg is not None and avg < threshold:
                ok = True
                break
        if now - t0 >= max_wait_s:
            break
    rec = {"label": label, "ok": ok, "threshold_pct": threshold, "window_s": window_s,
           "wait_s": time.monotonic() - t0, "final_avg_cpu_pct_10s": samples[-1]["avg_cpu_pct_10s"] if samples else None,
           "n_samples": len(samples), "samples": samples}
    log(f"SETTLE {label} ok={ok} wait_s={rec['wait_s']:.1f} final_avg10={rec['final_avg_cpu_pct_10s']} thr={threshold}")
    return rec


def measure_cpu(seconds: float):
    a = sys_times(); time.sleep(seconds); b = sys_times()
    return cpu_pct(a, b)


def run_count(model, threads, frames, warmup, timed):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])
    det = OnnxDetector(model, (640, 640), 0.25, 0.45, ["CPUExecutionProvider"], max_det=100, session=sess)
    for f in frames[:warmup]:
        det.detect(f)
    s0 = sys_times(); w0 = time.perf_counter()
    pre, inf, post, tot = [], [], [], []
    for f in frames[warmup:warmup + timed]:
        t0 = time.perf_counter()
        _, t = det.detect(f)
        t1 = time.perf_counter()
        pre.append(t.preprocess_s * 1e3); inf.append(t.inference_s * 1e3)
        post.append(t.postprocess_s * 1e3); tot.append((t1 - t0) * 1e3)
    w1 = time.perf_counter(); s1 = sys_times()
    q = lambda v, p: float(np.percentile(v, p))
    return {"threads": threads, "inter_op": 1, "spinning": "unset", "providers": list(det.providers),
            "n": len(tot), "warmup": warmup, "wall_s_timed": w1 - w0,
            "total_cpu_pct_during_timed": cpu_pct(s0, s1),
            "total_mean_ms": float(st.mean(tot)), "total_p50_ms": q(tot, 50), "total_p95_ms": q(tot, 95),
            "total_p99_ms": q(tot, 99), "total_max_ms": float(max(tot)),
            "fps_1_over_mean": 1000.0 / float(st.mean(tot)),
            "infer_p50_ms": q(inf, 50), "infer_p99_ms": q(inf, 99),
            "total_ms": tot, "pre_ms": pre, "infer_ms": inf, "post_ms": post}


def main():
    global LOG
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", default="20261201e")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--timed", type=int, default=200)
    ap.add_argument("--thr-a", type=float, default=10.0)
    ap.add_argument("--thr-b", type=float, default=None, help="if unset: calibrated burner CPU% + 4")
    ap.add_argument("--window-s", type=float, default=10.0)
    ap.add_argument("--max-wait-s", type=float, default=300.0)
    ap.add_argument("--burner-calib-s", type=float, default=30.0)
    ap.add_argument("--deadline-s", type=float, default=7200.0)
    ap.add_argument("--conditions", default="A,B")
    ap.add_argument("--out", default=str(HERE / "results" / "phase7_results.json"))
    ap.add_argument("--priority", default="unchanged", choices=["unchanged", "high"],
                    help="high: SetPriorityClass(HIGH_PRIORITY_CLASS) on this process only (corrected round)")
    ap.add_argument("--model", default=str(default_model()), help="Path to yolov8n.onnx (not shipped)")
    ap.add_argument("--coco-dir", default=None, help="Local COCO val2017 tree (or set COCO_DIR)")
    args = ap.parse_args()
    set_coco_dir(args.coco_dir)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    LOG = str(out.with_suffix(".log"))
    t_start = time.monotonic()
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.GetPriorityClass.argtypes = [wintypes.HANDLE]
    k32.GetPriorityClass.restype = wintypes.DWORD
    k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    prio_before = hex(k32.GetPriorityClass(k32.GetCurrentProcess()))
    set_ok = None
    if args.priority == "high":
        set_ok = bool(k32.SetPriorityClass(k32.GetCurrentProcess(), 0x80))
    prio_after = hex(k32.GetPriorityClass(k32.GetCurrentProcess()))
    sid = wintypes.DWORD(); k32.ProcessIdToSessionId(os.getpid(), ctypes.byref(sid))
    rng = random.Random(args.seed)
    orders = []
    for _ in range(2 * args.repeats):
        o = list(range(1, 9)); rng.shuffle(o); orders.append(o)
    model = str(args.model)
    data = json.loads(Path(coco_ann()).read_text(encoding="utf-8"))
    id_to_file = {int(im["id"]): im["file_name"] for im in data["images"]}
    ids500 = sorted(id_to_file)[:500]
    files500 = [id_to_file[i] for i in ids500]
    meta = {"ids": ids500, "files": files500}
    use = meta["files"][: args.warmup + args.timed]
    frames = [cv2.imread(str(coco_image(f))) for f in use]
    if any(f is None for f in frames):
        raise SystemExit("image read failed")
    payload = {"tag": "phase7_second_machine_windows", "author": "Arpan Bom", "seed": args.seed,
               "orders": {"A": orders[: args.repeats], "B": orders[args.repeats:]},
               "python": platform.python_version(), "python_exe": sys.executable,
               "onnxruntime": ort.__version__, "ort_providers_available": ort.get_available_providers(),
               "opencv": cv2.__version__, "numpy": np.__version__, "platform": platform.platform(),
               "processor_env": os.environ.get("PROCESSOR_IDENTIFIER"), "cpu_count": os.cpu_count(),
               "pid": os.getpid(), "started_local": time.strftime("%Y-%m-%d %H:%M:%S"),
               "priority_requested": args.priority, "priority_class_before_hex": prio_before,
               "priority_set_ok": set_ok, "priority_class_hex": prio_after, "session_id": sid.value,
               "tz_name": time.tzname, "utc_offset_s": -time.timezone,
               "image_rule": "first 220 of the first 500 sorted val2017 ids: 20 warmup + 200 timed",
               "image_ids_used": meta["ids"][: args.warmup + args.timed],
               "settle": {"window_s": args.window_s, "max_wait_s": args.max_wait_s, "thr_A": args.thr_a},
               "conditions": {}, "runs": [], "stopped_reason": None}
    flush = lambda: out.write_text(json.dumps(payload), encoding="utf-8")
    log(f"START pid={os.getpid()} python={platform.python_version()} ort={ort.__version__} cv2={cv2.__version__} orders={payload['orders']}")
    burner = None
    try:
        for cond in args.conditions.split(","):
            cinfo = {"condition": cond}
            if cond == "A":
                thr = args.thr_a
                cinfo["baseline_cpu_pct_30s"] = measure_cpu(30.0)
                log(f"COND A baseline 30s cpu%={cinfo['baseline_cpu_pct_30s']}")
            else:
                cinfo["pre_burner_cpu_pct_30s"] = measure_cpu(30.0)
                cmd = [sys.executable, str(HERE / "burner.py"), "7200"]
                burner = subprocess.Popen(cmd, creationflags=0x08000000 | 0x00000020)  # NORMAL_PRIORITY_CLASS
                cinfo["burner_pid"] = burner.pid; cinfo["burner_cmd"] = cmd
                time.sleep(5.0)
                cinfo["burner_calib_cpu_pct"] = measure_cpu(args.burner_calib_s)
                thr = args.thr_b if args.thr_b is not None else cinfo["burner_calib_cpu_pct"] + 4.0
                log(f"COND B burner pid={burner.pid} pre={cinfo['pre_burner_cpu_pct_30s']} calib{args.burner_calib_s:.0f}s={cinfo['burner_calib_cpu_pct']} thr={thr}")
            cinfo["threshold_pct"] = thr
            payload["conditions"][cond] = cinfo; flush()
            ords = payload["orders"][cond]
            for rep, order in enumerate(ords, start=1):
                for pos, th in enumerate(order, start=1):
                    if time.monotonic() - t_start > args.deadline_s:
                        payload["stopped_reason"] = f"deadline at {cond} rep{rep} pos{pos}"
                        raise StopIteration
                    if burner is not None and burner.poll() is not None:
                        payload["stopped_reason"] = "burner died"; raise StopIteration
                    label = f"{cond}_rep{rep}_pos{pos}_t{th}"
                    before = top_procs()
                    w = settle(thr, args.window_s, args.max_wait_s, label)
                    start_local = time.strftime("%Y-%m-%d %H:%M:%S")
                    r = run_count(model, th, frames, args.warmup, args.timed)
                    after_3s = measure_cpu(3.0)
                    after = top_procs()
                    r.update({"condition": cond, "repeat": rep, "position": pos, "order": order,
                              "start_local": start_local, "settle": w, "procs_before": before,
                              "cpu_pct_3s_after": after_3s, "procs_after": after,
                              "burner_alive": None if burner is None else burner.poll() is None})
                    payload["runs"].append(r); flush()
                    log(f"RESULT {label} mean={r['total_mean_ms']:.2f} p50={r['total_p50_ms']:.2f} p95={r['total_p95_ms']:.2f} p99={r['total_p99_ms']:.2f} max={r['total_max_ms']:.2f} fps={r['fps_1_over_mean']:.2f} cpu_during={r['total_cpu_pct_during_timed']:.1f} settle_avg={w['final_avg_cpu_pct_10s']} after3s={after_3s:.1f}")
            if burner is not None:
                burner.kill(); burner.wait(timeout=30)
                cinfo["burner_stopped_local"] = time.strftime("%Y-%m-%d %H:%M:%S")
                cinfo["burner_returncode"] = burner.returncode
                log(f"BURNER stopped rc={burner.returncode}")
                burner = None
        payload["stopped_reason"] = "completed"
    except StopIteration:
        pass
    except Exception as e:
        payload["stopped_reason"] = f"error {type(e).__name__}: {e}"
        log(payload["stopped_reason"])
    finally:
        if burner is not None:
            burner.kill()
            try:
                burner.wait(timeout=30)
            except Exception:
                pass
            log("BURNER killed in finally")
        payload["finished_local"] = time.strftime("%Y-%m-%d %H:%M:%S")
        flush()
        log(f"DONE {payload['stopped_reason']} runs={len(payload['runs'])}")


if __name__ == "__main__":
    main()
