"""Phase 11 Windows default-threads and Normal-priority 1,000-frame round, paper 01.

Copy of the phase 8 / phase 8b timing path on the same Windows 11 PC, in a
new labeled folder. Original phase 8 and 8b files are left unmodified.

YOLOv8n ONNX, CPUExecutionProvider, intra_op 0 and 1..8 (0 is ORT default),
inter_op=1, spinning unset (ORT default), OnnxDetector(640x640, conf 0.25,
nms 0.45, max_det 100), perf_counter around det.detect. Frames follow the
phase 6 / phase 8 rule: all 500 sorted val2017 ids are loaded. Warmup is
the first 20 ids. Timed is those 500 ids in order, then the same 500 ids
in the same order again (1,000 timed frames, each image twice).
One-count-per-settle: wait for the CPU-percent band before EVERY count.

Condition A: idle (no burner). Condition B: one single-thread Python burner
at Normal priority. 3 repeats each if time allows; orders from
random.Random(seed): draws 1-3 for A, 4-6 for B, each a shuffle of
[0, 1, 2, 3, 4, 5, 6, 7, 8]. Settle before EVERY count: wait until the
10 s average total CPU % (from GetSystemTimes) is below the condition
threshold; max wait 300 s; if not reached, the count still runs and is
flagged settle_ok=false. Top processes by CPU (2 s delta of Get-Process
CPU seconds) and total CPU % are logged before and after every count.

This process only:
- Sets priority class to Normal (NORMAL_PRIORITY_CLASS, 0x20), not High.
- Disables power throttling (EcoQoS) for this process via
  SetProcessInformation(ProcessPowerThrottling, ControlMask=EXECUTION_SPEED,
  StateMask=0) and records whether the call succeeded.
- Calls SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED) so
  Windows will not idle-sleep while the driver runs, and clears it in
  finally. That is a per-process request, not a power-plan change.
No affinity is changed. This script does not change power-plan or sleep
timeouts.

For intra_op=0, the process thread count is sampled before and after
session create, after warmup, and during the timed loop, and ORT info
logs from session create are captured if they appear on stderr.

Author: Arpan Bom. Date: 2026-12-02. New labeled round; does not replace
any published number.
"""
from __future__ import annotations

import argparse
import ctypes
import io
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
LOG = None


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    if LOG is not None:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")


class FILETIME(ctypes.Structure):
    _fields_ = [("lo", wintypes.DWORD), ("hi", wintypes.DWORD)]


class THREADENTRY32(ctypes.Structure):
    _fields_ = [
        ("dwSize", wintypes.DWORD),
        ("cntUsage", wintypes.DWORD),
        ("th32ThreadID", wintypes.DWORD),
        ("th32OwnerProcessID", wintypes.DWORD),
        ("tpBasePri", ctypes.c_long),
        ("tpDeltaPri", ctypes.c_long),
        ("dwFlags", wintypes.DWORD),
    ]


class PROCESS_POWER_THROTTLING_STATE(ctypes.Structure):
    _fields_ = [
        ("Version", wintypes.ULONG),
        ("ControlMask", wintypes.ULONG),
        ("StateMask", wintypes.ULONG),
    ]


TH32CS_SNAPTHREAD = 0x00000004
ProcessPowerThrottling = 4
PROCESS_POWER_THROTTLING_CURRENT_VERSION = 1
PROCESS_POWER_THROTTLING_EXECUTION_SPEED = 0x1
NORMAL_PRIORITY_CLASS = 0x00000020
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def _k32():
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = wintypes.HANDLE
    k.GetPriorityClass.argtypes = [wintypes.HANDLE]
    k.GetPriorityClass.restype = wintypes.DWORD
    k.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    k.SetPriorityClass.restype = wintypes.BOOL
    k.SetThreadExecutionState.argtypes = [wintypes.DWORD]
    k.SetThreadExecutionState.restype = wintypes.DWORD
    k.ProcessIdToSessionId.argtypes = [wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
    k.ProcessIdToSessionId.restype = wintypes.BOOL
    k.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    k.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    k.Thread32First.argtypes = [wintypes.HANDLE, ctypes.POINTER(THREADENTRY32)]
    k.Thread32First.restype = wintypes.BOOL
    k.Thread32Next.argtypes = [wintypes.HANDLE, ctypes.POINTER(THREADENTRY32)]
    k.Thread32Next.restype = wintypes.BOOL
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    k.CloseHandle.restype = wintypes.BOOL
    k.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k.SetProcessInformation.restype = wintypes.BOOL
    k.GetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k.GetProcessInformation.restype = wintypes.BOOL
    return k


def process_thread_count(pid=None):
    pid = os.getpid() if pid is None else int(pid)
    k = _k32()
    snap = k.CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0)
    # INVALID_HANDLE_VALUE is -1 on both 32-bit and 64-bit.
    if snap is None or int(snap) in (-1, 0xFFFFFFFF, 0xFFFFFFFFFFFFFFFF):
        return None
    te = THREADENTRY32()
    te.dwSize = ctypes.sizeof(THREADENTRY32)
    n = 0
    try:
        ok = k.Thread32First(snap, ctypes.byref(te))
        while ok:
            if te.th32OwnerProcessID == pid:
                n += 1
            ok = k.Thread32Next(snap, ctypes.byref(te))
    finally:
        k.CloseHandle(snap)
    return n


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
        out = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", PS_TOP],
                             capture_output=True, text=True, timeout=60,
                             creationflags=0x08000000, stdin=subprocess.DEVNULL).stdout.strip()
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


def _pct(v, p):
    return float(__import__("numpy").percentile(v, p))


def _stats(arr, prefix):
    if not arr:
        return {f"{prefix}n": 0}
    return {
        f"{prefix}n": len(arr),
        f"{prefix}mean_ms": float(st.mean(arr)),
        f"{prefix}p50_ms": _pct(arr, 50),
        f"{prefix}p95_ms": _pct(arr, 95),
        f"{prefix}p99_ms": _pct(arr, 99),
        f"{prefix}max_ms": float(max(arr)),
        f"{prefix}fps_1_over_mean": (1000.0 / float(st.mean(arr))) if st.mean(arr) else None,
    }


def run_count(model, threads, frames, warmup, timed, ort, OnnxDetector, np):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    intra_after_set = int(so.intra_op_num_threads)
    n_before = process_thread_count()
    ort_log = ""
    try:
        ort.set_default_logger_severity(1)  # INFO, session create only
    except Exception:
        pass
    buf = io.StringIO()
    old_err = sys.stderr
    try:
        sys.stderr = buf
        sess = ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])
    finally:
        sys.stderr = old_err
        try:
            ort.set_default_logger_severity(2)
        except Exception:
            pass
    ort_log = buf.getvalue()
    n_after_sess = process_thread_count()
    det = OnnxDetector(model, (640, 640), 0.25, 0.45, ["CPUExecutionProvider"], max_det=100, session=sess)
    for f in frames[:warmup]:
        det.detect(f)
    n_after_warmup = process_thread_count()
    s0 = sys_times(); w0 = time.perf_counter()
    pre, inf, post, tot = [], [], [], []
    thread_samples = []
    sample_at = set(range(0, timed, 100)) | {timed - 1}
    for i, f in enumerate(frames[warmup:warmup + timed]):
        t0 = time.perf_counter()
        _, t = det.detect(f)
        t1 = time.perf_counter()
        pre.append(t.preprocess_s * 1e3); inf.append(t.inference_s * 1e3)
        post.append(t.postprocess_s * 1e3); tot.append((t1 - t0) * 1e3)
        if i in sample_at:
            thread_samples.append({"frame_i": i, "process_thread_count": process_thread_count()})
    w1 = time.perf_counter(); s1 = sys_times()
    q = lambda v, p: float(np.percentile(v, p))
    outlier_idx = [i for i, v in enumerate(tot) if v > 1000.0]
    outliers = [{"i": i, "total_ms": tot[i], "infer_ms": inf[i], "pre_ms": pre[i], "post_ms": post[i]}
                for i in outlier_idx]
    kept_tot = [v for i, v in enumerate(tot) if i not in set(outlier_idx)]
    kept_inf = [v for i, v in enumerate(inf) if i not in set(outlier_idx)]
    rec = {"threads": threads, "intra_op_requested": threads, "intra_op_after_set": intra_after_set,
           "inter_op": 1, "spinning": "unset", "providers": list(det.providers),
           "n": len(tot), "warmup": warmup, "wall_s_timed": w1 - w0,
           "total_cpu_pct_during_timed": cpu_pct(s0, s1),
           "total_mean_ms": float(st.mean(tot)), "total_p50_ms": q(tot, 50), "total_p95_ms": q(tot, 95),
           "total_p99_ms": q(tot, 99), "total_max_ms": float(max(tot)),
           "fps_1_over_mean": 1000.0 / float(st.mean(tot)),
           "infer_p50_ms": q(inf, 50), "infer_p99_ms": q(inf, 99),
           "process_thread_count_before_session": n_before,
           "process_thread_count_after_session": n_after_sess,
           "process_thread_count_after_warmup": n_after_warmup,
           "process_thread_count_samples_during_timed": thread_samples,
           "process_thread_count_max_during_timed": max((s["process_thread_count"] or 0) for s in thread_samples) if thread_samples else None,
           "ort_session_create_log": ort_log[-4000:] if ort_log else "",
           "n_frames_over_1000ms": len(outliers),
           "frames_over_1000ms": outliers,
           "total_ms": tot, "pre_ms": pre, "infer_ms": inf, "post_ms": post}
    if outliers:
        rec["without_frames_over_1000ms"] = {
            "n": len(kept_tot),
            "dropped": len(outliers),
            "total_mean_ms": float(st.mean(kept_tot)) if kept_tot else None,
            "total_p50_ms": q(kept_tot, 50) if kept_tot else None,
            "total_p95_ms": q(kept_tot, 95) if kept_tot else None,
            "total_p99_ms": q(kept_tot, 99) if kept_tot else None,
            "total_max_ms": float(max(kept_tot)) if kept_tot else None,
            "fps_1_over_mean": (1000.0 / float(st.mean(kept_tot))) if kept_tot else None,
            "infer_p50_ms": q(kept_inf, 50) if kept_inf else None,
            "infer_p99_ms": q(kept_inf, 99) if kept_inf else None,
        }
    return rec


def read_power_throttling(k):
    stt = PROCESS_POWER_THROTTLING_STATE()
    stt.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION
    ok = bool(k.GetProcessInformation(k.GetCurrentProcess(), ProcessPowerThrottling,
                                      ctypes.byref(stt), ctypes.sizeof(stt)))
    err = ctypes.get_last_error()
    return {
        "get_ok": ok,
        "get_last_error": err if not ok else 0,
        "Version": int(stt.Version),
        "ControlMask": int(stt.ControlMask),
        "StateMask": int(stt.StateMask),
    }


def disable_power_throttling(k):
    before = read_power_throttling(k)
    stt = PROCESS_POWER_THROTTLING_STATE()
    stt.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION
    stt.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED
    stt.StateMask = 0
    ok = bool(k.SetProcessInformation(k.GetCurrentProcess(), ProcessPowerThrottling,
                                      ctypes.byref(stt), ctypes.sizeof(stt)))
    err = ctypes.get_last_error()
    after = read_power_throttling(k)
    return {
        "set_ok": ok,
        "set_last_error": err if not ok else 0,
        "requested": {"Version": PROCESS_POWER_THROTTLING_CURRENT_VERSION,
                      "ControlMask": PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
                      "StateMask": 0,
                      "note": "ControlMask=EXECUTION_SPEED, StateMask=0 disables EcoQoS for this process only"},
        "before": before,
        "after": after,
    }


def main():
    global LOG
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", default="20261202w")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--timed", type=int, default=1000)
    ap.add_argument("--thr-a", type=float, default=10.0)
    ap.add_argument("--thr-b", type=float, default=None, help="if unset: calibrated burner CPU% + 4")
    ap.add_argument("--window-s", type=float, default=10.0)
    ap.add_argument("--max-wait-s", type=float, default=300.0)
    ap.add_argument("--burner-calib-s", type=float, default=30.0)
    ap.add_argument("--deadline-s", type=float, default=21600.0)
    ap.add_argument("--conditions", default="A,B")
    ap.add_argument("--bench-root", default="",
                    help="directory with yolov8n.onnx, images/, src/, image_ids_500.json; default: parent of this script")
    ap.add_argument("--out", default="")
    ap.add_argument("--priority", default="normal", choices=["unchanged", "normal", "high"],
                    help="normal: SetPriorityClass(NORMAL_PRIORITY_CLASS) on this process only")
    ap.add_argument("--threads", default="0,1,2,3,4,5,6,7,8",
                    help="comma-separated intra_op thread counts; 0 means ORT default")
    args = ap.parse_args()
    bench = Path(args.bench_root).resolve() if args.bench_root else HERE.parent
    sys.path.insert(0, str(bench / "src"))
    import cv2  # noqa: E402
    import numpy as np  # noqa: E402
    import onnxruntime as ort  # noqa: E402
    from edge_vision.detector import OnnxDetector  # noqa: E402

    out = Path(args.out) if args.out else (HERE / "results" / "phase11_results.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    LOG = str(out.with_suffix(".log"))
    t_start = time.monotonic()
    k32 = _k32()
    prio_before = hex(k32.GetPriorityClass(k32.GetCurrentProcess()))
    set_ok = None
    if args.priority == "high":
        set_ok = bool(k32.SetPriorityClass(k32.GetCurrentProcess(), 0x80))
    elif args.priority == "normal":
        set_ok = bool(k32.SetPriorityClass(k32.GetCurrentProcess(), NORMAL_PRIORITY_CLASS))
    prio_after = hex(k32.GetPriorityClass(k32.GetCurrentProcess()))
    sid = wintypes.DWORD()
    k32.ProcessIdToSessionId(os.getpid(), ctypes.byref(sid))
    power_throttling = disable_power_throttling(k32)
    es_prev = k32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    es_set_ok = bool(es_prev)
    thread_list = [int(x) for x in args.threads.split(",") if x.strip() != ""]
    rng = random.Random(args.seed)
    orders = []
    for _ in range(2 * args.repeats):
        o = list(thread_list)
        rng.shuffle(o)
        orders.append(o)
    model = str(bench / "yolov8n.onnx")
    meta = json.loads((bench / "image_ids_500.json").read_text(encoding="utf-8"))
    if args.timed != 1000 or args.warmup != 20:
        raise SystemExit("phase 11 image rule is 20 warmup + 1000 timed (500 ids twice)")
    if len(meta["files"]) != 500:
        raise SystemExit(f"expected 500 files in image_ids_500.json, got {len(meta['files'])}")
    images = [cv2.imread(str(bench / "images" / f)) for f in meta["files"]]
    if any(im is None for im in images):
        raise SystemExit("image read failed")
    frames = images[:20] + images + images
    env_keys = ["OMP_NUM_THREADS", "OMP_WAIT_POLICY", "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS", "ORT_INTRA_OP_NUM_THREADS", "NUMBER_OF_PROCESSORS"]
    payload = {"tag": "phase11_windows_default_normal", "author": "Arpan Bom", "seed": args.seed,
               "orders": {"A": orders[: args.repeats], "B": orders[args.repeats:]},
               "thread_list": thread_list,
               "python": platform.python_version(), "python_exe": sys.executable,
               "onnxruntime": ort.__version__, "ort_providers_available": ort.get_available_providers(),
               "opencv": cv2.__version__, "numpy": np.__version__, "platform": platform.platform(),
               "processor_env": os.environ.get("PROCESSOR_IDENTIFIER"), "cpu_count": os.cpu_count(),
               "thread_env": {k: os.environ.get(k) for k in env_keys},
               "pid": os.getpid(), "started_local": time.strftime("%Y-%m-%d %H:%M:%S"),
               "priority_requested": args.priority, "priority_class_before_hex": prio_before,
               "priority_set_ok": set_ok, "priority_class_hex": prio_after,
               "priority_class_name_expected": "NORMAL_PRIORITY_CLASS" if args.priority == "normal" else args.priority,
               "session_id": sid.value,
               "tz_name": time.tzname, "utc_offset_s": -time.timezone,
               "image_rule": "warmup: first 20 of 500 sorted val2017 ids; timed: those 500 ids in order, twice (1000 frames, each image twice)",
               "image_ids_warmup": meta["ids"][:20],
               "image_ids_timed_one_pass": meta["ids"],
               "n_unique_images": 500, "n_timed_frames": 1000,
               "settle": {"window_s": args.window_s, "max_wait_s": args.max_wait_s, "thr_A": args.thr_a},
               "power_throttling": power_throttling,
               "execution_state": {
                   "requested": "ES_CONTINUOUS|ES_SYSTEM_REQUIRED",
                   "set_ok": es_set_ok,
                   "previous_hex": hex(es_prev) if es_prev is not None else None,
                   "note": "per-process SetThreadExecutionState request only; not a power-plan or sleep-setting change",
               },
               "compared_to": "phase8_second_machine_1000frame High priority, threads 1-8; this round is Normal priority, threads 0-8, EcoQoS off for this process",
               "conditions": {}, "runs": [], "stopped_reason": None}
    flush = lambda: out.write_text(json.dumps(payload), encoding="utf-8")
    log(f"START pid={os.getpid()} python={platform.python_version()} ort={ort.__version__} cv2={cv2.__version__} "
        f"prio={prio_before}->{prio_after} set_ok={set_ok} ecoqos_off={power_throttling.get('set_ok')} "
        f"es_ok={es_set_ok} orders={payload['orders']}")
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
                cmd = [sys.executable, str(HERE / "burner.py"), "14400"]
                burner = subprocess.Popen(cmd, creationflags=0x08000000 | NORMAL_PRIORITY_CLASS,
                                          stdin=subprocess.DEVNULL)
                cinfo["burner_pid"] = burner.pid
                cinfo["burner_cmd"] = cmd
                time.sleep(5.0)
                cinfo["burner_calib_cpu_pct"] = measure_cpu(args.burner_calib_s)
                thr = args.thr_b if args.thr_b is not None else cinfo["burner_calib_cpu_pct"] + 4.0
                log(f"COND B burner pid={burner.pid} pre={cinfo['pre_burner_cpu_pct_30s']} "
                    f"calib{args.burner_calib_s:.0f}s={cinfo['burner_calib_cpu_pct']} thr={thr}")
            cinfo["threshold_pct"] = thr
            payload["conditions"][cond] = cinfo
            flush()
            ords = payload["orders"][cond]
            for rep, order in enumerate(ords, start=1):
                for pos, th in enumerate(order, start=1):
                    if time.monotonic() - t_start > args.deadline_s:
                        payload["stopped_reason"] = f"deadline at {cond} rep{rep} pos{pos}"
                        raise StopIteration
                    if burner is not None and burner.poll() is not None:
                        payload["stopped_reason"] = "burner died"
                        raise StopIteration
                    # refresh stay-awake request each count
                    k32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
                    label = f"{cond}_rep{rep}_pos{pos}_t{th}"
                    before = top_procs()
                    w = settle(thr, args.window_s, args.max_wait_s, label)
                    start_local = time.strftime("%Y-%m-%d %H:%M:%S")
                    r = run_count(model, th, frames, args.warmup, args.timed, ort, OnnxDetector, np)
                    after_3s = measure_cpu(3.0)
                    after = top_procs()
                    r.update({"condition": cond, "repeat": rep, "position": pos, "order": order,
                              "start_local": start_local, "settle": w, "procs_before": before,
                              "cpu_pct_3s_after": after_3s, "procs_after": after,
                              "burner_alive": None if burner is None else burner.poll() is None})
                    payload["runs"].append(r)
                    flush()
                    log(f"RESULT {label} mean={r['total_mean_ms']:.2f} p50={r['total_p50_ms']:.2f} "
                        f"p95={r['total_p95_ms']:.2f} p99={r['total_p99_ms']:.2f} max={r['total_max_ms']:.2f} "
                        f"fps={r['fps_1_over_mean']:.2f} cpu_during={r['total_cpu_pct_during_timed']:.1f} "
                        f"settle_avg={w['final_avg_cpu_pct_10s']} after3s={after_3s:.1f} "
                        f"thr_proc={r['process_thread_count_after_warmup']} "
                        f"over1000={r['n_frames_over_1000ms']}")
            if burner is not None:
                burner.kill()
                burner.wait(timeout=30)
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
        try:
            k32.SetThreadExecutionState(ES_CONTINUOUS)  # clear stay-awake request
            payload["execution_state"]["cleared"] = True
        except Exception as e:
            payload["execution_state"]["cleared"] = False
            payload["execution_state"]["clear_error"] = f"{type(e).__name__}: {e}"
        payload["finished_local"] = time.strftime("%Y-%m-%d %H:%M:%S")
        flush()
        log(f"DONE {payload['stopped_reason']} runs={len(payload['runs'])}")


if __name__ == "__main__":
    main()
