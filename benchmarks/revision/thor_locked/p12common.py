"""Shared helpers for the phase 12 locked-clock round (paper 01). Author: Arpan Bom. Date: 2026-12-02."""
from __future__ import annotations
import os, signal, statistics as st, subprocess, sys, time
from pathlib import Path
import numpy as np
import phase9_thor_driver as base

log = base.log


def start_logger(here: Path, out: Path):
    cmd = [sys.executable, str(here / "clock_power_logger.py"), "--out", str(out), "--tg-ms", "100", "--hw-ms", "25", "--fq-ms", "100"]
    p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(3.0)
    if p.poll() is not None:
        raise RuntimeError(f"logger exited rc={p.returncode}")
    return p


def stop_logger(p):
    try:
        p.send_signal(signal.SIGTERM); p.wait(timeout=15)
    except Exception:
        try: p.kill()
        except Exception: pass
    return p.returncode


def os_threads() -> int:
    return len(os.listdir("/proc/self/task"))


def thread_comms() -> dict:
    d = {}
    for t in os.listdir("/proc/self/task"):
        try:
            c = Path(f"/proc/self/task/{t}/comm").read_text().strip()
        except OSError:
            continue
        d[c] = d.get(c, 0) + 1
    return d


def timed_loop(det, frames, warmup, timed):
    """Same as the phase 9 timed loop; also stamps epoch start/end of warmup and of the timed part."""
    ep_w0 = time.time()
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
    return {"n": len(tot), "warmup": warmup, "wall_s_timed": w1 - w0, "epoch_warmup_start": ep_w0,
            "epoch_start": ep0, "epoch_end": ep1,
            "total_cpu_pct_during_timed": base.cpu_pct(s0, s1),
            "total_mean_ms": float(st.mean(tot)), "total_p50_ms": q(tot, 50), "total_p95_ms": q(tot, 95),
            "total_p99_ms": q(tot, 99), "total_max_ms": float(max(tot)),
            "fps_1_over_mean": 1000.0 / float(st.mean(tot)),
            "infer_mean_ms": float(st.mean(inf)), "infer_p50_ms": q(inf, 50), "infer_p99_ms": q(inf, 99),
            "pre_mean_ms": float(st.mean(pre)), "post_mean_ms": float(st.mean(post)),
            "total_ms": tot, "pre_ms": pre, "infer_ms": inf, "post_ms": post}
