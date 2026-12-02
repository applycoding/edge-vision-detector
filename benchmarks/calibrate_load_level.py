"""Sample 1-minute load until it looks settled, then write a calibration JSON."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from coco_paths import set_coco_dir, coco_image, default_model, coco_ann


def loadavg():
    with open("/proc/loadavg") as f:
        a, b, c, rest = f.read().split()[:4]
    return {"load_1": float(a), "load_5": float(b), "load_15": float(c), "runnable": rest}


def steal_snap():
    with open("/proc/stat") as f:
        parts = f.readline().split()
    vals = list(map(int, parts[1:11]))
    return {"steal": vals[7], "total": sum(vals[:8])}


def alive(pid: int) -> bool:
    if pid <= 0:
        return True
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def now_local() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S %Z")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--level-name", required=True)
    ap.add_argument("--stress-workers", type=int, required=True)
    ap.add_argument("--stress-pid", type=int, default=0)
    ap.add_argument("--stress-cmd", default="")
    ap.add_argument("--min-s", type=float, default=60.0)
    ap.add_argument("--max-s", type=float, default=180.0)
    ap.add_argument("--poll-s", type=float, default=5.0)
    ap.add_argument("--stable-window-s", type=float, default=30.0)
    ap.add_argument("--stable-slope-abs", type=float, default=0.008,
                    help="Max |load_1 slope| per second over the stable window.")
    ap.add_argument("--coco-dir", default=None, help="Local COCO val2017 tree (or set COCO_DIR)")
    args = ap.parse_args()
    set_coco_dir(args.coco_dir)

    samples = []
    t0 = time.monotonic()
    print(
        f"CALIB {args.level_name} start {now_local()} workers={args.stress_workers} "
        f"pid={args.stress_pid} load={loadavg()}",
        flush=True,
    )
    decided = "max-s"
    while True:
        elapsed = time.monotonic() - t0
        rec = {
            "t_local": now_local(),
            "elapsed_s": elapsed,
            "load": loadavg(),
            "steal_cum": steal_snap(),
            "stress_alive": alive(args.stress_pid),
        }
        samples.append(rec)
        print(
            f"CALIB {args.level_name} {rec['t_local']} elapsed_s={elapsed:.1f} "
            f"load_1={rec['load']['load_1']:.2f} load_5={rec['load']['load_5']:.2f} "
            f"load_15={rec['load']['load_15']:.2f} alive={rec['stress_alive']}",
            flush=True,
        )
        if not rec["stress_alive"]:
            decided = "stress-died"
            break
        if elapsed >= args.min_s:
            window = [s for s in samples if s["elapsed_s"] >= elapsed - args.stable_window_s]
            if len(window) >= 4:
                dt = window[-1]["elapsed_s"] - window[0]["elapsed_s"]
                dL = window[-1]["load"]["load_1"] - window[0]["load"]["load_1"]
                slope = dL / dt if dt else 999.0
                if abs(slope) <= args.stable_slope_abs:
                    decided = f"stable slope={slope:.5f}/s over {dt:.1f}s"
                    break
        if elapsed >= args.max_s:
            decided = "max-s"
            break
        time.sleep(args.poll_s)

    end = samples[-1]["elapsed_s"]

    def mean_last(window):
        xs = [s["load"]["load_1"] for s in samples if s["elapsed_s"] >= end - window]
        return sum(xs) / len(xs) if xs else None

    last30 = [s for s in samples if s["elapsed_s"] >= end - 30]
    slope30 = None
    if len(last30) >= 2:
        dt = last30[-1]["elapsed_s"] - last30[0]["elapsed_s"]
        dL = last30[-1]["load"]["load_1"] - last30[0]["load"]["load_1"]
        slope30 = dL / dt if dt else None

    out = {
        "author": "Arpan Bom",
        "level_name": args.level_name,
        "stress_workers": args.stress_workers,
        "stress_pid": args.stress_pid,
        "stress_cmd": args.stress_cmd,
        "started_local": samples[0]["t_local"],
        "ended_local": samples[-1]["t_local"],
        "duration_s": end,
        "stop_reason": decided,
        "samples": samples,
        "stable_load_1_last20s_mean": mean_last(20),
        "stable_load_1_last30s_mean": mean_last(30),
        "stable_load_1_last60s_mean": mean_last(60),
        "slope_load_1_per_s_last30s": slope30,
        "final_load": samples[-1]["load"],
    }
    Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        f"CALIB {args.level_name} end {now_local()} reason={decided} "
        f"last30={out['stable_load_1_last30s_mean']} final={out['final_load']} "
        f"slope30={slope30}",
        flush=True,
    )


if __name__ == "__main__":
    main()
