#!/usr/bin/env python3
"""Decide the start band from the two calibration passes, same rule as phase 6.

Settled estimate = mean load_1 over all samples of the extended (pass 2) calibration.
Band is that estimate +/- 0.45, rounded to one decimal (phase 6: 1.63 -> [1.20, 2.10]).
Author: Arpan Bom. Date: 2026-12-02.
"""
from __future__ import annotations
import argparse, json, statistics as st
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pass1", required=True)
    ap.add_argument("--pass2", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--stress-pid", type=int, required=True)
    ap.add_argument("--stress-cmd", required=True)
    ap.add_argument("--baseline-json", default="")
    args = ap.parse_args()
    p1 = json.loads(Path(args.pass1).read_text())
    p2 = json.loads(Path(args.pass2).read_text())
    xs = [s["load"]["load_1"] for s in p2["samples"]]
    estimate = float(st.mean(xs))
    lo = round(estimate - 0.45, 1)
    hi = round(estimate + 0.45, 1)
    out = {
        "author": "Arpan Bom",
        "rule": "settled_load_1_estimate = mean of all pass-2 load_1 samples; band = estimate +/- 0.45, rounded to 1 decimal (same rule as phase 6: 1.63 -> [1.20, 2.10])",
        "pass1": {
            "file": args.pass1,
            "duration_s": p1["duration_s"],
            "stop_reason": p1["stop_reason"],
            "n_samples": len(p1["samples"]),
            "load_1_first": p1["samples"][0]["load"]["load_1"],
            "load_1_last": p1["samples"][-1]["load"]["load_1"],
            "last30_mean": p1["stable_load_1_last30s_mean"],
            "last60_mean": p1["stable_load_1_last60s_mean"],
        },
        "pass2": {
            "file": args.pass2,
            "duration_s": p2["duration_s"],
            "stop_reason": p2["stop_reason"],
            "n_samples": len(p2["samples"]),
            "load_1_min": min(xs),
            "load_1_max": max(xs),
            "load_1_mean": estimate,
            "last30_mean": p2["stable_load_1_last30s_mean"],
            "last60_mean": p2["stable_load_1_last60s_mean"],
            "final": p2["final_load"],
        },
        "settled_load_1_estimate": estimate,
        "start_band": [lo, hi],
        "far_off_hi": 5.0,
        "max_wait_per_count_s": 300,
        "poll_s": 5,
        "stress_pid": args.stress_pid,
        "stress_cmd": args.stress_cmd,
    }
    if args.baseline_json:
        out["baseline"] = json.loads(Path(args.baseline_json).read_text())
    Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        f"BAND estimate={estimate:.3f} band=[{lo:.2f},{hi:.2f}] "
        f"pass2 min={min(xs):.2f} max={max(xs):.2f} last30={p2['stable_load_1_last30s_mean']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
