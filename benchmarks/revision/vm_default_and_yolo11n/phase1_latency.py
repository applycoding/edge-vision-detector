"""Phase 1 latency measurements for leftover Shahi items on paper 01.

Copy of the cv_eval.py / cv_latency_repeat.py timing path, extended only
for the phase 1 scope: full 1-8 intra-op sweep, steal time and load
average, and an explicit spinning on/off switch.

Author: Arpan Bom
Date: 2026-12-01
This is a new labeled round. It does not replace published table numbers.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics as st
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

# edge_vision package from this repository (or set EDGE_VISION_SRC)
sys.path.insert(0, os.environ.get("EDGE_VISION_SRC", str(Path(__file__).resolve().parents[3] / "src")))
from edge_vision.detector import OnnxDetector

D = os.environ.get("COCO_DIR", "coco")  # local COCO val2017 tree
ANN = f"{D}/annotations/instances_val2017.json"
SPIN_KEY = "session.intra_op.allow_spinning"


def read_proc_stat() -> dict:
    with open("/proc/stat", "r", encoding="utf-8") as f:
        parts = f.readline().split()
    # cpu user nice system idle iowait irq softirq steal guest guest_nice
    names = [
        "user",
        "nice",
        "system",
        "idle",
        "iowait",
        "irq",
        "softirq",
        "steal",
        "guest",
        "guest_nice",
    ]
    vals = [int(x) for x in parts[1 : 1 + len(names)]]
    d = dict(zip(names, vals))
    # Standard total for utilization / steal share: first 8 fields
    d["total"] = sum(vals[:8])
    return d


def read_loadavg() -> dict:
    with open("/proc/loadavg", "r", encoding="utf-8") as f:
        a, b, c, rest = f.read().split()[:4]
    return {
        "load_1": float(a),
        "load_5": float(b),
        "load_15": float(c),
        "runnable": rest,
        "uptime_line": os.popen("uptime").read().strip(),
    }


def load_sorted_ids(limit: int = 500) -> tuple[list[int], dict[int, str]]:
    with open(ANN, "r", encoding="utf-8") as f:
        data = json.load(f)
    id_to_file = {int(im["id"]): im["file_name"] for im in data["images"]}
    ids = sorted(id_to_file)[:limit]
    return ids, id_to_file


def make_session(model: str, threads: int, spinning: str) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    if spinning == "on":
        so.add_session_config_entry(SPIN_KEY, "1")
        spin_set = "1"
    elif spinning == "off":
        so.add_session_config_entry(SPIN_KEY, "0")
        spin_set = "0"
    elif spinning == "unset":
        spin_set = "unset"
    else:
        raise ValueError(f"unknown spinning={spinning!r}")
    sess = ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])
    # Record what the session options object reports after creation.
    try:
        spin_readback = so.get_session_config_entry(SPIN_KEY)
    except Exception as e:
        spin_readback = f"unavailable: {type(e).__name__}: {e}"
    sess._phase1_spin_set = spin_set  # type: ignore[attr-defined]
    sess._phase1_spin_readback = spin_readback  # type: ignore[attr-defined]
    return sess


def q(v: list[float], p: float) -> float:
    return float(np.percentile(v, p))


def run_one(
    *,
    model: str,
    threads: int,
    spinning: str,
    frames: list,
    warmup: int,
    timed: int,
) -> dict:
    t_session0 = time.perf_counter()
    sess = make_session(model, threads, spinning)
    det = OnnxDetector(
        model,
        (640, 640),
        0.25,
        0.45,
        ["CPUExecutionProvider"],
        max_det=100,
        session=sess,
    )
    t_session1 = time.perf_counter()

    # Warmup is not included in steal window? Include it: steal should cover
    # the measurement including warmup so the run is attributed honestly, but
    # also report a timed-only steal window around the 200 frames.
    stat_before_all = read_proc_stat()
    load_before = read_loadavg()
    wall0 = time.perf_counter()

    for f in frames[:warmup]:
        det.detect(f)

    stat_before_timed = read_proc_stat()
    t_timed0 = time.perf_counter()
    pre: list[float] = []
    inf: list[float] = []
    post: list[float] = []
    tot: list[float] = []
    for f in frames[warmup : warmup + timed]:
        t0 = time.perf_counter()
        _, t = det.detect(f)
        t1 = time.perf_counter()
        pre.append(t.preprocess_s * 1e3)
        inf.append(t.inference_s * 1e3)
        post.append(t.postprocess_s * 1e3)
        tot.append((t1 - t0) * 1e3)
    t_timed1 = time.perf_counter()
    stat_after = read_proc_stat()
    load_after = read_loadavg()
    wall1 = time.perf_counter()

    def delta(a: dict, b: dict) -> dict:
        return {k: b[k] - a[k] for k in ("user", "nice", "system", "idle", "iowait", "irq", "softirq", "steal", "total")}

    d_all = delta(stat_before_all, stat_after)
    d_timed = delta(stat_before_timed, stat_after)

    def steal_pct(d: dict) -> float | None:
        if d["total"] <= 0:
            return None
        return 100.0 * d["steal"] / d["total"]

    result = {
        "model": model,
        "threads": threads,
        "spinning": spinning,
        "spin_set": getattr(sess, "_phase1_spin_set"),
        "spin_readback": getattr(sess, "_phase1_spin_readback"),
        "n": len(tot),
        "warmup": warmup,
        "session_create_s": t_session1 - t_session0,
        "wall_s_including_warmup": wall1 - wall0,
        "wall_s_timed_loop": t_timed1 - t_timed0,
        "total_mean_ms": float(st.mean(tot)),
        "total_p50_ms": q(tot, 50),
        "total_p95_ms": q(tot, 95),
        "total_p99_ms": q(tot, 99),
        "total_max_ms": float(max(tot)),
        "infer_p50_ms": q(inf, 50),
        "infer_p99_ms": q(inf, 99),
        "pre_p50_ms": q(pre, 50),
        "post_p50_ms": q(post, 50),
        "post_p99_ms": q(post, 99),
        "fps_1_over_mean": 1000.0 / float(st.mean(tot)),
        "load_before": load_before,
        "load_after": load_after,
        "steal_before_all": stat_before_all["steal"],
        "steal_after": stat_after["steal"],
        "steal_jiffies_all": d_all["steal"],
        "steal_jiffies_timed": d_timed["steal"],
        "total_jiffies_all": d_all["total"],
        "total_jiffies_timed": d_timed["total"],
        "steal_pct_all": steal_pct(d_all),
        "steal_pct_timed": steal_pct(d_timed),
        "stat_delta_all": d_all,
        "stat_delta_timed": d_timed,
        "providers": list(det.providers),
    }
    return result


def fmt_result(r: dict) -> str:
    def pct(x):
        return "NA" if x is None else f"{x:.3f}"

    return (
        f"RESULT model={Path(r['model']).name} threads={r['threads']} "
        f"spinning={r['spinning']} spin_set={r['spin_set']} n={r['n']} "
        f"total mean={r['total_mean_ms']:.2f} p50={r['total_p50_ms']:.2f} "
        f"p95={r['total_p95_ms']:.2f} p99={r['total_p99_ms']:.2f} "
        f"max={r['total_max_ms']:.2f} ms | "
        f"infer p50={r['infer_p50_ms']:.2f} p99={r['infer_p99_ms']:.2f} | "
        f"pre p50={r['pre_p50_ms']:.2f} | "
        f"post p50={r['post_p50_ms']:.2f} p99={r['post_p99_ms']:.2f} | "
        f"FPS(1/mean)={r['fps_1_over_mean']:.1f} | "
        f"steal_jiffies_timed={r['steal_jiffies_timed']} "
        f"steal_pct_timed={pct(r['steal_pct_timed'])} "
        f"steal_jiffies_all={r['steal_jiffies_all']} "
        f"steal_pct_all={pct(r['steal_pct_all'])} | "
        f"load_before_1_5_15={r['load_before']['load_1']:.2f},"
        f"{r['load_before']['load_5']:.2f},{r['load_before']['load_15']:.2f} "
        f"load_after_1_5_15={r['load_after']['load_1']:.2f},"
        f"{r['load_after']['load_5']:.2f},{r['load_after']['load_15']:.2f} | "
        f"wall_timed_s={r['wall_s_timed_loop']:.2f} "
        f"wall_incl_warmup_s={r['wall_s_including_warmup']:.2f}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--threads", required=True, help="comma-separated intra-op counts")
    ap.add_argument(
        "--spinning",
        default="unset",
        choices=["unset", "on", "off"],
        help="unset leaves ORT default (not measured in the published runs)",
    )
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--timed", type=int, default=200)
    args = ap.parse_args()

    threads = [int(x) for x in args.threads.split(",") if x.strip()]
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
    print(
        "os",
        platform.platform(),
        "kernel",
        platform.release(),
        flush=True,
    )
    print(
        "model",
        args.model,
        "spinning",
        args.spinning,
        "tag",
        args.tag,
        "warmup",
        args.warmup,
        "timed",
        args.timed,
        flush=True,
    )
    ids, id_to_file = load_sorted_ids(500)
    use_ids = ids[: args.warmup + args.timed]
    print(
        f"images n={len(use_ids)} first_id={use_ids[0]} last_id={use_ids[-1]} "
        f"(first {args.warmup + args.timed} of first 500 sorted val2017 ids)",
        flush=True,
    )
    t_load0 = time.perf_counter()
    frames = [cv2.imread(f"{D}/val500/{id_to_file[i]}") for i in use_ids]
    t_load1 = time.perf_counter()
    if any(f is None for f in frames):
        missing = [id_to_file[i] for i, f in zip(use_ids, frames) if f is None]
        raise SystemExit(f"failed to read images: {missing[:5]}")
    print(f"loaded {len(frames)} frames in {t_load1 - t_load0:.2f}s", flush=True)

    sweep_start = time.perf_counter()
    results = []
    for th in threads:
        print(f"START threads={th} spinning={args.spinning} {time.strftime('%Y-%m-%d %H:%M:%S %Z')}", flush=True)
        r = run_one(
            model=args.model,
            threads=th,
            spinning=args.spinning,
            frames=frames,
            warmup=args.warmup,
            timed=args.timed,
        )
        results.append(r)
        print(fmt_result(r), flush=True)
    sweep_end = time.perf_counter()
    payload = {
        "tag": args.tag,
        "author": "Arpan Bom",
        "started_unix": sweep_start,
        "finished_unix": sweep_end,
        "wall_s": sweep_end - sweep_start,
        "python": platform.python_version(),
        "onnxruntime": ort.__version__,
        "opencv": cv2.__version__,
        "executable": sys.executable,
        "model": args.model,
        "spinning": args.spinning,
        "warmup": args.warmup,
        "timed": args.timed,
        "image_ids": use_ids,
        "results": results,
    }
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"WROTE {out} wall_s={sweep_end - sweep_start:.2f}", flush=True)


if __name__ == "__main__":
    main()
