"""Phase 6: 1,000 timed frames per count, one count per settle, with per-frame arrays kept.

Counts 4, 5, 6, 8 only. Three repeats, each with its own independent shuffle
of the four counts (random.Random(seed).shuffle, drawn in sequence).
Before EVERY count (not only each repeat) the 1-minute load is polled until it
is inside the recorded start band. A count whose wait times out is NOT run
(logged as skipped); the protocol continues until the wall-clock deadline.

Image rule: first 500 ids of sorted val2017 ids (only 500 files exist locally
under a local val500 or val2017 image folder). Warmup = first 20 sorted ids (the 20 warmup passes).
Timed = those same 500 ids in sorted order, TWICE (pass 1, pass 2) = 1000
timed frames. Warmup images are therefore also timed images (no disjoint
set of 1,020 exists locally). Nothing is invented; pass index is stored.

Timing path is the phase 1 run_one path: same OnnxDetector settings, same
perf_counter around det.detect, same make_session, same /proc readers. The only
change is that per-frame arrays are returned and stored.

Author: Arpan Bom
Date: 2026-12-01
New labeled round. Does not replace any published number.
"""
from __future__ import annotations

import argparse
import json
import platform
import random
import statistics as st
import sys
import time
from pathlib import Path

from coco_paths import add_repo_src, D, ANN, coco_image, coco_ann, default_model, set_coco_dir
add_repo_src()

import cv2
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent))
from coco_paths import coco_image, set_coco_dir, default_model  # noqa: E402
from cpu_thread_sweep import (  # noqa: E402
    D,
    OnnxDetector,
    load_sorted_ids,
    make_session,
    read_loadavg,
    read_proc_stat,
)
from multilevel_repeats import now_local, wait_for_load_band  # noqa: E402


def make_orders(seed_value, counts, n_repeats):
    rng = random.Random(seed_value)
    out = []
    for _ in range(n_repeats):
        o = list(counts)
        rng.shuffle(o)
        out.append(o)
    return out


def run_count(model, threads, frames, warmup_idx, timed_idx):
    sess = make_session(model, threads, "unset")
    det = OnnxDetector(model, (640, 640), 0.25, 0.45, ["CPUExecutionProvider"],
                       max_det=100, session=sess)
    stat_before_all = read_proc_stat()
    load_before = read_loadavg()
    wall0 = time.perf_counter()
    for i in warmup_idx:
        det.detect(frames[i])
    stat_before_timed = read_proc_stat()
    t_timed0 = time.perf_counter()
    pre, inf, post, tot = [], [], [], []
    for i in timed_idx:
        t0 = time.perf_counter()
        _, t = det.detect(frames[i])
        t1 = time.perf_counter()
        pre.append(t.preprocess_s * 1e3)
        inf.append(t.inference_s * 1e3)
        post.append(t.postprocess_s * 1e3)
        tot.append((t1 - t0) * 1e3)
    t_timed1 = time.perf_counter()
    stat_after = read_proc_stat()
    load_after = read_loadavg()
    wall1 = time.perf_counter()
    keys = ("user", "nice", "system", "idle", "iowait", "irq", "softirq", "steal", "total")
    d_all = {k: stat_after[k] - stat_before_all[k] for k in keys}
    d_timed = {k: stat_after[k] - stat_before_timed[k] for k in keys}
    sp = lambda d: (100.0 * d["steal"] / d["total"]) if d["total"] > 0 else None
    return {
        "threads": threads,
        "spinning": "unset",
        "spin_set": getattr(sess, "_phase1_spin_set"),
        "inter_op": 1,
        "providers": list(det.providers),
        "n": len(tot),
        "warmup": len(warmup_idx),
        "wall_s_including_warmup": wall1 - wall0,
        "wall_s_timed_loop": t_timed1 - t_timed0,
        "total_mean_ms": float(st.mean(tot)),
        "load_before": load_before,
        "load_after": load_after,
        "steal_jiffies_all": d_all["steal"],
        "steal_jiffies_timed": d_timed["steal"],
        "total_jiffies_all": d_all["total"],
        "total_jiffies_timed": d_timed["total"],
        "steal_pct_all": sp(d_all),
        "steal_pct_timed": sp(d_timed),
        "stat_delta_all": d_all,
        "stat_delta_timed": d_timed,
        "total_ms": tot,
        "pre_ms": pre,
        "infer_ms": inf,
        "post_ms": post,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", default="20261201d")
    ap.add_argument("--counts", default="4,5,6,8")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--n-images", type=int, default=500)
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--stress-pid", type=int, required=True)
    ap.add_argument("--stress-cmd", required=True)
    ap.add_argument("--band-lo", type=float, required=True)
    ap.add_argument("--band-hi", type=float, required=True)
    ap.add_argument("--far-off-hi", type=float, default=5.0)
    ap.add_argument("--poll-s", type=float, default=5.0)
    ap.add_argument("--max-wait-s", type=float, default=300.0)
    ap.add_argument("--deadline-epoch", type=float, required=True,
                    help="unix time after which no new count starts")
    ap.add_argument("--protocol-start-local", default="")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--coco-dir", default=None, help="Local COCO val2017 tree (or set COCO_DIR)")
    args = ap.parse_args()
    set_coco_dir(args.coco_dir)

    counts = [int(x) for x in args.counts.split(",")]
    orders = make_orders(args.seed, counts, args.repeats)
    print("python", platform.python_version(), "onnxruntime", ort.__version__,
          "opencv", cv2.__version__, flush=True)
    print(f"seed={args.seed} orders={orders}", flush=True)
    print(f"band=[{args.band_lo},{args.band_hi}] max_wait_s={args.max_wait_s} "
          f"deadline_epoch={args.deadline_epoch} ({time.strftime('%H:%M:%S %Z', time.localtime(args.deadline_epoch))})",
          flush=True)

    ids, id_to_file = load_sorted_ids(args.n_images)
    if len(ids) < args.n_images:
        raise SystemExit(f"only {len(ids)} ids")
    t0 = time.perf_counter()
    frames = [cv2.imread(str(coco_image(id_to_file[i]))) for i in ids]
    if any(f is None for f in frames):
        raise SystemExit("failed to read some images")
    print(f"loaded {len(frames)} frames in {time.perf_counter() - t0:.2f}s", flush=True)
    warmup_idx = list(range(args.warmup))
    timed_idx = list(range(len(ids))) * args.passes
    timed_pass = [p for p in range(args.passes) for _ in range(len(ids))]
    timed_image_ids = [ids[i] for i in timed_idx]
    print(f"warmup ids {ids[0]}..{ids[args.warmup-1]} ({args.warmup}); timed frames={len(timed_idx)} "
          f"= {len(ids)} sorted ids x {args.passes} passes", flush=True)

    payload = {
        "tag": "phase6_1000frame_cdf",
        "author": "Arpan Bom",
        "seed": args.seed,
        "orders": orders,
        "model": args.model,
        "spinning": "unset",
        "inter_op": 1,
        "providers": ["CPUExecutionProvider"],
        "python": platform.python_version(),
        "onnxruntime": ort.__version__,
        "opencv": cv2.__version__,
        "stress_cmd": args.stress_cmd,
        "stress_pid": args.stress_pid,
        "band": [args.band_lo, args.band_hi],
        "far_off_hi": args.far_off_hi,
        "max_wait_s": args.max_wait_s,
        "poll_s": args.poll_s,
        "protocol_start_local": args.protocol_start_local,
        "deadline_epoch": args.deadline_epoch,
        "image_rule": {
            "source": "first 500 ids of sorted val2017 ids from instances_val2017.json; files in the local COCO image folder",
            "warmup_ids": ids[: args.warmup],
            "timed_sequence": f"the {len(ids)} sorted ids in order, {args.passes} passes",
            "ids_sorted_500": ids,
            "timed_image_ids": timed_image_ids,
            "timed_pass_index": timed_pass,
            "warmup_images_also_timed": True,
        },
        "runs": [],
        "skipped": [],
        "stopped_reason": None,
    }
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)

    def flush():
        out.write_text(json.dumps(payload), encoding="utf-8")

    stop = False
    for rep, order in enumerate(orders, start=1):
        for pos, th in enumerate(order, start=1):
            if time.time() >= args.deadline_epoch:
                payload["stopped_reason"] = f"deadline before repeat {rep} pos {pos} threads {th}"
                stop = True
                break
            label = f"rep{rep}_pos{pos}_t{th}"
            w = wait_for_load_band(
                load_lo=args.band_lo, load_hi=args.band_hi, far_off_hi=args.far_off_hi,
                poll_s=args.poll_s, max_wait_s=args.max_wait_s,
                deadline_mono=time.monotonic() + (args.deadline_epoch - time.time()),
                label=label, stress_pid=args.stress_pid)
            if not w["ok"]:
                print(f"SKIP {label} reason={w['reason']}", flush=True)
                payload["skipped"].append({"repeat": rep, "pos": pos, "threads": th,
                                           "wait": w})
                flush()
                if "died" in w["reason"] or "deadline" in w["reason"]:
                    payload["stopped_reason"] = w["reason"]
                    stop = True
                    break
                continue
            print(f"START {label} {now_local()} load={read_loadavg()}", flush=True)
            r = run_count(args.model, th, frames, warmup_idx, timed_idx)
            r["repeat"] = rep
            r["position_in_repeat"] = pos
            r["order"] = order
            r["wait"] = w
            r["start_local"] = now_local()
            payload["runs"].append(r)
            flush()
            ts = sorted(r["total_ms"])
            print(f"RESULT {label} n={r['n']} mean={r['total_mean_ms']:.2f} "
                  f"p50={ts[len(ts)//2]:.2f} max={ts[-1]:.2f} "
                  f"load_before={r['load_before']['load_1']:.2f},{r['load_before']['load_5']:.2f},{r['load_before']['load_15']:.2f} "
                  f"load_after={r['load_after']['load_1']:.2f},{r['load_after']['load_5']:.2f},{r['load_after']['load_15']:.2f} "
                  f"steal_timed={r['steal_jiffies_timed']} wall_timed_s={r['wall_s_timed_loop']:.1f} {now_local()}",
                  flush=True)
        if stop:
            break
    if payload["stopped_reason"] is None:
        payload["stopped_reason"] = "completed"
    payload["finished_local"] = now_local()
    flush()
    print(f"DONE {payload['stopped_reason']} runs={len(payload['runs'])} skipped={len(payload['skipped'])} {now_local()}", flush=True)


if __name__ == "__main__":
    main()
