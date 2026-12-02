"""Phase 2 loaded repeats for the paper case study.

Three YOLOv8n latency repeats under a fixed stress-ng co-tenant load.
Intra-op thread order is independently shuffled in each repeat.
This is a new labeled round. It does not replace published table numbers.

Author: Arpan Bom
Date: 2026-12-01
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

from coco_paths import add_repo_src, D, ANN, coco_image, coco_ann, default_model, set_coco_dir
add_repo_src()

import cv2

# Reuse the phase 1 timing path (a copy living in this same scripts/ dir).
sys.path.insert(0, str(Path(__file__).resolve().parent))
from coco_paths import coco_image, set_coco_dir, default_model  # noqa: E402
from cpu_thread_sweep import (  # noqa: E402
    D,
    fmt_result,
    load_sorted_ids,
    read_loadavg,
    read_proc_stat,
    run_one,
)


def load_still_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--master-seed", type=int, default=20261201)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--settle-between-s", type=float, default=20.0)
    ap.add_argument("--stress-pid", type=int, required=True)
    ap.add_argument("--stress-cmd", required=True)
    ap.add_argument("--stress-workers", type=int, required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--timed", type=int, default=200)
    ap.add_argument("--coco-dir", default=None, help="Local COCO val2017 tree (or set COCO_DIR)")
    args = ap.parse_args()
    set_coco_dir(args.coco_dir)

    threads_base = [1, 2, 3, 4, 5, 6, 7, 8]
    rng = random.Random(args.master_seed)
    orders = []
    for rep in range(1, args.repeats + 1):
        order = list(threads_base)
        rng.shuffle(order)
        orders.append(order)

    print(
        f"master_seed={args.master_seed} repeats={args.repeats} "
        f"orders={orders} settle_between_s={args.settle_between_s}",
        flush=True,
    )
    print(
        f"stress_cmd={args.stress_cmd!r} stress_workers={args.stress_workers} "
        f"stress_pid={args.stress_pid} alive={load_still_alive(args.stress_pid)}",
        flush=True,
    )

    ids, id_to_file = load_sorted_ids(500)
    use_ids = ids[: args.warmup + args.timed]
    print(
        f"images n={len(use_ids)} first_id={use_ids[0]} last_id={use_ids[-1]}",
        flush=True,
    )
    t_load0 = time.perf_counter()
    frames = [cv2.imread(str(coco_image(id_to_file[i]))) for i in use_ids]
    t_load1 = time.perf_counter()
    if any(f is None for f in frames):
        missing = [id_to_file[i] for i, f in zip(use_ids, frames) if f is None]
        raise SystemExit(f"failed to read images: {missing[:5]}")
    print(f"loaded {len(frames)} frames in {t_load1 - t_load0:.2f}s", flush=True)

    all_repeats = []
    t_all0 = time.perf_counter()
    for i, order in enumerate(orders, start=1):
        if i > 1 and args.settle_between_s > 0:
            print(
                f"SETTLE before repeat {i} for {args.settle_between_s:.1f}s "
                f"{time.strftime('%Y-%m-%d %H:%M:%S %Z')} "
                f"load={read_loadavg()}",
                flush=True,
            )
            time.sleep(args.settle_between_s)
        if not load_still_alive(args.stress_pid):
            raise SystemExit(f"stress-ng pid {args.stress_pid} died before repeat {i}")

        load_before_repeat = read_loadavg()
        stat_before_repeat = read_proc_stat()
        print(
            f"REPEAT {i} START {time.strftime('%Y-%m-%d %H:%M:%S %Z')} "
            f"order={order} load={load_before_repeat} "
            f"stress_alive={load_still_alive(args.stress_pid)}",
            flush=True,
        )
        t_rep0 = time.perf_counter()
        results = []
        for th in order:
            if not load_still_alive(args.stress_pid):
                raise SystemExit(
                    f"stress-ng pid {args.stress_pid} died before threads={th} in repeat {i}"
                )
            print(
                f"START repeat={i} threads={th} spinning=unset "
                f"{time.strftime('%Y-%m-%d %H:%M:%S %Z')} "
                f"load={read_loadavg()}",
                flush=True,
            )
            r = run_one(
                model=args.model,
                threads=th,
                spinning="unset",
                frames=frames,
                warmup=args.warmup,
                timed=args.timed,
            )
            r["repeat"] = i
            r["thread_order"] = list(order)
            r["master_seed"] = args.master_seed
            r["stress_cmd"] = args.stress_cmd
            r["stress_workers"] = args.stress_workers
            r["stress_pid"] = args.stress_pid
            r["stress_alive_after"] = load_still_alive(args.stress_pid)
            results.append(r)
            print(fmt_result(r), flush=True)
        t_rep1 = time.perf_counter()
        load_after_repeat = read_loadavg()
        rec = {
            "repeat": i,
            "order": order,
            "master_seed": args.master_seed,
            "wall_s": t_rep1 - t_rep0,
            "load_before_repeat": load_before_repeat,
            "load_after_repeat": load_after_repeat,
            "steal_before_repeat": stat_before_repeat["steal"],
            "steal_after_repeat": read_proc_stat()["steal"],
            "stress_alive_end": load_still_alive(args.stress_pid),
            "results": results,
        }
        all_repeats.append(rec)
        print(
            f"REPEAT {i} END {time.strftime('%Y-%m-%d %H:%M:%S %Z')} "
            f"wall_s={rec['wall_s']:.2f} load_after={load_after_repeat}",
            flush=True,
        )

    t_all1 = time.perf_counter()
    payload = {
        "tag": "yolov8n_loaded_repeats_randomized_1to8",
        "author": "Arpan Bom",
        "master_seed": args.master_seed,
        "orders": orders,
        "settle_between_s": args.settle_between_s,
        "settle_between_applied": bool(args.settle_between_s > 0),
        "stress_cmd": args.stress_cmd,
        "stress_workers": args.stress_workers,
        "stress_pid": args.stress_pid,
        "model": args.model,
        "spinning": "unset",
        "warmup": args.warmup,
        "timed": args.timed,
        "image_ids": use_ids,
        "wall_s_all_repeats": t_all1 - t_all0,
        "repeats": all_repeats,
    }
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"WROTE {out} wall_s_all={t_all1 - t_all0:.2f}", flush=True)


if __name__ == "__main__":
    main()
