"""Phase 5: one stress-level block of matched-load randomized repeats.

Three YOLOv8n latency repeats at a single fixed background worker count,
with an explicit wait until the 1-minute load is back in that level's
start band before each repeat (including repeat 1).

Orders come from one master RNG stream (seed 20261201c) shared across
all levels in this round; --order-offset selects which 3 permutations
this level uses so that the nine repeats are independent.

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
    if pid <= 0:
        return True
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def now_local() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S %Z")


def wait_for_load_band(
    *,
    load_lo: float,
    load_hi: float,
    far_off_hi: float,
    poll_s: float,
    max_wait_s: float,
    deadline_mono: float | None,
    label: str,
    stress_pid: int,
) -> dict:
    t0 = time.monotonic()
    samples: list[dict] = []
    ok = False
    reason = "not-started"
    print(
        f"WAIT {label} start {now_local()} "
        f"band=[{load_lo:.2f},{load_hi:.2f}] far_off_hi={far_off_hi:.2f} "
        f"max_wait_s={max_wait_s:.1f} load={read_loadavg()}",
        flush=True,
    )
    while True:
        elapsed = time.monotonic() - t0
        remaining_deadline = None
        if deadline_mono is not None:
            remaining_deadline = deadline_mono - time.monotonic()
        load = read_loadavg()
        load1 = float(load["load_1"])
        in_band = load_lo <= load1 <= load_hi
        sample = {
            "t_local": now_local(),
            "elapsed_s": elapsed,
            "load": load,
            "load_1": load1,
            "in_band": in_band,
            "stress_alive": load_still_alive(stress_pid),
        }
        samples.append(sample)
        print(
            f"WAIT {label} sample {now_local()} elapsed_s={elapsed:.1f} "
            f"load_1={load1:.2f} load={load} in_band={in_band} "
            f"stress_alive={sample['stress_alive']}",
            flush=True,
        )
        if not sample["stress_alive"]:
            reason = f"stress-ng pid {stress_pid} died during wait for {label}"
            ok = False
            break
        if in_band:
            reason = "in-band"
            ok = True
            break
        if remaining_deadline is not None and remaining_deadline <= 0:
            reason = "protocol-deadline"
            ok = False
            break
        if elapsed >= max_wait_s:
            if load1 >= far_off_hi:
                reason = f"timeout-far-off load_1={load1:.2f} >= {far_off_hi:.2f}"
            else:
                reason = (
                    f"timeout-out-of-band load_1={load1:.2f} "
                    f"not in [{load_lo:.2f},{load_hi:.2f}]"
                )
            ok = False
            break
        sleep_for = poll_s
        remain_wait = max_wait_s - elapsed
        if remain_wait < sleep_for:
            sleep_for = max(0.2, remain_wait)
        if remaining_deadline is not None and remaining_deadline < sleep_for:
            sleep_for = max(0.2, remaining_deadline)
        time.sleep(sleep_for)

    rec = {
        "label": label,
        "ok": ok,
        "reason": reason,
        "load_lo": load_lo,
        "load_hi": load_hi,
        "far_off_hi": far_off_hi,
        "wait_s": time.monotonic() - t0,
        "n_samples": len(samples),
        "final_load": samples[-1]["load"] if samples else None,
        "final_load_1": samples[-1]["load_1"] if samples else None,
        "samples": samples,
    }
    print(
        f"WAIT {label} end {now_local()} ok={ok} reason={reason} "
        f"wait_s={rec['wait_s']:.1f} final_load_1={rec['final_load_1']}",
        flush=True,
    )
    return rec


def make_orders(seed_value, n_total: int, offset: int, n_take: int) -> list[list[int]]:
    rng = random.Random(seed_value)
    threads_base = [1, 2, 3, 4, 5, 6, 7, 8]
    all_orders = []
    for _ in range(n_total):
        order = list(threads_base)
        rng.shuffle(order)
        all_orders.append(order)
    return all_orders[offset : offset + n_take]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--master-seed", default="20261201c")
    ap.add_argument("--order-offset", type=int, default=0)
    ap.add_argument("--n-orders-total", type=int, default=9,
                    help="Total shuffles drawn from the master stream (3 levels x 3).")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--level-name", required=True)
    ap.add_argument("--stress-pid", type=int, required=True)
    ap.add_argument("--stress-cmd", required=True)
    ap.add_argument("--stress-workers", type=int, required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--timed", type=int, default=200)
    ap.add_argument("--target-load-lo", type=float, required=True)
    ap.add_argument("--target-load-hi", type=float, required=True)
    ap.add_argument("--far-off-hi", type=float, default=5.0)
    ap.add_argument("--poll-s", type=float, default=5.0)
    ap.add_argument("--max-wait-per-repeat-s", type=float, default=210.0)
    ap.add_argument("--protocol-deadline-mono", type=float, default=None)
    ap.add_argument("--calibration-json", default=None)
    ap.add_argument("--coco-dir", default=None, help="Local COCO val2017 tree (or set COCO_DIR)")
    args = ap.parse_args()
    set_coco_dir(args.coco_dir)

    seed_raw = args.master_seed
    seed_value: int | str = int(seed_raw) if isinstance(seed_raw, str) and seed_raw.isdigit() else seed_raw

    orders = make_orders(seed_value, args.n_orders_total, args.order_offset, args.repeats)
    if len(orders) != args.repeats:
        raise SystemExit(
            f"not enough orders: offset={args.order_offset} repeats={args.repeats} "
            f"n_total={args.n_orders_total} got={len(orders)}"
        )

    print(
        f"level={args.level_name!r} master_seed={seed_value!r} "
        f"order_offset={args.order_offset} repeats={args.repeats} "
        f"orders={orders} "
        f"target_band=[{args.target_load_lo:.2f},{args.target_load_hi:.2f}] "
        f"far_off_hi={args.far_off_hi:.2f} "
        f"max_wait_per_repeat_s={args.max_wait_per_repeat_s:.1f} "
        f"protocol_deadline_mono={args.protocol_deadline_mono}",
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
    waits = []
    skipped = []
    t_all0 = time.perf_counter()
    for i, order in enumerate(orders, start=1):
        if not load_still_alive(args.stress_pid):
            raise SystemExit(
                f"stress-ng pid {args.stress_pid} died before wait for "
                f"level={args.level_name} repeat {i}"
            )

        # Shrink max wait if the protocol deadline is sooner.
        max_wait = args.max_wait_per_repeat_s
        if args.protocol_deadline_mono is not None:
            remain = args.protocol_deadline_mono - time.monotonic()
            if remain <= 0:
                print(
                    f"REFUSING to start repeat {i}: protocol-deadline already passed",
                    flush=True,
                )
                skipped.append({
                    "repeat": i,
                    "order": order,
                    "reason": "protocol-deadline",
                    "final_load": read_loadavg(),
                })
                break
            max_wait = min(max_wait, remain)

        wait_rec = wait_for_load_band(
            load_lo=args.target_load_lo,
            load_hi=args.target_load_hi,
            far_off_hi=args.far_off_hi,
            poll_s=args.poll_s,
            max_wait_s=max_wait,
            deadline_mono=args.protocol_deadline_mono,
            label=f"{args.level_name}-before-repeat-{i}",
            stress_pid=args.stress_pid,
        )
        waits.append(wait_rec)
        if not wait_rec["ok"]:
            print(
                f"REFUSING to start repeat {i}: {wait_rec['reason']} "
                f"final_load_1={wait_rec['final_load_1']}",
                flush=True,
            )
            skipped.append({
                "repeat": i,
                "order": order,
                "reason": wait_rec["reason"],
                "final_load": wait_rec["final_load"],
            })
            break

        load_before_repeat = read_loadavg()
        stat_before_repeat = read_proc_stat()
        print(
            f"REPEAT {i} START {now_local()} level={args.level_name} "
            f"order={order} load={load_before_repeat} "
            f"stress_alive={load_still_alive(args.stress_pid)}",
            flush=True,
        )
        t_rep0 = time.perf_counter()
        results = []
        for th in order:
            if not load_still_alive(args.stress_pid):
                raise SystemExit(
                    f"stress-ng pid {args.stress_pid} died before threads={th} "
                    f"in level={args.level_name} repeat {i}"
                )
            print(
                f"START level={args.level_name} repeat={i} threads={th} spinning=unset "
                f"{now_local()} load={read_loadavg()}",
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
            r["level_name"] = args.level_name
            r["thread_order"] = list(order)
            r["master_seed"] = seed_value
            r["order_offset"] = args.order_offset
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
            "level_name": args.level_name,
            "order": order,
            "master_seed": seed_value,
            "order_offset": args.order_offset,
            "wall_s": t_rep1 - t_rep0,
            "load_before_repeat": load_before_repeat,
            "load_after_repeat": load_after_repeat,
            "steal_before_repeat": stat_before_repeat["steal"],
            "steal_after_repeat": read_proc_stat()["steal"],
            "stress_alive_end": load_still_alive(args.stress_pid),
            "wait_before": {
                "ok": wait_rec["ok"],
                "reason": wait_rec["reason"],
                "wait_s": wait_rec["wait_s"],
                "final_load_1": wait_rec["final_load_1"],
            },
            "results": results,
        }
        all_repeats.append(rec)
        print(
            f"REPEAT {i} END {now_local()} level={args.level_name} "
            f"wall_s={rec['wall_s']:.2f} load_after={load_after_repeat}",
            flush=True,
        )

    t_all1 = time.perf_counter()
    payload = {
        "tag": "yolov8n_multilevel_stress_one_level",
        "author": "Arpan Bom",
        "level_name": args.level_name,
        "master_seed": seed_value,
        "order_offset": args.order_offset,
        "n_orders_total": args.n_orders_total,
        "orders": orders,
        "target_load_lo": args.target_load_lo,
        "target_load_hi": args.target_load_hi,
        "far_off_hi": args.far_off_hi,
        "max_wait_per_repeat_s": args.max_wait_per_repeat_s,
        "protocol_deadline_mono": args.protocol_deadline_mono,
        "stress_cmd": args.stress_cmd,
        "stress_workers": args.stress_workers,
        "stress_pid": args.stress_pid,
        "model": args.model,
        "spinning": "unset",
        "warmup": args.warmup,
        "timed": args.timed,
        "image_ids": use_ids,
        "wall_s_all_repeats": t_all1 - t_all0,
        "waits": waits,
        "skipped_repeats": skipped,
        "repeats": all_repeats,
        "calibration_json": args.calibration_json,
        "ended_local": now_local(),
    }
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"WROTE {out} wall_s_all={t_all1 - t_all0:.2f}", flush=True)
    if skipped:
        sys.exit(2)


if __name__ == "__main__":
    main()
