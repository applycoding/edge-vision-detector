#!/usr/bin/env python3
"""Analyze a 1,000-frame one-count-per-settle raw JSON.

Computes per-count percentiles, the decision rule at 60 ms and 33 ms,
i.i.d. percentile bootstrap CIs (same method as phase 6 / Table 23),
and circular block bootstrap (same method as bootstrap/block_bootstrap.py:
L = 1, 25, 50, 100, B = 10,000, numpy linear percentiles, FPS = 1000/mean(ms)).

Author: Arpan Bom. Date: 2026-12-02.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

import os
# block_bootstrap.py from the bootstrap folder (repo: ../bootstrap; archive: rounds/bootstrap/scripts)
_here = Path(__file__).resolve().parent
BB_PATH = Path(os.environ.get("BLOCK_BOOTSTRAP_PY", next((p for p in (_here.parent / "bootstrap" / "block_bootstrap.py", _here.parents[1] / "bootstrap" / "scripts" / "block_bootstrap.py") if p.exists()), _here.parent / "bootstrap" / "block_bootstrap.py")))
B = 10000
IID_SEED = 20261201
BLOCK_SEED = 20261202
LS = [1, 25, 50, 100]


def load_bb():
    spec = importlib.util.spec_from_file_location("block_bootstrap", BB_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def iid_boot(a: np.ndarray, rng) -> dict:
    n = len(a)
    p50 = np.empty(B)
    p99 = np.empty(B)
    fps = np.empty(B)
    step = 1000
    for s in range(0, B, step):
        idx = rng.integers(0, n, size=(step, n))
        x = a[idx]
        p50[s : s + step] = np.percentile(x, 50, axis=1)
        p99[s : s + step] = np.percentile(x, 99, axis=1)
        fps[s : s + step] = 1000.0 / x.mean(axis=1)
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {"p50_ci": ci(p50), "p99_ci": ci(p99), "fps_ci": ci(fps)}


def pick(rows, budget, eligible=None):
    rr = rows
    if eligible is not None:
        rr = [r for r in rows if r["threads"] in eligible]
    ok = [r for r in rr if r["p99"] < budget]
    rule = max(ok, key=lambda r: r["fps"]) if ok else None
    raw_tail = min(rr, key=lambda r: (r["p99"], r["max"])) if rr else None
    mean_pick = max(rr, key=lambda r: r["fps"]) if rr else None
    return {
        "budget_ms": budget,
        "eligible": eligible,
        "rule_pick": None if rule is None else rule["threads"],
        "rule_fps": None if rule is None else rule["fps"],
        "rule_p99": None if rule is None else rule["p99"],
        "counts_under_budget": [r["threads"] for r in ok],
        "raw_tail_pick": None if raw_tail is None else raw_tail["threads"],
        "raw_tail_p99": None if raw_tail is None else raw_tail["p99"],
        "highest_mean_fps_pick": None if mean_pick is None else mean_pick["threads"],
        "rule_equals_highest_mean_fps": (
            None if rule is None or mean_pick is None else rule["threads"] == mean_pick["threads"]
        ),
    }


def block_for_sweep(bb, runs, si, budget=60.0):
    """runs: dict count -> array. Returns per-count block CIs and pick-stability at `budget`."""
    keys = list(runs.keys())
    # sort numerically if all ints
    try:
        keys = sorted(keys, key=lambda x: int(x))
    except (TypeError, ValueError):
        keys = sorted(keys, key=str)
    counts = {}
    stats = {L: {} for L in LS}
    for ci_, c in enumerate(keys):
        a = runs[c]
        row = {
            "n": int(len(a)),
            "mean": float(a.mean()),
            "fps": 1000.0 / float(a.mean()),
            "p50": float(np.percentile(a, 50)),
            "p99": float(np.percentile(a, 99)),
            "max": float(a.max()),
            "over_budget": int((a > budget).sum()),
            "acf": bb.acf(a, [1, 2, 5, 10, 50, 500]),
            "neff": bb.neff_mean(a),
            "boot": {},
        }
        for L in LS:
            rng = np.random.default_rng(np.random.SeedSequence([BLOCK_SEED, si, ci_, L]))
            p50, p99, fps = bb.boot_stats(a, L, rng)
            stats[L][c] = (p99, fps)
            row["boot"][str(L)] = {
                "p50_ci": bb.ci(p50),
                "p99_ci": bb.ci(p99),
                "fps_ci": bb.ci(fps),
                "p99_ci_width": float(bb.ci(p99)[1] - bb.ci(p99)[0]),
                "fps_ci_width": float(bb.ci(fps)[1] - bb.ci(fps)[0]),
                "p_p99_lt_budget": float((p99 < budget).mean()),
            }
        counts[str(c)] = row
    picks = {}
    for L in LS:
        P99 = np.stack([stats[L][c][0] for c in keys])
        FPS = np.stack([stats[L][c][1] for c in keys])
        ok = P99 < budget
        f2 = np.where(ok, FPS, -np.inf)
        rule = f2.argmax(axis=0)
        none = ~ok.any(axis=0)
        mean_pick = FPS.argmax(axis=0)
        dist = {str(k): float(((rule == i) & ~none).mean()) for i, k in enumerate(keys)}
        picks[str(L)] = {
            "rule_pick_prob": dist,
            "p_no_count_meets_budget": float(none.mean()),
            "p_rule_equals_meanfps_pick": float(((rule == mean_pick) | none).mean()),
            "meanfps_pick_prob": {str(k): float((mean_pick == i).mean()) for i, k in enumerate(keys)},
        }
    return {"counts": counts, "picks": picks, "budget_ms": budget, "count_order": [str(k) for k in keys]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--round-name", required=True)
    args = ap.parse_args()
    d = json.loads(Path(args.raw).read_text())
    bb = load_bb()
    runs = d["runs"]
    pass_idx = np.array(d["image_rule"]["timed_pass_index"])
    rows = []
    arrays = {}
    rng_iid = np.random.default_rng(IID_SEED)
    for r in sorted(runs, key=lambda r: (r["repeat"], r["threads"])):
        a = np.array(r["total_ms"], dtype=float)
        arrays[(r["repeat"], r["threads"])] = a
        wait = r.get("wait") or {}
        load_before = r.get("load_before") or {}
        load_after = r.get("load_after") or {}
        row = {
            "repeat": r["repeat"],
            "threads": r["threads"],
            "pos": r.get("position_in_repeat"),
            "n": int(len(a)),
            "mean": float(a.mean()),
            "p50": float(np.percentile(a, 50)),
            "p95": float(np.percentile(a, 95)),
            "p99": float(np.percentile(a, 99)),
            "max": float(a.max()),
            "fps": 1000.0 / float(a.mean()),
            "n_over_60": int((a > 60.0).sum()),
            "n_over_33": int((a > 33.0).sum()),
            "mean_pass1": float(a[pass_idx == 0].mean()) if (pass_idx == 0).any() else None,
            "mean_pass2": float(a[pass_idx == 1].mean()) if (pass_idx == 1).any() else None,
            "wait_s": wait.get("wait_s"),
            "start_band_load": wait.get("final_load"),
            "load_before_1": load_before.get("load_1"),
            "load_after_1": load_after.get("load_1"),
            "steal_pct_timed": r.get("steal_pct_timed"),
            "wall_timed_s": r.get("wall_s_timed_loop"),
            "start_local": r.get("start_local"),
            "order": r.get("order"),
            "os_threads_before_session": r.get("os_threads_before_session"),
            "os_threads_after_session": r.get("os_threads_after_session"),
            "os_threads_gained_by_session": r.get("os_threads_gained_by_session"),
            "os_threads_after_loop": r.get("os_threads_after_loop"),
            "intra_op_option": r.get("intra_op_option", r["threads"]),
        }
        row.update(iid_boot(a, rng_iid))
        rows.append(row)

    counts_present = sorted({r["threads"] for r in rows})
    published = [c for c in (4, 5, 6, 8) if c in counts_present]
    per_repeat = {}
    for rep in sorted({r["repeat"] for r in rows}):
        rr = [r for r in rows if r["repeat"] == rep]
        per_repeat[str(rep)] = {
            "order": rr[0]["order"],
            "rule_60_all": pick(rr, 60.0, counts_present),
            "rule_33_all": pick(rr, 33.0, counts_present),
            "rule_60_published_counts": pick(rr, 60.0, published) if published else None,
            "rule_33_published_counts": pick(rr, 33.0, published) if published else None,
        }

    # Block bootstrap, one sweep per repeat; two budgets
    block = {"60": [], "33": []}
    si = 0
    for rep in sorted({r["repeat"] for r in rows}):
        rund = {r["threads"]: arrays[(rep, r["threads"])] for r in rows if r["repeat"] == rep}
        for budget, key in ((60.0, "60"), (33.0, "33")):
            block[key].append({
                "round": args.round_name,
                "cond": "1 stress worker",
                "rep": rep,
                **block_for_sweep(bb, rund, si, budget=budget),
            })
        si += 1

    out = {
        "author": "Arpan Bom",
        "round_name": args.round_name,
        "raw": str(args.raw),
        "tag": d.get("tag"),
        "seed_shuffle": d.get("seed"),
        "orders": d.get("orders"),
        "model": d.get("model"),
        "band": d.get("band"),
        "stopped_reason": d.get("stopped_reason"),
        "n_runs": len(rows),
        "n_skipped": len(d.get("skipped") or []),
        "skipped": d.get("skipped") or [],
        "B": B,
        "iid_seed": IID_SEED,
        "block_seed": BLOCK_SEED,
        "block_L": LS,
        "rows": rows,
        "per_repeat": per_repeat,
        "block_bootstrap": block,
        "thread_gains": [
            {
                "repeat": r["repeat"],
                "threads": r["threads"],
                "gained": r["os_threads_gained_by_session"],
                "before": r["os_threads_before_session"],
                "after_session": r["os_threads_after_session"],
            }
            for r in rows
        ],
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        f"analyzed n_runs={len(rows)} skipped={out['n_skipped']} "
        f"stopped={d.get('stopped_reason')} wrote {args.out_json}",
        flush=True,
    )


if __name__ == "__main__":
    main()
