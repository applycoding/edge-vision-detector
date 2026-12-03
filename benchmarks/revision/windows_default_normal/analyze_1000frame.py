"""1,000-frame one-count-per-settle analysis (box side).

Usage: analyze_1000frame.py ROOT RESULTS_JSON_NAME "figure label"

Reads ROOT/raw/RESULTS_JSON_NAME. Plots measured per-frame arrays only.
Bootstrap: percentile bootstrap over the 1,000 per-frame totals, B=10000,
numpy default_rng(20261201), sequential over (condition, repeat, threads).
Same paper rule as phases 6-7: p99 < 60 ms, then highest mean FPS (1/mean).
Raw-tail: lowest p99, then lowest max. Repeats are never averaged.

Author: Arpan Bom. Date: 2026-12-01.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(sys.argv[1]).resolve()
RESNAME = sys.argv[2] if len(sys.argv) > 2 else "phase8_results.json"
LABEL = sys.argv[3] if len(sys.argv) > 3 else ""
(ROOT / "figures").mkdir(exist_ok=True)
d = json.loads((ROOT / "raw" / RESNAME).read_text())
B = 10000
rng = np.random.default_rng(20261201)
SLO = 60.0


def boot(a):
    idx = rng.integers(0, len(a), size=(B, len(a)))
    x = a[idx]
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return ci(np.percentile(x, 50, axis=1)), ci(np.percentile(x, 99, axis=1)), ci(1000.0 / x.mean(axis=1))


runs = sorted(d["runs"], key=lambda r: (r["condition"], r["repeat"], r["threads"]))
rows = []
for r in runs:
    a = np.array(r["total_ms"])
    p50ci, p99ci, fpsci = boot(a)
    rows.append({
        "cond": r["condition"], "rep": r["repeat"], "pos": r["position"], "threads": r["threads"],
        "n": len(a), "mean": float(a.mean()), "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99)), "max": float(a.max()),
        "fps": 1000.0 / float(a.mean()), "p50_ci": p50ci, "p99_ci": p99ci, "fps_ci": fpsci,
        "pre_p50": float(np.median(r["pre_ms"])), "infer_p50": float(np.median(r["infer_ms"])),
        "post_p50": float(np.median(r["post_ms"])),
        "cpu_during": r["total_cpu_pct_during_timed"], "settle_avg": r["settle"]["final_avg_cpu_pct_10s"],
        "settle_wait": r["settle"]["wait_s"], "settle_ok": r["settle"]["ok"],
        "cpu_after3s": r["cpu_pct_3s_after"],
        "cpu_before_snap": r["procs_before"]["total_cpu_pct_over_snapshot"],
        "cpu_after_snap": r["procs_after"]["total_cpu_pct_over_snapshot"],
        "start_local_pc": r["start_local"], "burner_alive": r.get("burner_alive"),
    })

picks = {}
for cond in sorted({r["cond"] for r in rows}):
    for rep in sorted({r["rep"] for r in rows if r["cond"] == cond}):
        rr = [r for r in rows if r["cond"] == cond and r["rep"] == rep]
        ok = [r for r in rr if r["p99"] < SLO]
        rule = max(ok, key=lambda r: r["fps"]) if ok else None
        tail = min(rr, key=lambda r: (r["p99"], r["max"]))
        fastest = max(rr, key=lambda r: r["fps"])
        picks[f"{cond}{rep}"] = {
            "cond": cond, "rep": rep, "counts": sorted(r["threads"] for r in rr),
            "under_60": sorted(r["threads"] for r in ok),
            "rule": None if rule is None else rule["threads"],
            "raw_tail": tail["threads"], "raw_tail_p99": tail["p99"], "raw_tail_max": tail["max"],
            "highest_fps_any": fastest["threads"], "highest_fps_value": fastest["fps"],
        }

seen = defaultdict(lambda: {"max_pct_machine": 0.0, "n_snapshots": 0})
nsnap = 0
for r in d["runs"]:
    for snap in (r["procs_before"], r["procs_after"]):
        nsnap += 1
        for p in snap["top10"]:
            if "name" not in p:
                continue
            s = seen[p["name"]]
            s["n_snapshots"] += 1
            s["max_pct_machine"] = max(s["max_pct_machine"], float(p["pct_machine"]))
seen_sorted = sorted(seen.items(), key=lambda kv: -kv[1]["max_pct_machine"])

(ROOT / "raw" / "analysis.json").write_text(json.dumps({
    "B": B, "boot_seed": 20261201, "n_timed_expected": 1000, "rows": rows, "picks": picks,
    "processes_seen": dict(seen_sorted), "n_snapshots": nsnap,
    "tag": d.get("tag"), "seed": d.get("seed"), "onnxruntime": d.get("onnxruntime"),
    "opencv": d.get("opencv"), "numpy": d.get("numpy"), "python": d.get("python"),
    "stopped_reason": d.get("stopped_reason"),
}, indent=2))

L = []
for cond in sorted({r["cond"] for r in rows}):
    for rep in sorted({r["rep"] for r in rows if r["cond"] == cond}):
        order = next(x["order"] for x in d["runs"] if x["condition"] == cond and x["repeat"] == rep)
        L.append(f"### Condition {cond}, repeat {rep} (order {', '.join(map(str, order))})\n")
        L.append("| Threads | mean ms | p50 ms | p95 ms | p99 ms | max ms | FPS | p99 95% CI | FPS 95% CI | infer p50 | pre p50 | settle avg CPU % (wait s) | CPU % during timed | CPU % 3 s after |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in [x for x in rows if x["cond"] == cond and x["rep"] == rep]:
            L.append(
                f"| {r['threads']} | {r['mean']:.2f} | {r['p50']:.2f} | {r['p95']:.2f} | {r['p99']:.2f} | {r['max']:.2f} | "
                f"{r['fps']:.2f} | [{r['p99_ci'][0]:.2f}, {r['p99_ci'][1]:.2f}] | [{r['fps_ci'][0]:.2f}, {r['fps_ci'][1]:.2f}] | "
                f"{r['infer_p50']:.2f} | {r['pre_p50']:.2f} | {r['settle_avg']:.2f} ({r['settle_wait']:.0f}"
                f"{'' if r['settle_ok'] else ', NOT settled'}) | {r['cpu_during']:.1f} | {r['cpu_after3s']:.1f} |"
            )
        L.append("")
L.append("### Rule picks per repeat\n")
L.append("| Condition | Repeat | Counts with p99 < 60 ms | Rule pick | Raw-tail pick (lowest p99, then max) | its p99 / max ms | Highest mean FPS (any p99) |")
L.append("|---|---|---|---|---|---|---|")
for k, p in picks.items():
    L.append(
        f"| {p['cond']} | {p['rep']} | {p['under_60'] if p['under_60'] else 'none'} | "
        f"{p['rule'] if p['rule'] is not None else 'none (no count under 60 ms)'} | {p['raw_tail']} | "
        f"{p['raw_tail_p99']:.2f} / {p['raw_tail_max']:.2f} | {p['highest_fps_any']} ({p['highest_fps_value']:.2f} FPS) |"
    )
L.append("")
L.append(f"### Processes seen in the top-10 CPU snapshots ({nsnap} snapshots, 2 s deltas; % of whole machine)\n")
L.append("| Process | max % of machine | appearances in a top 10 (each instance counted) |")
L.append("|---|---|---|")
for name, s in seen_sorted[:20]:
    L.append(f"| {name} | {s['max_pct_machine']:.2f} | {s['n_snapshots']} |")
(ROOT / "raw" / "analysis_tables.md").write_text("\n".join(L) + "\n")
print("\n".join(L))

conds = sorted({r["cond"] for r in rows})
reps = sorted({r["rep"] for r in rows})
cmap = plt.get_cmap("viridis")
for kind in ("cdf", "ccdf"):
    fig, axs = plt.subplots(len(conds), len(reps), figsize=(5.0 * len(reps), 3.9 * len(conds)), sharex=True, sharey=True, squeeze=False)
    for i, cond in enumerate(conds):
        for j, rep in enumerate(reps):
            ax = axs[i][j]
            for r in d["runs"]:
                if r["condition"] != cond or r["repeat"] != rep:
                    continue
                s = np.sort(np.array(r["total_ms"]))
                y = np.arange(1, len(s) + 1) / len(s)
                yy = y if kind == "cdf" else (1.0 - y + 1.0 / len(s))
                ax.step(s, yy, where="post", color=cmap((r["threads"] - 1) / 7.0), lw=1.3, label=f"{r['threads']} thr")
            ax.axvline(SLO, color="k", ls="--", lw=1)
            ax.set_xscale("log")
            if kind == "ccdf":
                ax.set_yscale("log")
            ax.set_title(f"Condition {cond}, repeat {rep}")
            ax.grid(alpha=0.3, which="both")
            if i == len(conds) - 1:
                ax.set_xlabel("per-frame total latency (ms, log)")
            if j == 0:
                ax.set_ylabel("empirical CDF" if kind == "cdf" else "fraction slower than x")
    h, lab = axs[0][0].get_legend_handles_labels()
    order = sorted(range(len(lab)), key=lambda k: int(lab[k].split()[0]))
    fig.legend([h[k] for k in order] + [plt.Line2D([], [], color="k", ls="--")], [lab[k] for k in order] + ["60 ms"],
               loc="center right")
    fig.suptitle(
        f"{LABEL}: per-frame total latency, 1,000 timed frames per count"
        + (" (tail view)" if kind == "ccdf" else "")
    )
    fig.tight_layout(rect=(0, 0, 0.92, 0.96))
    fig.savefig(ROOT / "figures" / f"{kind}_small_multiples.png", dpi=160)
    plt.close(fig)

with open(ROOT / "figures" / "cdf_data.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["condition", "repeat", "threads", "rank", "latency_ms_sorted", "cdf"])
    for r in runs:
        s = np.sort(np.array(r["total_ms"]))
        for k, v in enumerate(s, start=1):
            w.writerow([r["condition"], r["repeat"], r["threads"], k, f"{v:.6f}", f"{k/len(s):.6f}"])
