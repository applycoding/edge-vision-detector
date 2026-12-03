"""Analysis for the phase 12 locked-clock round (paper 01). Author: Arpan Bom. Date: 2026-12-02.
Reads raw/phase12_*_results.json and the *_clockpower.tsv logs, joins clock/power samples to each timed loop by epoch,
and writes raw/analysis.json and raw/analysis_tables.md. Nothing is invented: every number comes from the raw files."""
import json, re, sys, statistics as st
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "raw"
P9 = ROOT.parent / "thor_unlocked"


class Log:
    def __init__(self, path):
        self.fq_t, self.fq = [], []
        self.hw_t, self.hw = [], []
        self.tg_t, self.tg = [], []
        self.meta = None
        for line in open(path, encoding="utf-8"):
            p = line.rstrip("\n").split("\t", 2)
            if len(p) < 3: continue
            k, t = p[0], float(p[1])
            if k == "fq":
                v = [float(x) for x in p[2].split(",")]
                self.fq_t.append(t); self.fq.append(v)
            elif k == "hw":
                try: v = float(p[2]) / 1e6
                except ValueError: continue
                if v > 0: self.hw_t.append(t); self.hw.append(v)
            elif k == "tg":
                tj = re.search(r"tj@([\d.]+)C", p[2]); cpu = re.search(r"CPU \[([^\]]*)\]", p[2])
                mhz = [float(x) for x in re.findall(r"@(\d+)", cpu.group(1))] if cpu else []
                vin = re.search(r"\bVIN (\d+)mW", p[2])
                self.tg_t.append(t); self.tg.append({"tj": float(tj.group(1)) if tj else None, "mhz": mhz, "vin": float(vin.group(1)) / 1000 if vin else None})
            elif k == "meta": self.meta = p[2]
        self.fq_t = np.array(self.fq_t); self.fq = np.array(self.fq)
        self.hw_t = np.array(self.hw_t); self.hw = np.array(self.hw)
        self.tg_t = np.array(self.tg_t)

    def window(self, e0, e1):
        o = {}
        i = (self.fq_t >= e0) & (self.fq_t <= e1)
        f = self.fq[i]
        o["fq_n"] = int(i.sum())
        if len(f):
            cpu = f[:, :14] / 1000.0  # MHz
            o["cpu_mhz_mean"] = float(cpu.mean()); o["cpu_mhz_min"] = float(cpu.min()); o["cpu_mhz_max"] = float(cpu.max())
            o["cpu_frac_below_2601"] = float((cpu < 2600.5).mean())
            for j, nme in ((14, "gpc"), (15, "nvd"), (16, "emc")):
                c = f[:, j] / 1e6
                o[f"{nme}_mhz_mean"] = float(c.mean()); o[f"{nme}_mhz_min"] = float(c.min()); o[f"{nme}_mhz_max"] = float(c.max())
        h = self.hw[(self.hw_t >= e0) & (self.hw_t <= e1)]
        o["hw_n"] = int(len(h))
        if len(h): o["vin_w_mean"] = float(h.mean()); o["vin_w_max"] = float(h.max())
        idx = np.where((self.tg_t >= e0) & (self.tg_t <= e1))[0]
        o["tg_n"] = int(len(idx))
        if len(idx):
            tj = [self.tg[k]["tj"] for k in idx if self.tg[k]["tj"] is not None]
            if tj: o["tj_c_mean"] = float(np.mean(tj)); o["tj_c_max"] = float(np.max(tj))
            mh = [np.mean(self.tg[k]["mhz"]) for k in idx if self.tg[k]["mhz"]]
            if mh: o["tg_cpu_mhz_mean"] = float(np.mean(mh))
        return o


def pick(rows, budget):
    el = [r for r in rows if r["total_p99_ms"] < budget]
    if not el: return None
    return max(el, key=lambda r: r["fps_1_over_mean"])


def slim(r, extra=()):
    keys = ["condition", "repeat", "position", "total_mean_ms", "fps_1_over_mean", "total_p50_ms", "total_p95_ms", "total_p99_ms", "total_max_ms",
            "infer_mean_ms", "pre_mean_ms", "post_mean_ms", "wall_s_timed", "total_cpu_pct_during_timed", "threads", "precision"] + list(extra)
    return {k: r[k] for k in keys if k in r}


def main():
    out = {"cpu": [], "trt": []}
    cpu_p = RAW / "phase12_cpu_results.json"; trt_p = RAW / "phase12_trt_results.json"
    cpu = json.loads(cpu_p.read_text()) if cpu_p.exists() else None
    trt = json.loads(trt_p.read_text()) if trt_p.exists() else None
    md = []
    # ---------------- CPU
    if cpu:
        L = Log(next(RAW.glob("phase12_cpu_results_clockpower.tsv")))
        for r in cpu["runs"]:
            w = L.window(r["epoch_start"], r["epoch_end"])
            d = slim(r, ("os_threads_gained_by_session", "os_threads_after_loop", "os_threads_before_session", "intra_op_option", "new_thread_comms"))
            d["settle_ok"] = r["settle"]["ok"]; d["settle_wait_s"] = r["settle"]["wait_s"]; d["settle_avg_cpu"] = r["settle"]["final_avg_cpu_pct_10s"]
            d["burner_alive"] = r.get("burner_alive"); d["clock"] = w
            out["cpu"].append(d)
        out["cpu_meta"] = {k: cpu[k] for k in ("seed", "orders", "started_local", "finished_local", "stopped_reason", "conditions") if k in cpu}
        runs = out["cpu"]
        md.append(f"## CPU provider sweep, clocks locked: {len(runs)} of 90 counts, stopped_reason={cpu['stopped_reason']}\n")
        for cond in ("A", "B"):
            for rep in (1, 2, 3):
                rr = sorted([r for r in runs if r["condition"] == cond and r["repeat"] == rep], key=lambda r: r["threads"])
                if not rr: continue
                md.append(f"### {cond}{rep} (order of counts: {cpu['orders'][cond][rep-1]})\n")
                md.append("| threads | pos | mean FPS | p50 ms | p95 ms | p99 ms | max ms | VIN W | CPU MHz mean (min) | GPU gpc MHz mean | EMC MHz mean | Tj max C |")
                md.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
                for r in rr:
                    c = r["clock"]
                    md.append(f"| {r['threads']}{' (default)' if r['threads']==0 else ''} | {r['position']} | {r['fps_1_over_mean']:.2f} | {r['total_p50_ms']:.2f} | {r['total_p95_ms']:.2f} | {r['total_p99_ms']:.2f} | {r['total_max_ms']:.2f} | {c.get('vin_w_mean', float('nan')):.1f} | {c.get('cpu_mhz_mean', float('nan')):.0f} ({c.get('cpu_mhz_min', float('nan')):.0f}) | {c.get('gpc_mhz_mean', float('nan')):.0f} | {c.get('emc_mhz_mean', float('nan')):.0f} | {c.get('tj_c_max', float('nan')):.1f} |")
                md.append("")
        # rule picks
        md.append("### Rule picks (highest mean FPS among counts 1..14 with p99 below the budget; default count 0 reported separately)\n")
        md.append("| cond rep | pick @60 ms | FPS | p99 | pick @33 ms | FPS | p99 | best explicit by mean FPS | FPS | p99 | default (0) FPS | default p99 | default / best FPS |")
        md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        picks = []
        for cond in ("A", "B"):
            for rep in (1, 2, 3):
                rr = [r for r in runs if r["condition"] == cond and r["repeat"] == rep]
                ex = [r for r in rr if r["threads"] != 0]
                d0 = [r for r in rr if r["threads"] == 0]
                if not ex: continue
                p60, p33 = pick(ex, 60), pick(ex, 33)
                best = max(ex, key=lambda r: r["fps_1_over_mean"])
                d = d0[0] if d0 else None
                f = lambda p: ("none", "", "") if p is None else (str(p["threads"]), f"{p['fps_1_over_mean']:.2f}", f"{p['total_p99_ms']:.2f}")
                a, b = f(p60), f(p33)
                md.append(f"| {cond}{rep} | {a[0]} | {a[1]} | {a[2]} | {b[0]} | {b[1]} | {b[2]} | {best['threads']} | {best['fps_1_over_mean']:.2f} | {best['total_p99_ms']:.2f} | " + (f"{d['fps_1_over_mean']:.2f} | {d['total_p99_ms']:.2f} | {d['fps_1_over_mean']/best['fps_1_over_mean']:.3f}" if d else "n/a | n/a | n/a") + " |")
                picks.append({"cond": cond, "rep": rep, "pick60": None if p60 is None else p60["threads"], "pick33": None if p33 is None else p33["threads"],
                              "best_explicit": best["threads"], "default_fps": d and d["fps_1_over_mean"], "best_fps": best["fps_1_over_mean"]})
                # also picks including default as candidate
        out["picks"] = picks
        md.append("")
        # what ORT used for default
        md.append("### What ONNX Runtime used (OS threads gained when the session was created; intra_op option as set)\n")
        md.append("| threads option | OS threads gained (min..max over counts) | new thread names (first count) |")
        md.append("|---|---|---|")
        byt = defaultdict(list)
        for r in runs: byt[r["threads"]].append(r)
        for t in sorted(byt):
            g = [r["os_threads_gained_by_session"] for r in byt[t]]
            md.append(f"| {t} | {min(g)}..{max(g)} | {byt[t][0].get('new_thread_comms')} |")
        md.append("")
        # clock stats per count (aggregated per thread count and condition)
        md.append("### Clock stats per thread count (mean over the 3 repeats of the per-count means; min/max over all samples)\n")
        md.append("| cond | threads | CPU MHz mean | CPU MHz min | CPU MHz max | frac of core-samples below 2601 | GPU gpc MHz mean (min..max) | EMC MHz mean (min..max) | VIN W mean | Tj max C |")
        md.append("|---|---|---|---|---|---|---|---|---|---|")
        for cond in ("A", "B"):
            for t in sorted(byt):
                rr = [r for r in byt[t] if r["condition"] == cond]
                if not rr: continue
                g = lambda k: [r["clock"][k] for r in rr if k in r["clock"]]
                m = lambda k: float(np.mean(g(k))) if g(k) else float("nan")
                md.append(f"| {cond} | {t} | {m('cpu_mhz_mean'):.0f} | {min(g('cpu_mhz_min')):.0f} | {max(g('cpu_mhz_max')):.0f} | {m('cpu_frac_below_2601'):.4f} | {m('gpc_mhz_mean'):.0f} ({min(g('gpc_mhz_min')):.0f}..{max(g('gpc_mhz_max')):.0f}) | {m('emc_mhz_mean'):.0f} ({min(g('emc_mhz_min')):.0f}..{max(g('emc_mhz_max')):.0f}) | {m('vin_w_mean'):.1f} | {max(g('tj_c_max')):.1f} |")
        md.append("")
        # comparison with unlocked 5.13
        un = json.loads((P9 / "raw" / "phase9_results.json").read_text())["runs"]
        md.append("### Locked (phase 12) versus unlocked (Section 5.13 round), threads 1..8; mean FPS and p99 are the min..max over the 3 repeats\n")
        md.append("| cond | threads | unlocked FPS | locked FPS | locked / unlocked (mean of repeats) | unlocked p99 ms | locked p99 ms |")
        md.append("|---|---|---|---|---|---|---|")
        cmp_ = []
        for cond in ("A", "B"):
            for t in range(1, 9):
                u = [r for r in un if r["condition"] == cond and r["threads"] == t]
                l = [r for r in runs if r["condition"] == cond and r["threads"] == t]
                if not u or not l: continue
                uf = [r["fps_1_over_mean"] for r in u]; lf = [r["fps_1_over_mean"] for r in l]
                up = [r["total_p99_ms"] for r in u]; lp = [r["total_p99_ms"] for r in l]
                ratio = np.mean(lf) / np.mean(uf)
                md.append(f"| {cond} | {t} | {min(uf):.2f}..{max(uf):.2f} | {min(lf):.2f}..{max(lf):.2f} | {ratio:.3f} | {min(up):.2f}..{max(up):.2f} | {min(lp):.2f}..{max(lp):.2f} |")
                cmp_.append({"cond": cond, "threads": t, "unlocked_fps": uf, "locked_fps": lf, "ratio": float(ratio), "unlocked_p99": up, "locked_p99": lp})
        out["cmp_unlocked_cpu"] = cmp_
        md.append("")
        md.append("Unlocked rule picks (Section 5.13 round, counts 1..8 only), from the raw file:\n")
        for cond in ("A", "B"):
            for rep in (1, 2, 3):
                rr = [r for r in un if r["condition"] == cond and r["repeat"] == rep]
                p60 = pick(rr, 60); p33 = pick(rr, 33)
                md.append(f"- {cond}{rep}: @60 ms -> {'none' if p60 is None else p60['threads']}; @33 ms -> {'none' if p33 is None else p33['threads']}")
        md.append("")
        # outlier flags
        md.append("### Outlier and quality flags\n")
        fl = []
        for r in runs:
            lab = f"{r['condition']}{r['repeat']} t{r['threads']}"
            if r["total_max_ms"] > 3 * r["total_p99_ms"] and r["total_max_ms"] > 100: fl.append(f"{lab}: max {r['total_max_ms']:.1f} ms is more than 3x p99 {r['total_p99_ms']:.1f} ms")
            if not r["settle_ok"]: fl.append(f"{lab}: settle did not reach threshold (waited {r['settle_wait_s']:.0f} s, avg {r['settle_avg_cpu']})")
            if r.get("burner_alive") is False: fl.append(f"{lab}: burner not alive after count")
            if r["clock"].get("cpu_frac_below_2601", 0) > 0.01: fl.append(f"{lab}: {100*r['clock']['cpu_frac_below_2601']:.1f}% of CPU core-samples below 2601 MHz (min {r['clock']['cpu_mhz_min']:.0f})")
            if r["clock"].get("gpc_mhz_min", 1575) not in (0.0,) and r["clock"].get("gpc_mhz_min", 1575) < 1574: fl.append(f"{lab}: GPU gpc below 1575 MHz (min {r['clock']['gpc_mhz_min']:.0f})")
            if r["clock"].get("emc_mhz_min", 4266) < 4265: fl.append(f"{lab}: EMC below 4266 MHz (min {r['clock']['emc_mhz_min']:.0f})")
        for t in sorted(byt):
            for cond in ("A", "B"):
                rr = [r for r in byt[t] if r["condition"] == cond]
                if len(rr) >= 2:
                    ps = [r["total_p99_ms"] for r in rr]
                    if max(ps) > 1.5 * min(ps): fl.append(f"{cond} t{t}: p99 differs across repeats by more than 1.5x ({', '.join(f'{p:.1f}' for p in ps)} ms)")
        md += [f"- {x}" for x in fl] if fl else ["- none flagged by these rules"]
        md.append("")
        out["flags_cpu"] = fl
    # ---------------- TRT
    if trt:
        L = Log(next(RAW.glob("phase12_trt_results_clockpower.tsv")))
        for r in trt["runs"]:
            d = slim(r); d["order"] = r["order"]; d["clock"] = L.window(r["epoch_start"], r["epoch_end"])
            d["settle_ok"] = r["settle"]["ok"]; d["burner_alive"] = r.get("burner_alive")
            out["trt"].append(d)
        out["trt_meta"] = {k: trt[k] for k in ("seed", "orders", "order_rule", "started_local", "finished_local", "stopped_reason", "conditions") if k in trt}
        tr = out["trt"]
        md.append(f"## TensorRT, clocks locked: {len(tr)} of 12 counts, stopped_reason={trt['stopped_reason']}\n")
        md.append("| cond rep | pos | precision | mean FPS | p50 ms | p95 ms | p99 ms | max ms | infer mean ms | pre mean ms | post mean ms | VIN W | GPU gpc MHz mean (min..max) | EMC MHz mean | CPU MHz mean (min) | Tj max C |")
        md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in tr:
            c = r["clock"]
            md.append(f"| {r['condition']}{r['repeat']} | {r['position']} | {r['precision']} | {r['fps_1_over_mean']:.2f} | {r['total_p50_ms']:.2f} | {r['total_p95_ms']:.2f} | {r['total_p99_ms']:.2f} | {r['total_max_ms']:.2f} | {r['infer_mean_ms']:.2f} | {r['pre_mean_ms']:.2f} | {r['post_mean_ms']:.2f} | {c.get('vin_w_mean', float('nan')):.1f} | {c.get('gpc_mhz_mean', float('nan')):.0f} ({c.get('gpc_mhz_min', float('nan')):.0f}..{c.get('gpc_mhz_max', float('nan')):.0f}) | {c.get('emc_mhz_mean', float('nan')):.0f} | {c.get('cpu_mhz_mean', float('nan')):.0f} ({c.get('cpu_mhz_min', float('nan')):.0f}) | {c.get('tj_c_max', float('nan')):.1f} |")
        md.append("")
        md.append("### Precision order effect (mean FPS by precision, position, and condition)\n")
        md.append("| cond | precision | first-in-repeat FPS (list) | second-in-repeat FPS (list) | mean first | mean second |")
        md.append("|---|---|---|---|---|---|")
        for cond in ("A", "B"):
            for p in ("fp16", "fp32"):
                f1 = [r["fps_1_over_mean"] for r in tr if r["condition"] == cond and r["precision"] == p and r["position"] == 1]
                f2 = [r["fps_1_over_mean"] for r in tr if r["condition"] == cond and r["precision"] == p and r["position"] == 2]
                if f1 or f2:
                    md.append(f"| {cond} | {p} | {', '.join(f'{x:.2f}' for x in f1)} | {', '.join(f'{x:.2f}' for x in f2)} | {np.mean(f1) if f1 else float('nan'):.2f} | {np.mean(f2) if f2 else float('nan'):.2f} |")
        for p in ("fp16", "fp32"):
            f1 = [r["fps_1_over_mean"] for r in tr if r["precision"] == p and r["position"] == 1]
            f2 = [r["fps_1_over_mean"] for r in tr if r["precision"] == p and r["position"] == 2]
            md.append(f"| A+B | {p} | {', '.join(f'{x:.2f}' for x in f1)} | {', '.join(f'{x:.2f}' for x in f2)} | {np.mean(f1) if f1 else float('nan'):.2f} | {np.mean(f2) if f2 else float('nan'):.2f} |")
        md.append("")
        un = json.loads((P9 / "tensorrt_gpu" / "raw" / "phase9_trt_results.json").read_text())["runs"]
        md.append("### Locked (phase 12) versus unlocked (Section 5.14 round), mean FPS / p99 ms, min..max over 3 repeats; unlocked first-position precision per repeat shown\n")
        md.append("| cond | precision | unlocked FPS | locked FPS | locked/unlocked | unlocked p99 | locked p99 | unlocked infer mean ms | locked infer mean ms |")
        md.append("|---|---|---|---|---|---|---|---|---|")
        for cond in ("A", "B"):
            for p in ("fp16", "fp32"):
                u = [r for r in un if r["condition"] == cond and r["precision"] == p]
                l = [r for r in tr if r["condition"] == cond and r["precision"] == p]
                if not u or not l: continue
                uf = [r["fps_1_over_mean"] for r in u]; lf = [r["fps_1_over_mean"] for r in l]
                ui = [float(np.mean(r["infer_ms"])) for r in u]; li = [r["infer_mean_ms"] for r in l]
                md.append(f"| {cond} | {p} | {min(uf):.2f}..{max(uf):.2f} | {min(lf):.2f}..{max(lf):.2f} | {np.mean(lf)/np.mean(uf):.3f} | {min(r['total_p99_ms'] for r in u):.2f}..{max(r['total_p99_ms'] for r in u):.2f} | {min(r['total_p99_ms'] for r in l):.2f}..{max(r['total_p99_ms'] for r in l):.2f} | {min(ui):.2f}..{max(ui):.2f} | {min(li):.2f}..{max(li):.2f} |")
        md.append("")
        md.append("Unlocked TRT order per repeat: " + "; ".join(f"{c}: {[r['order'] for r in un if r['condition']==c and r['position']==1]}" for c in ('A', 'B')) + "\n")
        fl = []
        for r in tr:
            lab = f"{r['condition']}{r['repeat']} {r['precision']}"
            if r["total_max_ms"] > 3 * r["total_p99_ms"] and r["total_max_ms"] > 50: fl.append(f"{lab}: max {r['total_max_ms']:.1f} ms is more than 3x p99 {r['total_p99_ms']:.1f} ms")
            if not r["settle_ok"]: fl.append(f"{lab}: settle did not reach threshold")
            if r["clock"].get("cpu_frac_below_2601", 0) > 0.01: fl.append(f"{lab}: {100*r['clock']['cpu_frac_below_2601']:.1f}% of CPU core-samples below 2601 MHz")
            if r["clock"].get("gpc_mhz_min", 1575) < 1574: fl.append(f"{lab}: GPU gpc below 1575 MHz at some samples (min {r['clock']['gpc_mhz_min']:.0f}); note 0 means rail idle")
        md.append("### TRT flags\n"); md += [f"- {x}" for x in fl] if fl else ["- none flagged by these rules"]
        out["flags_trt"] = fl
    (RAW / "analysis.json").write_text(json.dumps(out, indent=1))
    (RAW / "analysis_tables.md").write_text("\n".join(md) + "\n")
    print("\n".join(md)[:6000])


if __name__ == "__main__":
    main()
