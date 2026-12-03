"""Join phase 10 power samples to counts. Author: Arpan Bom. Date: 2026-12-02. Never invents values.

Baselines: bare idle = only the power logger running (no model, no CUDA context), services keep running;
resident idle = our driver process running with both TensorRT engines loaded (CUDA contexts open) and doing nothing.
Primary power for a count = mean of the tegrastats VIN samples whose arrival stamp falls in the timed loop.
Cross-check = mean of the direct VIN power sensor (ina238) samples in the same window.
"""
import json, re
from pathlib import Path
import numpy as np

B = Path(__file__).resolve().parent.parent


def load(path):
    tg, hw, meta = [], [], []
    for ln in Path(path).read_text().splitlines():
        k, t, p = ln.split("\t", 2)
        if k == "tg":
            m = {}
            for name in ("VDD_GPU", "VDD_CPU_SOC_MSS", "VIN_SYS_5V0", "VIN"):
                x = re.search(rf"\b{name} (\d+)mW/(\d+)mW", p)
                m[name] = int(x.group(1)) if x else None
            cf = re.search(r"CPU \[([^\]]*)\]", p)
            fr = [int(z.split("@")[1]) for z in cf.group(1).split(",") if "@" in z] if cf else []
            m["cpu_mhz_mean"] = float(np.mean(fr)) if fr else None
            tj = re.search(r"tj@([\d.]+)C", p); m["tj_c"] = float(tj.group(1)) if tj else None
            tg.append((float(t), m))
        elif k == "hw":
            hw.append((float(t), int(p) / 1e6))
        else:
            meta.append(ln)
    return tg, hw, meta


class Src:
    def __init__(self, path):
        self.tg, self.hw, self.meta = load(path)
        self.tgt = np.array([t for t, _ in self.tg]); self.hwt = np.array([t for t, _ in self.hw]); self.hwv = np.array([v for _, v in self.hw])

    def window(self, e0, e1):
        rows = [self.tg[j][1] for j in np.where((self.tgt >= e0) & (self.tgt <= e1))[0]]
        out = {"tg_n": len(rows)}
        for name in ("VIN", "VDD_GPU", "VDD_CPU_SOC_MSS", "VIN_SYS_5V0"):
            v = [r[name] for r in rows if r[name] is not None]
            out[name + "_W"] = float(np.mean(v)) / 1000.0 if v else None
        vin = [r["VIN"] for r in rows if r["VIN"] is not None]
        out["VIN_W_min"] = min(vin) / 1000.0 if vin else None
        out["VIN_W_max"] = max(vin) / 1000.0 if vin else None
        out["VIN_W_sd"] = float(np.std(vin)) / 1000.0 if vin else None
        out["cpu_mhz_mean"] = float(np.mean([r["cpu_mhz_mean"] for r in rows if r["cpu_mhz_mean"] is not None])) if rows else None
        out["tj_c_mean"] = float(np.mean([r["tj_c"] for r in rows if r["tj_c"] is not None])) if rows else None
        j = (self.hwt >= e0) & (self.hwt <= e1)
        out["hw_n"] = int(j.sum()); out["hw_VIN_W"] = float(self.hwv[j].mean()) if j.any() else None
        return out


main = Src(B / "raw/phase10_results_power.tsv")
res = json.loads((B / "raw/phase10_results.json").read_text())
bare_p = B / "raw/bare_idle.json"
bare = {}
if bare_p.exists():
    bs = Src(B / "raw/bare_idle.tsv")
    for w in json.loads(bare_p.read_text())["windows"]:
        r = bs.window(w["epoch_start"], w["epoch_end"]); r.update({"label": w["label"], "seconds": w["seconds"]}); bare[w["label"]] = r
resident = {}
for w in res["idle"]:
    r = main.window(w["epoch_start"], w["epoch_end"]); r.update({"label": w["label"], "seconds": w["seconds"], "cpu_pct": w["cpu_pct"]}); resident[w["label"]] = r
Pb = float(np.mean([v["VIN_W"] for v in bare.values()])) if bare else None
Hb = float(np.mean([v["hw_VIN_W"] for v in bare.values()])) if bare else None
Pr = float(np.mean([v["VIN_W"] for v in resident.values()])); Hr = float(np.mean([v["hw_VIN_W"] for v in resident.values()]))
rows = []
for r in res["runs"]:
    w = main.window(r["epoch_start"], r["epoch_end"]); wall = r["wall_s_timed"]; n = r["n"]; p = w["VIN_W"]; h = w["hw_VIN_W"]
    row = {"repeat": r["repeat"], "position": r["position"], "config": r["config"], "n": n, "wall_s": wall,
           "fps": r["fps_1_over_mean"], "mean_ms": r["total_mean_ms"], "p50_ms": r["total_p50_ms"], "p99_ms": r["total_p99_ms"], "max_ms": r["total_max_ms"],
           "power_W": p, "energy_total_J_per_frame": p * wall / n,
           "power_dyn_bare_W": p - Pb, "energy_dyn_bare_J_per_frame": (p - Pb) * wall / n,
           "power_dyn_resident_W": p - Pr, "energy_dyn_resident_J_per_frame": (p - Pr) * wall / n,
           "hw_power_W": h, "hw_energy_total_J_per_frame": h * wall / n, "hw_energy_dyn_bare_J_per_frame": (h - Hb) * wall / n,
           "settle_ok": r["settle"]["ok"], "cpu_pct_during": r["total_cpu_pct_during_timed"], "start_local": r["start_local"]}
    row.update({k: w[k] for k in ("tg_n", "hw_n", "VDD_GPU_W", "VDD_CPU_SOC_MSS_W", "VIN_SYS_5V0_W", "VIN_W_min", "VIN_W_max", "VIN_W_sd", "cpu_mhz_mean", "tj_c_mean")})
    rows.append(row)
dts = np.diff(main.tgt); hd = np.diff(main.hwt)
out = {"bare": bare, "resident": resident, "bare_W": Pb, "bare_hw_W": Hb, "resident_W": Pr, "resident_hw_W": Hr, "rows": rows,
       "tg_dt_median_s": float(np.median(dts)), "tg_dt_max_s": float(dts.max()), "hw_dt_median_s": float(np.median(hd)), "hw_dt_p99_s": float(np.percentile(hd, 99)),
       "n_tg": len(main.tg), "n_hw": len(main.hw)}
(B / "raw/energy_analysis.json").write_text(json.dumps(out, indent=1))
summ = {}
for c in ("cpu8", "trt_fp16", "trt_fp32"):
    rr = [x for x in rows if x["config"] == c]
    rg = lambda k: (min(x[k] for x in rr), max(x[k] for x in rr))
    summ[c] = {"n_counts": len(rr), **{k: rg(k) for k in ("power_W", "energy_total_J_per_frame", "energy_dyn_bare_J_per_frame", "energy_dyn_resident_J_per_frame", "fps", "p99_ms", "hw_power_W", "VDD_GPU_W", "VDD_CPU_SOC_MSS_W", "VIN_SYS_5V0_W")}}
(B / "raw/energy_summary.json").write_text(json.dumps(summ, indent=1))
print("bare", {k: (round(v["VIN_W"], 3), round(v["hw_VIN_W"], 3), round(v["VDD_GPU_W"], 2), v["tg_n"]) for k, v in bare.items()}, "mean", Pb, Hb)
print("resident", Pr, Hr)
for x in rows:
    print(f"rep{x['repeat']} {x['config']:8s} W={x['power_W']:.2f} hw={x['hw_power_W']:.2f} wall={x['wall_s']:.2f} J/f={x['energy_total_J_per_frame']:.3f} dynB={x['energy_dyn_bare_J_per_frame']:.3f} dynR={x['energy_dyn_resident_J_per_frame']:.3f} fps={x['fps']:.2f} p99={x['p99_ms']:.2f}")
