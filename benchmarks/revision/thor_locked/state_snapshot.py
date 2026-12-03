"""Read-only clock and governor snapshot (no writes). Author: Arpan Bom. Date: 2026-12-02."""
import glob, json, os, subprocess, sys, time
def rd(p):
    try:
        return open(p).read().strip()
    except OSError:
        return None
s = {"t_local": time.strftime("%Y-%m-%d %H:%M:%S"), "epoch": time.time()}
try:
    s["nvpmodel_q"] = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True, timeout=15).stdout.strip().replace("\n", " | ")
except Exception as e:
    s["nvpmodel_q"] = f"err {e}"
cpus = sorted(glob.glob("/sys/devices/system/cpu/cpu[0-9]*"), key=lambda p: int(p.rsplit("cpu", 1)[1]))
s["cpu"] = {os.path.basename(c): {k: rd(f"{c}/cpufreq/{f}") for k, f in (("governor", "scaling_governor"), ("cur_khz", "scaling_cur_freq"), ("min_khz", "scaling_min_freq"), ("max_khz", "scaling_max_freq"))} | {"online": rd(f"{c}/online")} for c in cpus}
s["devfreq"] = {os.path.basename(d): {k: rd(f"{d}/{k}") for k in ("governor", "cur_freq", "min_freq", "max_freq", "available_governors")} for d in sorted(glob.glob("/sys/class/devfreq/*"))}
print(json.dumps(s, indent=1))
