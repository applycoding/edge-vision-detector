"""Clock and power logger for the phase 12 locked-clock round, paper 01. Author: Arpan Bom. Date: 2026-12-02.
Read-only sources, every sample stamped with time.time() on arrival:
  tg: tegrastats (stdbuf -oL, --interval N ms) raw line (rails and per-core CPU frequency)
  hw: direct VIN power monitor (hwmon power1_input, microwatts) every --hw-ms
  fq: sysfs current frequency every --fq-ms: cpu0..cpuN scaling_cur_freq (kHz), then devfreq cur_freq (Hz) of
      gpu-gpc-0, gpu-nvd-0 and bwmgr (EMC). Missing files are written as -1.
No setting is written. SIGTERM stops everything."""
import argparse, glob, os, signal, subprocess, threading, time
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--tg-ms", type=int, default=100)
ap.add_argument("--hw-ms", type=int, default=25)
ap.add_argument("--fq-ms", type=int, default=100)
a = ap.parse_args()
stop = threading.Event(); lock = threading.Lock()
f = open(a.out, "w", encoding="utf-8", buffering=1)
child = None


def w(line):
    with lock:
        f.write(line + "\n")


def find_hwmon(name):
    for h in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        try:
            if open(h + "/name").read().strip() == name:
                return h
        except OSError:
            pass


def rd(p):
    try:
        with open(p) as g:
            return g.read().strip()
    except OSError:
        return "-1"


def loop(period, fn):
    nxt = time.perf_counter()
    while not stop.is_set():
        fn()
        nxt += period
        d = nxt - time.perf_counter()
        if d > 0:
            time.sleep(d)
        else:
            nxt = time.perf_counter()


hw = find_hwmon("ina238")
cpus = sorted(glob.glob("/sys/devices/system/cpu/cpu[0-9]*"), key=lambda p: int(p.rsplit("cpu", 1)[1]))
cpu_files = [c + "/cpufreq/scaling_cur_freq" for c in cpus]
dev = {}
for d in glob.glob("/sys/class/devfreq/*"):
    n = os.path.basename(d)
    if n in ("gpu-gpc-0", "gpu-nvd-0", "bwmgr"):
        dev[n] = d + "/cur_freq"
dev_files = [dev.get(k) for k in ("gpu-gpc-0", "gpu-nvd-0", "bwmgr")]


def hw_tick():
    if hw:
        v = rd(hw + "/power1_input"); w(f"hw\t{time.time():.4f}\t{v}")


def fq_tick():
    vals = [rd(p) for p in cpu_files] + [rd(p) if p else "-1" for p in dev_files]
    w(f"fq\t{time.time():.4f}\t" + ",".join(vals))


def on_term(*_):
    stop.set()
    if child is not None:
        try: child.terminate()
        except Exception: pass


signal.signal(signal.SIGTERM, on_term); signal.signal(signal.SIGINT, on_term)
w(f"meta\t{time.time():.4f}\ttg_ms={a.tg_ms} hw_ms={a.hw_ms} fq_ms={a.fq_ms} ncpu={len(cpu_files)} fq_cols=cpu0..cpu{len(cpu_files)-1},gpu-gpc-0,gpu-nvd-0,bwmgr")
threading.Thread(target=loop, args=(a.hw_ms / 1000.0, hw_tick), daemon=True).start()
threading.Thread(target=loop, args=(a.fq_ms / 1000.0, fq_tick), daemon=True).start()
child = subprocess.Popen(["stdbuf", "-oL", "tegrastats", "--interval", str(a.tg_ms)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
try:
    for line in child.stdout:
        w(f"tg\t{time.time():.4f}\t{line.rstrip()}")
        if stop.is_set(): break
finally:
    stop.set()
    try: child.terminate(); child.wait(timeout=5)
    except Exception:
        try: child.kill()
        except Exception: pass
    w(f"end\t{time.time():.4f}\tdone"); f.close()
