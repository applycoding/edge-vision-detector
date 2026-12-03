"""Board power logger for the phase 10 Thor energy round, paper 01. Author: Arpan Bom.

Runs two independent read-only sources and stamps every sample with time.time() on arrival:
  tg: one line per tegrastats sample (stdbuf -oL tegrastats --interval N); the raw line is kept, and
      the rails VDD_GPU, VDD_CPU_SOC_MSS, VIN_SYS_5V0 and VIN are parsed later (mW, instantaneous/average).
  hw: direct read of the VIN power sensor (ina238 power1_input, microwatts) every --hw-ms.
No setting is written. SIGTERM stops both sources and the tegrastats child.
"""
import argparse, os, signal, subprocess, sys, threading, time

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--tg-ms", type=int, default=100)
ap.add_argument("--hw-ms", type=int, default=25)
a = ap.parse_args()

stop = threading.Event()
lock = threading.Lock()
f = open(a.out, "w", encoding="utf-8", buffering=1)
child = None


def find_ina238():
    base = "/sys/class/hwmon"
    for h in sorted(os.listdir(base)):
        try:
            if open(f"{base}/{h}/name").read().strip() == "ina238":
                return f"{base}/{h}/power1_input"
        except OSError:
            continue
    return None


def hw_loop(path):
    period = a.hw_ms / 1000.0
    nxt = time.perf_counter()
    while not stop.is_set():
        try:
            with open(path) as g:
                v = g.read().strip()
            t = time.time()
            with lock:
                f.write(f"hw\t{t:.4f}\t{v}\n")
        except OSError:
            pass
        nxt += period
        d = nxt - time.perf_counter()
        if d > 0:
            time.sleep(d)
        else:
            nxt = time.perf_counter()


def on_term(*_):
    stop.set()
    if child is not None:
        try:
            child.terminate()
        except Exception:
            pass


signal.signal(signal.SIGTERM, on_term)
signal.signal(signal.SIGINT, on_term)
hp = find_ina238()
with lock:
    f.write(f"meta\t{time.time():.4f}\ttg_interval_ms={a.tg_ms} hw_interval_ms={a.hw_ms} hw_path={'ina238' if hp else 'none'}\n")
if hp:
    threading.Thread(target=hw_loop, args=(hp,), daemon=True).start()
child = subprocess.Popen(["stdbuf", "-oL", "tegrastats", "--interval", str(a.tg_ms)], stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True, bufsize=1)
try:
    for line in child.stdout:
        t = time.time()
        with lock:
            f.write(f"tg\t{t:.4f}\t{line.rstrip()}\n")
        if stop.is_set():
            break
finally:
    stop.set()
    try:
        child.terminate(); child.wait(timeout=5)
    except Exception:
        try:
            child.kill()
        except Exception:
            pass
    with lock:
        f.write(f"end\t{time.time():.4f}\tdone\n")
    f.close()
