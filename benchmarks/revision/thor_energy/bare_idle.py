"""Bare idle baseline for the phase 10 energy round. Author: Arpan Bom. Date: 2026-12-02.
Starts only power_logger.py (no model, no CUDA context, no benchmark) and waits; records epoch windows."""
import json, signal, subprocess, sys, time
from pathlib import Path
here = Path(__file__).resolve().parent
out = Path(sys.argv[1]); n = int(sys.argv[2]); sec = float(sys.argv[3])
lg = subprocess.Popen([sys.executable, str(here / "power_logger.py"), "--out", str(out.with_suffix(".tsv"))])
wins = []
try:
    time.sleep(4.0)
    for i in range(n):
        e0 = time.time(); time.sleep(sec); e1 = time.time()
        wins.append({"label": f"bare_idle_{i+1}", "epoch_start": e0, "epoch_end": e1, "seconds": e1 - e0})
        time.sleep(3.0)
finally:
    lg.send_signal(signal.SIGTERM); lg.wait(timeout=15)
    out.write_text(json.dumps({"windows": wins, "logger_rc": lg.returncode, "started_local": time.strftime("%Y-%m-%d %H:%M:%S")}))
