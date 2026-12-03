#!/usr/bin/env bash
# Run one VM 1,000-frame protocol: quiet wait, stress-ng, two-pass calibration, band, driver.
# Author: Arpan Bom. Date: 2026-12-02.
# Usage: run_protocol.sh --root DIR --model PATH --counts LIST --seed SEED --tag TAG --out-json PATH --deadline-min N
set -euo pipefail

PY=${PYTHON:-python3}
STRESS_CMD="stress-ng --cpu 1 --cpu-method int64 --oom-avoid --timeout 2h --metrics-brief"
STRESS_PID=""
ROOT=""
MODEL=""
COUNTS=""
SEED=""
TAG=""
OUT_JSON=""
DEADLINE_MIN=90

while [[ $# -gt 0 ]]; do
  case "$1" in
    --root) ROOT="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --counts) COUNTS="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --tag) TAG="$2"; shift 2 ;;
    --out-json) OUT_JSON="$2"; shift 2 ;;
    --deadline-min) DEADLINE_MIN="$2"; shift 2 ;;
    *) echo "unknown arg $1"; exit 2 ;;
  esac
done

[[ -n "$ROOT" && -n "$MODEL" && -n "$COUNTS" && -n "$SEED" && -n "$TAG" && -n "$OUT_JSON" ]]
SCRIPTS="$ROOT/scripts"
LOGS="$ROOT/logs"
CAL="$LOGS/calibration"
mkdir -p "$CAL" "$ROOT/raw"

cleanup() {
  rc=$?
  if [[ -n "${STRESS_PID}" ]]; then
    if kill -0 "$STRESS_PID" 2>/dev/null; then
      echo "cleanup: stopping stress-ng pid=$STRESS_PID $(date '+%Y-%m-%d %H:%M:%S %Z')" | tee -a "$LOGS/stress_stopped.txt"
      kill "$STRESS_PID" 2>/dev/null || true
      for i in 1 2 3 4 5 6 7 8 9 10; do
        kill -0 "$STRESS_PID" 2>/dev/null || break
        sleep 1
      done
      if kill -0 "$STRESS_PID" 2>/dev/null; then
        kill -9 "$STRESS_PID" 2>/dev/null || true
      fi
    fi
  fi
  date '+%Y-%m-%d %H:%M:%S %Z' >> "$LOGS/stress_stopped.txt"
  pgrep -a stress-ng > "$LOGS/pgrep_stress_after.txt" || echo "none" > "$LOGS/pgrep_stress_after.txt"
  pgrep -a phase6_one_count_per_settle > "$LOGS/pgrep_driver_after.txt" || echo "none" > "$LOGS/pgrep_driver_after.txt"
  exit $rc
}
trap cleanup EXIT INT TERM

# Record CPU and env
{
  date
  cat /proc/loadavg
  echo -n "pgrep stress-ng: "
  pgrep -a stress-ng || echo none
  lscpu | grep -E 'CPU\(s\)|Model name|Thread|Core|Hypervisor'
  "$PY" - <<'E'
import sys, onnxruntime, cv2, numpy, matplotlib
print(sys.version)
print("onnxruntime", onnxruntime.__version__)
print("cv2", cv2.__version__)
print("matplotlib", matplotlib.__version__)
print("numpy", numpy.__version__)
E
} > "$ROOT/raw/cpu_and_env.txt"

# Wait up to 15 minutes for load_1 to be under 2.0, then record a 30 s baseline
echo "QUIET wait start $(date '+%Y-%m-%d %H:%M:%S %Z') load=$(cat /proc/loadavg)" | tee "$LOGS/quiet_wait.txt"
quiet_deadline=$(( $(date +%s) + 900 ))
while true; do
  l1=$(awk '{print $1}' /proc/loadavg)
  echo "QUIET sample $(date '+%Y-%m-%d %H:%M:%S %Z') load=$(cat /proc/loadavg)" | tee -a "$LOGS/quiet_wait.txt"
  awk -v l="$l1" 'BEGIN{exit !(l+0 < 2.0)}' && break
  if [[ $(date +%s) -ge $quiet_deadline ]]; then
    echo "QUIET giving up after 15 min, proceeding with current load" | tee -a "$LOGS/quiet_wait.txt"
    break
  fi
  sleep 15
done

# 30 s pre-stress baseline
"$PY" - "$ROOT/raw/baseline_before_stress.json" <<'E'
import json, time, sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]).resolve().parent.parent / "scripts") if False else "")
# standalone
import os
def loadavg():
    with open("/proc/loadavg") as f:
        a,b,c,rest=f.read().split()[:4]
    return {"load_1":float(a),"load_5":float(b),"load_15":float(c),"runnable":rest}
samples=[]
t0=time.monotonic()
while time.monotonic()-t0 < 30:
    samples.append({"t_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "elapsed_s": time.monotonic()-t0, "load": loadavg()})
    time.sleep(5)
samples.append({"t_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "elapsed_s": time.monotonic()-t0, "load": loadavg()})
xs=[s["load"]["load_1"] for s in samples]
out={"author":"Arpan Bom","window_s":30,"samples":samples,
     "load_1_mean": sum(xs)/len(xs), "load_1_min": min(xs), "load_1_max": max(xs),
     "final": samples[-1]["load"]}
Path(sys.argv[1]).write_text(json.dumps(out, indent=2))
print("BASELINE mean=%.3f min=%.2f max=%.2f final=%.2f"%(out["load_1_mean"], out["load_1_min"], out["load_1_max"], out["final"]["load_1"]))
E

# Confirm no other stress-ng
if pgrep -a stress-ng > "$LOGS/pgrep_stress_before.txt"; then
  echo "REFUSING to start: stress-ng already running" | tee "$LOGS/refused.txt"
  cat "$LOGS/pgrep_stress_before.txt"
  exit 3
else
  echo "none" > "$LOGS/pgrep_stress_before.txt"
fi

# Start stress-ng (same command as phase 6)
date '+%Y-%m-%d %H:%M:%S %Z' > "$LOGS/stress_started.txt"
# shellcheck disable=SC2086
$STRESS_CMD > "$LOGS/stress-ng.out" 2>&1 &
STRESS_PID=$!
echo "$STRESS_PID" > "$LOGS/stress_pid.txt"
echo "STRESS started pid=$STRESS_PID $(date '+%Y-%m-%d %H:%M:%S %Z')" | tee "$LOGS/protocol_start_local.txt"
sleep 2
if ! kill -0 "$STRESS_PID" 2>/dev/null; then
  echo "stress-ng died immediately"; cat "$LOGS/stress-ng.out"; exit 4
fi

# Calibration pass 1 (90 to 240 s) and pass 2 (180 s)
"$PY" "$SCRIPTS/phase5_calibrate_level.py" \
  --level-name workers1 --stress-workers 1 --stress-pid "$STRESS_PID" \
  --stress-cmd "$STRESS_CMD" --min-s 90 --max-s 240 --poll-s 5 \
  --out-json "$CAL/workers1.json" | tee "$CAL/workers1.out"

"$PY" "$SCRIPTS/phase5_calibrate_level.py" \
  --level-name workers1_extended --stress-workers 1 --stress-pid "$STRESS_PID" \
  --stress-cmd "$STRESS_CMD" --min-s 180 --max-s 180 --poll-s 5 \
  --out-json "$CAL/workers1_extended.json" | tee "$CAL/workers1_extended.out"

"$PY" "$SCRIPTS/decide_band.py" \
  --pass1 "$CAL/workers1.json" --pass2 "$CAL/workers1_extended.json" \
  --baseline-json "$ROOT/raw/baseline_before_stress.json" \
  --stress-pid "$STRESS_PID" --stress-cmd "$STRESS_CMD" \
  --out-json "$CAL/decision.json"

BAND_LO=$("$PY" -c "import json; d=json.load(open('$CAL/decision.json')); print('%.2f'%d['start_band'][0])")
BAND_HI=$("$PY" -c "import json; d=json.load(open('$CAL/decision.json')); print('%.2f'%d['start_band'][1])")

# Protocol clock and deadline
PROTOCOL_START_LOCAL=$(date '+%Y-%m-%d %H:%M:%S %Z')
PROTOCOL_START_EPOCH=$(date +%s)
DEADLINE_EPOCH=$(( PROTOCOL_START_EPOCH + DEADLINE_MIN * 60 ))
echo "$PROTOCOL_START_EPOCH" > "$LOGS/protocol_start_epoch.txt"
echo "$PROTOCOL_START_LOCAL" > "$LOGS/protocol_start_local_official.txt"
echo "$DEADLINE_EPOCH" > "$LOGS/deadline_epoch.txt"
echo "PROTOCOL start $PROTOCOL_START_LOCAL deadline_epoch=$DEADLINE_EPOCH ($(date -d @$DEADLINE_EPOCH '+%Y-%m-%d %H:%M:%S %Z')) band=[$BAND_LO,$BAND_HI] deadline_min=$DEADLINE_MIN" | tee "$LOGS/protocol_official.txt"

# Driver (exact phase 6 command shape)
"$PY" "$SCRIPTS/phase6_one_count_per_settle.py" \
  --model "$MODEL" \
  --counts "$COUNTS" \
  --repeats 3 \
  --seed "$SEED" \
  --tag "$TAG" \
  --band-lo "$BAND_LO" --band-hi "$BAND_HI" --far-off-hi 5.0 \
  --poll-s 5 --max-wait-s 300 \
  --deadline-epoch "$DEADLINE_EPOCH" \
  --protocol-start-local "$PROTOCOL_START_LOCAL" \
  --stress-pid "$STRESS_PID" \
  --stress-cmd "$STRESS_CMD" \
  --out-json "$OUT_JSON" \
  | tee "$OUT_JSON.out"

echo "PROTOCOL driver finished $(date '+%Y-%m-%d %H:%M:%S %Z')" | tee -a "$LOGS/protocol_official.txt"
# cleanup trap stops stress-ng
