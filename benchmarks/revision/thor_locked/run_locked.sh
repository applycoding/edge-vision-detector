#!/bin/bash
# Phase 12 launcher on the Thor (runs detached). Author: Arpan Bom. Date: 2026-12-02.
# store prior clock state -> lock clocks (jetson_clocks) -> TensorRT run -> CPU sweep -> restore -> snapshots.
# nvpmodel is never changed. Services are never touched.
cd "$(dirname "$0")" || exit 1
R=results; PY=../venv/bin/python; export PYTHONPATH=../trt_py
ts() { date "+%F %T %Z"; }
RESTORED=0
restore() {
  if [ "$RESTORED" = 0 ] && [ "${STORED:-0}" = 1 ]; then
    echo "$(ts) restore start" >> $R/launcher.log
    sudo -n jetson_clocks --restore $R/jetson_clocks_prior.conf >> $R/launcher.log 2>&1
    echo "restore_rc=$?" >> $R/launcher.log
    sleep 5
    $PY state_snapshot.py > $R/state_after.json 2>&1
    { echo "## date"; ts; echo "## nvpmodel -q"; nvpmodel -q; echo "## jetson_clocks --show"; sudo -n jetson_clocks --show 2>&1; } > $R/state_after_show.txt 2>&1
    RESTORED=1; echo "$(ts) restore done" >> $R/launcher.log
  fi
}
trap restore EXIT
echo "$(ts) launcher start pid=$$" > $R/launcher.log
$PY state_snapshot.py > $R/state_before.json 2>&1
{ echo "## date"; ts; echo "## nvpmodel -q"; nvpmodel -q; echo "## jetson_clocks --show"; sudo -n jetson_clocks --show 2>&1; } > $R/state_before_show.txt 2>&1
sudo -n jetson_clocks --store $R/jetson_clocks_prior.conf >> $R/launcher.log 2>&1
if [ $? -ne 0 ] || [ ! -s $R/jetson_clocks_prior.conf ]; then echo "$(ts) STORE FAILED, abort (nothing locked)" >> $R/launcher.log; exit 2; fi
STORED=1
echo "$(ts) stored prior state" >> $R/launcher.log
sudo -n jetson_clocks >> $R/launcher.log 2>&1
echo "$(ts) jetson_clocks lock rc=$?" >> $R/launcher.log
sleep 10
$PY state_snapshot.py > $R/state_locked.json 2>&1
{ echo "## date"; ts; echo "## nvpmodel -q"; nvpmodel -q; echo "## jetson_clocks --show"; sudo -n jetson_clocks --show 2>&1; } > $R/state_locked_show.txt 2>&1
echo "$(ts) TRT start" >> $R/launcher.log
$PY -u phase12_trt_driver.py --out $R/phase12_trt_results.json < /dev/null > $R/trt_stdout.txt 2>&1
echo "$(ts) TRT done rc=$?" >> $R/launcher.log
sleep 20
echo "$(ts) CPU sweep start" >> $R/launcher.log
$PY -u phase12_cpu_driver.py --out $R/phase12_cpu_results.json < /dev/null > $R/cpu_stdout.txt 2>&1
echo "$(ts) CPU sweep done rc=$?" >> $R/launcher.log
restore
echo "$(ts) launcher end" >> $R/launcher.log
