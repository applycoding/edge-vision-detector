#!/bin/bash
# Phase 15 launcher on the Thor (runs detached). Author: Arpan Bom. Date: 2026-12-03.
# Reviewer item M3: GPU-only TensorRT time with NVIDIA trtexec for the SAME serialized YOLOv8n 640 engines used in
# phases 9 and 12 (loaded read only with --loadEngine, never rebuilt).
# store prior clock state -> lock clocks (jetson_clocks) -> trtexec FP16/FP32, 3 repeats, alternating order -> restore.
# nvpmodel is never changed. Services are never touched.
cd "$(dirname "$0")" || exit 1
R=results; mkdir -p $R; PY=../venv/bin/python
TRTEXEC=/usr/src/tensorrt/bin/trtexec
ts() { date "+%F %T %Z"; }
RESTORED=0; LOGPID=""
restore() {
  [ -n "$LOGPID" ] && kill -TERM $LOGPID 2>/dev/null && sleep 2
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
$TRTEXEC --loadEngine=../yolov8n_fp16.engine --getPlanVersionOnly > $R/plan_version_fp16.txt 2>&1
$TRTEXEC --loadEngine=../yolov8n_fp32.engine --getPlanVersionOnly > $R/plan_version_fp32.txt 2>&1
sha256sum ../yolov8n_fp16.engine ../yolov8n_fp32.engine ../yolov8n.onnx > $R/engine_sha256.txt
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
$PY clock_power_logger.py --out $R/phase15_clockpower.tsv --tg-ms 100 --hw-ms 25 --fq-ms 100 < /dev/null > /dev/null 2>&1 &
LOGPID=$!; sleep 3
# alternating precision order by repeat: fp16 first in repeats 1 and 3, fp32 first in repeat 2
for rep in 1 2 3; do
  if [ $rep = 2 ]; then ORDER="fp32 fp16"; else ORDER="fp16 fp32"; fi
  for p in $ORDER; do
    sleep 20
    tag=rep${rep}_${p}
    echo "$(ts) START $tag" >> $R/launcher.log
    $TRTEXEC --loadEngine=../yolov8n_${p}.engine --warmUp=2000 --iterations=1000 --duration=0 --avgRuns=1 \
      --percentile=50,95,99 --exportTimes=$R/times_${tag}.json > $R/trtexec_${tag}.log 2>&1
    echo "$(ts) END $tag rc=$?" >> $R/launcher.log
  done
done
echo "$(ts) all trtexec runs done" >> $R/launcher.log
restore
echo "$(ts) launcher end" >> $R/launcher.log
