# Paper benchmark scripts

These scripts produced the later labeled rounds in:

**Mean FPS Is Not Enough: How Edge Detector Papers Report Latency, and a Tail-Aware Protocol Tested on Three Machines**

Authors: Arpan Bom and Suryodaya Bikram Shahi.

The pipeline under test is this repository at commit `6e1097c` (2026-10-14). Percentiles will not match on a different machine. That non-portability is a finding of the paper, not a bug in the scripts.

YOLOv8n weights (Ultralytics, AGPL-3.0) and COCO val2017 images and annotations are not in this repository. Obtain the weights yourself and point `COCO_DIR` at a local copy of the collection. Raw per-frame timing data are not included here; they are available from the corresponding author on reasonable request.

## What you need

- Python 3.10 or newer, and this package installed (see the repository README).
- A YOLOv8n ONNX export, for example `models/yolov8n.onnx` via `python scripts/download_model.py` from the repo root. The paper used a 640x640 export whose SHA-256 is `e0bd17e5cb5aeccbb0cf89c9bf8b8425c5bf36f835ccd323dc8beeb235c9ce23`.
- A local COCO val2017 tree. Expected layout:
  - `$COCO_DIR/annotations/instances_val2017.json`
  - `$COCO_DIR/val500/` or `$COCO_DIR/val2017/` containing the first 500 images by sorted image id (or the full val2017 image set).
- `pycocotools` for the accuracy scripts (`cv_eval.py`, `cpu_accuracy.py`, `prf1_one_setting.py`).
- For the loaded and multilevel rounds, a background load tool such as `stress-ng` (or `burner.py` in this folder for the Windows and Jetson rounds).
- For `jetson_tensorrt_sweep.py`, a machine with TensorRT and a working GPU stack. That script is separate from the CPU rounds.

Run the commands below from this `benchmarks/` directory unless noted.

```bash
export COCO_DIR=/path/to/coco
# optional; defaults to ../models/yolov8n.onnx
export YOLOV8N_ONNX=/path/to/yolov8n.onnx
```

## Scripts and paper rounds

| Script | Paper round |
| --- | --- |
| `cv_eval.py` | Case study accuracy at two operating points, and run A (1, 2, 4, 8 threads, 20 warmup + 200 timed frames) |
| `cv_latency_repeat.py` | Run B (three repeats of that 1-to-8 latency sweep) |
| `cpu_accuracy.py` | Later accuracy pass at the deployment threshold, with precision, recall, and F1 |
| `cpu_thread_sweep.py` | 1-to-8 intra-op sweep with load and steal-time recording |
| `loaded_repeats.py` | Loaded repeats under a fixed background load |
| `matched_load_repeats.py` | Start-matched loaded repeats |
| `prf1_one_setting.py` | One-setting-at-a-time precision, recall, and F1 |
| `calibrate_load_level.py` and `multilevel_repeats.py` | Multilevel background-load repeats |
| `one_count_per_settle.py` | 1,000-frame, one-count-per-settle protocol |
| `windows_thread_sweep.py` | Windows desktop 1-to-8 sweep (High-priority launch). Use `--priority high` for the corrected protocol in the paper. |
| `jetson_cpu_sweep.py` | Jetson Thor, CPUExecutionProvider, 1,000 frames per count |
| `jetson_tensorrt_sweep.py` | Jetson Thor TensorRT, FP16 and FP32, same 1,000-frame protocol |
| `analyze_1000frame.py` and `analyze_windows.py` | Analysis helpers for those JSON results |
| `burner.py` | Single-thread CPU background load for the Windows and Jetson rounds |

## Short reproduce examples

Case-study accuracy and run A / run B:

```bash
python cv_eval.py --coco-dir "$COCO_DIR" --model "$YOLOV8N_ONNX"
python cv_latency_repeat.py --coco-dir "$COCO_DIR" --model "$YOLOV8N_ONNX"
```

1-to-8 sweep (20 warmup, 200 timed frames):

```bash
python cpu_thread_sweep.py --model "$YOLOV8N_ONNX" --coco-dir "$COCO_DIR" \
  --threads 1,2,3,4,5,6,7,8 --spinning unset --tag cpu_sweep --out-json results/cpu_sweep.json
```

1,000-frame one-count-per-settle round (the paper used counts 4, 5, 6, and 8 on the shared guest; the Jetson CPU script sweeps 1 to 8):

```bash
python one_count_per_settle.py --model "$YOLOV8N_ONNX" --coco-dir "$COCO_DIR" \
  --out-json results/one_count_per_settle.json
```

Windows desktop (run on Windows, High priority, conditions A idle and B one burner):

```bash
python windows_thread_sweep.py --coco-dir "$COCO_DIR" --model "$YOLOV8N_ONNX" \
  --priority high --out results/windows_thread_sweep.json
```

Jetson Thor CPU, then TensorRT as a separate round (do not overlap the two):

```bash
python jetson_cpu_sweep.py --coco-dir "$COCO_DIR" --model "$YOLOV8N_ONNX" \
  --out results/jetson_cpu.json
python jetson_tensorrt_sweep.py --coco-dir "$COCO_DIR" --model "$YOLOV8N_ONNX" \
  --out results/jetson_tensorrt.json
```

Write results under `results/` in this folder (that directory is gitignored). Do not commit timing JSON, engine files, weights, or COCO images.

## Revision rounds

Scripts for the rounds added in the revision (Windows default threads at Normal priority, Jetson Thor locked clocks and energy, `trtexec` GPU-only time, VM default-thread and YOLO11n rounds, block bootstrap) are in [`revision/`](revision/README.md).
