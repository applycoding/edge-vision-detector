# Revision rounds: scripts

These scripts produced the labeled rounds added in the revision of:

**Mean FPS Is Not Enough: How Edge Detector Papers Report Latency, and a Tail-Aware Protocol Tested on Three Machines**

Authors: Arpan Bom and Suryodaya Bikram Shahi. License: MIT (repository LICENSE).

They are published as run, with only local paths, user names and machine names replaced by environment variables or neutral labels. The per-frame data, logs and summaries of every round are in the data archive that accompanies the paper (same folder labels as below, under `rounds/`). Model weights, ONNX exports, TensorRT engines and COCO images are not included.

## Bench folder layout used by the Thor and Windows drivers

The drivers expect a bench folder next to them (or `--bench-root` on Windows) with:
- `yolov8n.onnx` (640x640 export, SHA-256 `e0bd17e5cb5aeccbb0cf89c9bf8b8425c5bf36f835ccd323dc8beeb235c9ce23` in the paper),
- `image_ids_500.json` (`{"ids": [...], "files": [...]}`: the first 500 COCO val2017 images by sorted image id) and `images/` with those files,
- `src/` pointing at this repository's `src/` (the `edge_vision` package),
- for TensorRT, `yolov8n_fp16.engine` and `yolov8n_fp32.engine` built once from the ONNX file (the phase 9 driver builds them if missing; later rounds only load them).

## Folders and paper sections

| Folder | Round | Paper |
| --- | --- | --- |
| `thor_energy/` | Jetson Thor energy per frame, unlocked clocks: `phase10_thor_energy_driver.py`, `power_logger.py` (tegrastats VIN), `bare_idle.py`, `analyze_energy.py` | Section 5.7, Appendix F |
| `windows_default_normal/` | Windows desktop, ORT default (0) and 1 to 8 threads, Normal priority with power throttling off for the process: `phase11_win_driver.py`, `launch.ps1` (WMI launch, session 0), `analyze_1000frame.py` | Section 5.5, Tables C9 to C13 |
| `thor_locked/` | Jetson Thor with clocks locked by `jetson_clocks` and restored on exit: `run_locked.sh`, CPU sweep 0 to 14 (`phase12_cpu_driver.py`), TensorRT FP16/FP32 with alternating order (`phase12_trt_driver.py`), `clock_power_logger.py`, `state_snapshot.py`, `analyze_phase12.py`. Imports `phase9_thor_driver.py` and `phase9_thor_trt_driver.py` (the unlocked-round drivers, also in `../jetson_cpu_sweep.py` and `../jetson_tensorrt_sweep.py` form) | Sections 5.5 and 5.6, Tables 11, D4 to D8, E5 to E7 |
| `vm_default_and_yolo11n/` | VM 1,000-frame rounds: ORT default row and YOLO11n (`run_protocol.sh`, `phase6_one_count_per_settle.py` with `--only-pairs` for the top-up, calibration and band scripts, `analyze_round.py`) | Section 5.3, Tables A18 to A20 |
| `thor_trtexec/` | Jetson Thor GPU-only TensorRT time with NVIDIA `trtexec --loadEngine` on the locked-round engines, clocks locked and restored: `run_trtexec_locked.sh`, `analyze_phase15.py` | Section 5.7, Table 12 |
| `bootstrap/` | Circular block bootstrap (L = 1, 25, 50, 100; B = 10,000) of the 1,000-frame rounds and pick stability: `block_bootstrap.py`, `summarize.py`, `validate_iid.py` | Sections 3.3 and 5.4, Table 8, Appendix G |

Environment variables: `ROUNDS_DIR` (folder holding the archive's round folders, for the bootstrap), `COCO_DIR`, `EDGE_VISION_SRC`, `PYTHON`, `BENCH_ROOT` (Windows), `BLOCK_BOOTSTRAP_PY` (optional).

Clock locking on the Thor uses `sudo jetson_clocks --store`, `jetson_clocks`, and `jetson_clocks --restore` in an exit trap; the power mode is never changed. Read the launcher before running it on a shared board.
