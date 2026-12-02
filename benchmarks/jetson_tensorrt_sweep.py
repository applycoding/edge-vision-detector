"""Phase 9 sub-round: Jetson Thor TensorRT (GPU) 1,000-frame latency, the paper.

SEPARATE from the CPUExecutionProvider sweep. Same model file (same sha256), same
OnnxDetector preprocess/decode/NMS code (640x640, conf 0.25, nms 0.45, max_det 100),
same image rule (warmup = first 20 of 500 sorted val2017 ids, timed = those 500 twice),
same perf_counter around det.detect, same one-count-per-settle on /proc/stat total CPU %.
Differences: inference runs through a TensorRT engine built from the ONNX file (shim
session below), so there is no intra-op thread sweep; one count per (precision, condition,
repeat). Conditions A (idle) and B (one single-thread Python burner). Engine build time is
measured and stored separately and is never part of a timed frame.
Author: Arpan Bom. Date: 2026-12-01.
"""
from __future__ import annotations
import argparse, json, os, platform, random, statistics as st, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
from coco_paths import add_repo_src, default_model, set_coco_dir, coco_dir, coco_ann, coco_image
add_repo_src()
sys.path.insert(0, str(HERE))
import numpy as np, cv2, tensorrt as trt
from cuda.bindings import runtime as cudart
import jetson_cpu_sweep as base
from edge_vision.detector import OnnxDetector

log = base.log


def chk(r):
    err = r[0]
    if int(err) != 0:
        raise RuntimeError(f"CUDA error {err}")
    return r[1:] if len(r) > 1 else None


class TrtSession:
    """Minimal shim with the three methods OnnxDetector uses."""

    class _In:
        def __init__(self, name, shape):
            self.name, self.shape = name, shape

    def __init__(self, onnx_path, engine_path, fp16):
        self.fp16 = fp16
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.build_s = None
        if not Path(engine_path).exists():
            t0 = time.perf_counter()
            b = trt.Builder(self.logger)
            net = b.create_network()
            p = trt.OnnxParser(net, self.logger)
            if not p.parse(Path(onnx_path).read_bytes()):
                raise RuntimeError("onnx parse failed: " + "; ".join(str(p.get_error(i)) for i in range(p.num_errors)))
            cfg = b.create_builder_config()
            if fp16:
                cfg.set_flag(trt.BuilderFlag.FP16)
            ser = b.build_serialized_network(net, cfg)
            if ser is None:
                raise RuntimeError("engine build failed")
            Path(engine_path).write_bytes(bytes(ser))
            self.build_s = time.perf_counter() - t0
        rt = trt.Runtime(self.logger)
        self.engine = rt.deserialize_cuda_engine(Path(engine_path).read_bytes())
        self.ctx = self.engine.create_execution_context()
        self.in_name = self.out_name = None
        for i in range(self.engine.num_io_tensors):
            n = self.engine.get_tensor_name(i)
            if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT:
                self.in_name = n
            else:
                self.out_name = n
        self.in_shape = tuple(self.engine.get_tensor_shape(self.in_name))
        self.out_shape = tuple(self.engine.get_tensor_shape(self.out_name))
        self.in_dtype = trt.nptype(self.engine.get_tensor_dtype(self.in_name))
        self.out_dtype = trt.nptype(self.engine.get_tensor_dtype(self.out_name))
        in_bytes = int(np.prod(self.in_shape)) * np.dtype(self.in_dtype).itemsize
        out_bytes = int(np.prod(self.out_shape)) * np.dtype(self.out_dtype).itemsize
        self.d_in = chk(cudart.cudaMalloc(in_bytes))[0]
        self.d_out = chk(cudart.cudaMalloc(out_bytes))[0]
        self.stream = chk(cudart.cudaStreamCreate())[0]
        self.ctx.set_tensor_address(self.in_name, int(self.d_in))
        self.ctx.set_tensor_address(self.out_name, int(self.d_out))
        self.host_out = np.empty(self.out_shape, dtype=self.out_dtype)
        self.in_bytes, self.out_bytes = in_bytes, out_bytes

    def get_inputs(self):
        return [self._In(self.in_name, list(self.in_shape))]

    def get_providers(self):
        return ["TensorRT-FP16" if self.fp16 else "TensorRT-FP32"]

    def run(self, output_names, feed):
        x = np.ascontiguousarray(feed[self.in_name], dtype=self.in_dtype)
        chk(cudart.cudaMemcpyAsync(self.d_in, x.ctypes.data, self.in_bytes, cudart.cudaMemcpyKind.cudaMemcpyHostToDevice, self.stream))
        if not self.ctx.execute_async_v3(int(self.stream)):
            raise RuntimeError("execute failed")
        chk(cudart.cudaMemcpyAsync(self.host_out.ctypes.data, self.d_out, self.out_bytes, cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost, self.stream))
        chk(cudart.cudaStreamSynchronize(self.stream))
        return [self.host_out.astype(np.float32, copy=False)]


def run_count(det, frames, warmup, timed):
    for f in frames[:warmup]:
        det.detect(f)
    s0 = base.sys_times(); w0 = time.perf_counter()
    pre, inf, post, tot = [], [], [], []
    for f in frames[warmup:warmup + timed]:
        t0 = time.perf_counter(); _, t = det.detect(f); t1 = time.perf_counter()
        pre.append(t.preprocess_s * 1e3); inf.append(t.inference_s * 1e3)
        post.append(t.postprocess_s * 1e3); tot.append((t1 - t0) * 1e3)
    w1 = time.perf_counter(); s1 = base.sys_times()
    q = lambda v, p: float(np.percentile(v, p))
    return {"n": len(tot), "warmup": warmup, "wall_s_timed": w1 - w0,
            "total_cpu_pct_during_timed": base.cpu_pct(s0, s1),
            "total_mean_ms": float(st.mean(tot)), "total_p50_ms": q(tot, 50), "total_p95_ms": q(tot, 95),
            "total_p99_ms": q(tot, 99), "total_max_ms": float(max(tot)),
            "fps_1_over_mean": 1000.0 / float(st.mean(tot)),
            "infer_p50_ms": q(inf, 50), "infer_p99_ms": q(inf, 99),
            "total_ms": tot, "pre_ms": pre, "infer_ms": inf, "post_ms": post}


def gpu_snapshot():
    try:
        return subprocess.run(["bash", "-c", "cat /sys/devices/platform/*gpu*/load 2>/dev/null | head -1; nvidia-smi --query-gpu=utilization.gpu,clocks.sm,clocks.max.sm --format=csv,noheader 2>/dev/null | head -1"],
                              capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as e:
        return f"err {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", default="20261201h")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--precisions", default="fp16,fp32")
    ap.add_argument("--thr-a", type=float, default=10.0)
    ap.add_argument("--window-s", type=float, default=10.0)
    ap.add_argument("--max-wait-s", type=float, default=300.0)
    ap.add_argument("--burner-calib-s", type=float, default=30.0)
    ap.add_argument("--deadline-s", type=float, default=10800.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=str(default_model()), help="Path to yolov8n.onnx (not shipped)")
    ap.add_argument("--coco-dir", default=None, help="Local COCO val2017 tree (or set COCO_DIR)")
    a = ap.parse_args()
    set_coco_dir(a.coco_dir)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    base.LOG = str(out.with_suffix(".log"))
    t_start = time.monotonic()
    model = str(a.model)
    data = json.loads(Path(coco_ann()).read_text(encoding="utf-8"))
    id_to_file = {int(im["id"]): im["file_name"] for im in data["images"]}
    ids500 = sorted(id_to_file)[:500]
    files500 = [id_to_file[i] for i in ids500]
    meta = {"ids": ids500, "files": files500}
    images = [cv2.imread(str(coco_image(f))) for f in meta["files"]]
    assert len(images) == 500 and all(i is not None for i in images)
    frames = images[:20] + images + images
    rng = random.Random(a.seed)
    precs = a.precisions.split(",")
    payload = {"tag": "phase9_thor_tensorrt_gpu", "author": "Arpan Bom", "seed": a.seed,
               "tensorrt": trt.__version__, "python": platform.python_version(), "numpy": np.__version__,
               "opencv": cv2.__version__, "machine": platform.machine(), "platform": platform.platform(),
               "cpu_model": base.cpu_model(), "cpu_count": os.cpu_count(),
               "started_local": time.strftime("%Y-%m-%d %H:%M:%S"),
               "image_rule": "warmup first 20 of 500 sorted val2017 ids; timed those 500 ids in order, twice (1000 frames)",
               "precisions": precs, "engines": {}, "conditions": {}, "runs": [], "stopped_reason": None,
               "note": "one count per (precision, condition, repeat); no thread sweep; engine build excluded from timed frames"}
    def flush(): out.write_text(json.dumps(payload))
    sessions = {}
    for p in precs:
        t0 = time.perf_counter()
        ep = HERE / f"yolov8n_{p}.engine"
        s = TrtSession(model, str(ep), p == "fp16")
        payload["engines"][p] = {"build_s": s.build_s, "load_s": time.perf_counter() - t0 - (s.build_s or 0.0),
                                 "engine_bytes": ep.stat().st_size, "in_shape": list(s.in_shape), "out_shape": list(s.out_shape),
                                 "in_dtype": str(s.in_dtype), "out_dtype": str(s.out_dtype)}
        det = OnnxDetector(model, (640, 640), 0.25, 0.45, [], max_det=100, session=s)
        sessions[p] = det
        log(f"ENGINE {p} build_s={s.build_s} bytes={ep.stat().st_size}")
    flush()
    burner = None
    try:
        for cond in ("A", "B"):
            cinfo = {"condition": cond}
            if cond == "A":
                thr = a.thr_a; cinfo["baseline_cpu_pct_30s"] = base.measure_cpu(30.0)
            else:
                cinfo["pre_burner_cpu_pct_30s"] = base.measure_cpu(30.0)
                cmd = [sys.executable, str(HERE / "burner.py"), "7200"]
                burner = subprocess.Popen(cmd); cinfo["burner_pid"] = burner.pid
                time.sleep(5.0)
                cinfo["burner_calib_cpu_pct"] = base.measure_cpu(a.burner_calib_s)
                thr = cinfo["burner_calib_cpu_pct"] + 4.0
            cinfo["threshold_pct"] = thr; payload["conditions"][cond] = cinfo; flush()
            log(f"COND {cond} thr={thr}")
            orders = []
            for _ in range(a.repeats):
                o = list(precs) * 1; rng.shuffle(o); orders.append(o)
            for rep, order in enumerate(orders, start=1):
                for pos, p in enumerate(order, start=1):
                    if time.monotonic() - t_start > a.deadline_s:
                        payload["stopped_reason"] = f"deadline at {cond} rep{rep}"; raise StopIteration
                    if burner is not None and burner.poll() is not None:
                        payload["stopped_reason"] = "burner died"; raise StopIteration
                    label = f"{cond}_rep{rep}_pos{pos}_{p}"
                    before = base.top_procs()
                    w = base.settle(thr, a.window_s, a.max_wait_s, label)
                    gs0 = gpu_snapshot(); start_local = time.strftime("%Y-%m-%d %H:%M:%S")
                    r = run_count(sessions[p], frames, 20, 1000)
                    gs1 = gpu_snapshot()
                    after3 = base.measure_cpu(3.0); after = base.top_procs()
                    r.update({"condition": cond, "repeat": rep, "position": pos, "precision": p, "order": order,
                              "start_local": start_local, "settle": w, "procs_before": before, "procs_after": after,
                              "cpu_pct_3s_after": after3, "gpu_before": gs0, "gpu_after": gs1,
                              "burner_alive": None if burner is None else burner.poll() is None})
                    payload["runs"].append(r); flush()
                    log(f"RESULT {label} mean={r['total_mean_ms']:.2f} p50={r['total_p50_ms']:.2f} p99={r['total_p99_ms']:.2f} max={r['total_max_ms']:.2f} fps={r['fps_1_over_mean']:.2f} infer_p50={r['infer_p50_ms']:.2f}")
            if burner is not None:
                burner.kill(); burner.wait(timeout=30)
                cinfo["burner_returncode"] = burner.returncode; burner = None
                log("BURNER stopped")
        payload["stopped_reason"] = "completed"
    except StopIteration:
        pass
    except Exception as e:
        payload["stopped_reason"] = f"error {type(e).__name__}: {e}"; log(payload["stopped_reason"])
    finally:
        if burner is not None:
            burner.kill()
            try: burner.wait(timeout=30)
            except Exception: pass
            log("BURNER killed in finally")
        payload["finished_local"] = time.strftime("%Y-%m-%d %H:%M:%S"); flush()
        log(f"DONE {payload['stopped_reason']} runs={len(payload['runs'])}")


if __name__ == "__main__":
    main()
