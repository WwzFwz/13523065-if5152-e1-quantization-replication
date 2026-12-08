"""Stage 5 - CPU latency / throughput / size / accuracy of every variant (+ GPU context).

* ONNX Runtime CPUExecutionProvider, graph optimisation ORT_ENABLE_ALL, sequential execution,
  intra_op_num_threads in --threads (default 1 and 4), inter_op 1.
* PyTorch native CPU: FP32 eager and INT8 eager (quantized engine x86 -> fbgemm/onednn kernels),
  torch.set_num_threads(t).
* Batch 1: --warmup runs then --iters timed runs -> median / p90 / mean / std (ms).
  Batch --batch (default 32): --iters-batch timed runs -> throughput (img/s) from the median.
* Size: ONNX file size; PyTorch state_dict serialised size (torch.save to a buffer).
* Accuracy: ONNX models from results/onnx_verification.json (full test set), PyTorch models from
  results/ptq_*.json / qat_*.json.
* GPU context (friction point "INT8 is not faster on GPU without TensorRT"): PyTorch FP32 vs FP16 on CUDA,
  plus a subprocess probe that moves the converted INT8 model to CUDA (PyTorch quantized kernels are CPU-only;
  on this setup the process crashes, so it is isolated in a child process and its exit code is logged).

Outputs: results/benchmark.json (keyed by arch), results/benchmark.csv (all archs, one row per measurement).

Example:
    python src/benchmark.py --arch resnet18 --threads 1 4 --iters 200
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

import common
import onnx_utils as ou
from data import get_eval_splits
from models import load_fp32, load_int8


def timeit(fn, warmup: int, iters: int, sync=None) -> dict:
    for _ in range(warmup):
        fn()
    if sync:
        sync()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        if sync:
            sync()
        ts.append((time.perf_counter() - t0) * 1e3)
    a = np.asarray(ts)
    return {"median_ms": float(np.median(a)), "p90_ms": float(np.percentile(a, 90)), "mean_ms": float(a.mean()),
            "std_ms": float(a.std()), "min_ms": float(a.min()), "n": int(iters), "_raw": a}


N_BOOT = 2000


def _boot_medians(a: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.median(a[rng.integers(0, len(a), size=(N_BOOT, len(a)))], axis=1)


def finalize_latency(r: dict, raw_dir: Path, stem: str, seed: int) -> dict:
    """Save per-iteration latencies (.npy) and add a percentile-bootstrap 95% CI of the median."""
    a = r.pop("_raw")
    raw_dir.mkdir(parents=True, exist_ok=True)
    np.save(raw_dir / f"{stem}.npy", a)
    bm = _boot_medians(a, seed)
    r["median_ci95_ms"] = [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))]
    r["raw_path"] = str(raw_dir / f"{stem}.npy")
    return r


def add_speedups(variants: dict, raw_dir: Path, tag: str, seed: int) -> None:
    """speedup_vs_fp32[key] = median(FP32)/median(variant) of the same runtime, with a bootstrap 95% CI
    (FP32 and variant latencies resampled independently, same N_BOOT)."""
    for name, v in variants.items():
        base_name = "torch_fp32" if name.startswith("torch_") else "fp32"
        base = variants.get(base_name)
        if base is None or name == base_name:
            continue
        sp = {}
        for key, lat in v["latency"].items():
            bl = base["latency"].get(key)
            if bl is None:
                continue
            a = np.load(raw_dir / f"{tag}_{name}_{key}.npy")
            b = np.load(raw_dir / f"{tag}_{base_name}_{key}.npy")
            ratio = _boot_medians(b, seed) / _boot_medians(a, seed + 1)
            sp[key] = {"ratio": bl["median_ms"] / lat["median_ms"],
                       "ci95": [float(np.percentile(ratio, 2.5)), float(np.percentile(ratio, 97.5))],
                       "baseline": base_name}
        v["speedup_vs_fp32"] = sp


def probe_cuda_int8(args) -> None:
    """Child-process body: try to run a converted INT8 model on CUDA."""
    tag = common.arch_tag(args)
    common.set_quant_engine(args.engine)
    p = Path(args.ckpt_dir) / f"{tag}_ptq_perchannel_int8.pth"
    q = load_int8(p, args.arch, args.act, "perchannel", "ptq")
    print("loaded INT8 model", flush=True)
    q = q.to("cuda")
    print("module.to('cuda') returned without error", flush=True)
    x = torch.randn(1, 3, 32, 32, device="cuda")
    with torch.no_grad():
        y = q(x)
    torch.cuda.synchronize()
    print(f"UNEXPECTED: INT8 forward on CUDA succeeded, output device {y.device}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_common_args(p)
    p.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    p.add_argument("--warmup", type=int, default=None, help="default 20 (3 with --smoke)")
    p.add_argument("--iters", type=int, default=None, help="batch-1 timed runs; default 200 (10 with --smoke)")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--iters-batch", type=int, default=None, help="default 50 (3 with --smoke)")
    p.add_argument("--skip-torch", action="store_true")
    p.add_argument("--skip-gpu", action="store_true")
    p.add_argument("--engine", default="x86")
    p.add_argument("--probe-cuda-int8", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.warmup is None:
        args.warmup = 3 if args.smoke else 20
    if args.iters is None:
        args.iters = 10 if args.smoke else 200
    if args.iters_batch is None:
        args.iters_batch = 3 if args.smoke else 50
    args = common.finalize_args(args)
    if args.probe_cuda_int8:
        probe_cuda_int8(args)
        return
    tag = common.arch_tag(args)
    common.print_header(f"[benchmark] {tag}", args)
    common.seed_everything(args.seed)
    engine = common.set_quant_engine(args.engine)
    ckpt_dir, res_dir = Path(args.ckpt_dir), Path(args.results_dir)
    _, test = get_eval_splits(args.data_dir, val_subset=64, test_subset=max(args.batch, 64))
    x1, xb = test.x[:1].contiguous(), test.x[:args.batch].contiguous()

    ver = (common.load_json(res_dir / "onnx_verification.json", {}) or {}).get(tag, {}).get("variants", {})
    ptq = common.load_json(res_dir / f"ptq_{tag}.json", {}) or {}
    variants: dict = {}
    raw_dir = res_dir / "latency_raw"

    # ---------------- ONNX Runtime ----------------
    for name, rec in ver.items():
        if rec.get("status") != "ok":
            continue
        path = rec["onnx_path"]
        entry = {"runtime": "onnxruntime-cpu", "format": "onnx", "size_mb": common.file_size_mb(path),
                 "top1": rec.get("onnx_top1"), "executes_int8": rec.get("executes_int8"),
                 "int8_kernel_nodes": rec.get("int8_kernel_nodes"), "latency": {}}
        for t in args.threads:
            s = ou.session(path, threads=t)
            nm = s.get_inputs()[0].name
            a1, ab = x1.numpy(), xb.numpy()
            r1 = timeit(lambda: s.run(None, {nm: a1}), args.warmup, args.iters)
            rb = timeit(lambda: s.run(None, {nm: ab}), max(2, args.warmup // 4), args.iters_batch)
            rb["throughput_img_s"] = args.batch / (rb["median_ms"] / 1e3)
            entry["latency"][f"t{t}_b1"] = finalize_latency(r1, raw_dir, f"{tag}_{name}_t{t}_b1", args.seed)
            entry["latency"][f"t{t}_b{args.batch}"] = finalize_latency(rb, raw_dir, f"{tag}_{name}_t{t}_b{args.batch}",
                                                                       args.seed)
            print(f"  ort  {name:28s} t={t} b1 median {r1['median_ms']:.3f} ms | b{args.batch} "
                  f"{rb['throughput_img_s']:.0f} img/s", flush=True)
        variants[name] = entry

    # ---------------- PyTorch native CPU ----------------
    if not args.skip_torch:
        torch_models = {}
        fp32_p = ckpt_dir / f"{tag}_fp32.pth"
        if fp32_p.exists():
            torch_models["torch_fp32"] = (lambda: load_fp32(fp32_p, args.arch, args.act),
                                          ptq.get("fp32", {}).get("test_top1"), fp32_p)
        for scheme in ("perchannel", "pertensor", "paper"):
            pp = ckpt_dir / f"{tag}_ptq_{scheme}_int8.pth"
            if pp.exists():
                torch_models[f"torch_ptq_{scheme}"] = (
                    lambda pp=pp, s=scheme: load_int8(pp, args.arch, args.act, s, "ptq"),
                    ptq.get("schemes", {}).get(scheme, {}).get("test_top1"), pp)
            qp = ckpt_dir / f"{tag}_qat_{scheme}_int8.pth"
            if qp.exists():
                qj = common.load_json(res_dir / f"qat_{tag}_{scheme}.json", {}) or {}
                torch_models[f"torch_qat_{scheme}"] = (
                    lambda qp=qp, s=scheme: load_int8(qp, args.arch, args.act, s, "qat"), qj.get("test_top1_int8"), qp)
        n_default = torch.get_num_threads()
        for name, (fn, acc, path) in torch_models.items():
            m = fn().eval()
            entry = {"runtime": f"pytorch-eager-cpu ({engine})" if "fp32" not in name else "pytorch-eager-cpu",
                     "format": "state_dict", "size_mb": common.state_dict_size_mb(m), "file_size_mb": common.file_size_mb(path),
                     "top1": acc, "executes_int8": "fp32" not in name, "latency": {}}
            with torch.inference_mode():
                for t in args.threads:
                    torch.set_num_threads(t)
                    r1 = timeit(lambda: m(x1), args.warmup, args.iters)
                    rb = timeit(lambda: m(xb), max(2, args.warmup // 4), args.iters_batch)
                    rb["throughput_img_s"] = args.batch / (rb["median_ms"] / 1e3)
                    entry["latency"][f"t{t}_b1"] = finalize_latency(r1, raw_dir, f"{tag}_{name}_t{t}_b1", args.seed)
                    entry["latency"][f"t{t}_b{args.batch}"] = finalize_latency(
                        rb, raw_dir, f"{tag}_{name}_t{t}_b{args.batch}", args.seed)
                    print(f"  torch {name:27s} t={t} b1 median {r1['median_ms']:.3f} ms | b{args.batch} "
                          f"{rb['throughput_img_s']:.0f} img/s", flush=True)
            torch.set_num_threads(n_default)
            variants[name] = entry

    # ---------------- GPU context ----------------
    gpu: dict = {"available": torch.cuda.is_available()}
    import onnxruntime as ort
    gpu["onnxruntime_providers"] = ort.get_available_providers()
    gpu["tensorrt_available"] = "TensorrtExecutionProvider" in gpu["onnxruntime_providers"]
    if torch.cuda.is_available() and not args.skip_gpu and (ckpt_dir / f"{tag}_fp32.pth").exists():
        dev = torch.device("cuda")
        gpu["device"] = torch.cuda.get_device_name(0)
        m = load_fp32(ckpt_dir / f"{tag}_fp32.pth", args.arch, args.act).to(dev).eval()
        sync = torch.cuda.synchronize
        with torch.inference_mode():
            # NB: m.half() converts in place, so it must only run after the FP32 measurement
            for prec, cast in (("fp32", torch.float32), ("fp16", torch.float16)):
                mm = m.to(cast)
                a1, ab = x1.to(dev, cast), xb.to(dev, cast)
                r1 = timeit(lambda: mm(a1), args.warmup, args.iters, sync)
                rb = timeit(lambda: mm(ab), max(2, args.warmup // 4), args.iters_batch, sync)
                rb["throughput_img_s"] = args.batch / (rb["median_ms"] / 1e3)
                gpu[f"pytorch_cuda_{prec}"] = {
                    "b1": finalize_latency(r1, raw_dir, f"{tag}_cuda_{prec}_b1", args.seed),
                    f"b{args.batch}": finalize_latency(rb, raw_dir, f"{tag}_cuda_{prec}_b{args.batch}", args.seed)}
                print(f"  cuda {prec} b1 median {r1['median_ms']:.3f} ms | b{args.batch} {rb['throughput_img_s']:.0f} img/s")
        del m
        torch.cuda.empty_cache()
        # INT8 on CUDA probe (child process: a crash must not kill the benchmark)
        if (ckpt_dir / f"{tag}_ptq_perchannel_int8.pth").exists():
            cmd = [sys.executable, str(Path(__file__).resolve()), "--probe-cuda-int8", "--arch", args.arch,
                   "--act", args.act, "--ckpt-dir", args.ckpt_dir, "--results-dir", args.results_dir,
                   "--engine", args.engine]
            try:
                cp = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
                rc, out, err = cp.returncode, cp.stdout, cp.stderr
            except subprocess.TimeoutExpired as e:
                rc, out, err = None, str(e.stdout), "timeout"
            crashed = rc not in (0, 1)
            # Windows access violation = 0xC0000005 = 3221225477; POSIX segfault = -11
            gpu["cuda_int8_probe"] = {"returncode": rc, "returncode_hex": hex(rc & 0xFFFFFFFF) if rc is not None else None,
                                      "succeeded": rc == 0 and "UNEXPECTED" in out, "crashed": crashed,
                                      "stdout_tail": out[-800:],
                                      # warnings (and their indented source-context lines) are dropped; a native
                                      # crash leaves no Python traceback, so this is often empty
                                      "stderr_tail": "\n".join(l for l in err.splitlines() if l.strip() and not
                                                               l[:1].isspace() and "Warning" not in l)[-1500:],
                                      "last_stdout_line": (out.strip().splitlines() or [""])[-1],
                                      "interpretation": ("child process killed by a native access violation (Windows "
                                                         "0xC0000005 / POSIX SIGSEGV) during the first quantized op "
                                                         "on CUDA; no Python exception is raised") if crashed else ""}
            common.log_error(res_dir, f"{tag}_cuda_int8_probe", None,
                             text=f"command: {' '.join(cmd)}\nreturncode: {rc} ({gpu['cuda_int8_probe']['returncode_hex']})\n"
                                  f"--- stdout ---\n{out}\n--- stderr ---\n{err}")
            print(f"  cuda INT8 probe: returncode {rc} crashed={crashed}")

    add_speedups(variants, raw_dir, tag, args.seed)
    env_now = common.power_info()
    cfg = {"bootstrap": f"{N_BOOT} percentile-bootstrap resamples of the per-iteration latencies (seed {args.seed})",
           "threads": args.threads, "warmup": args.warmup, "iters_b1": args.iters, "batch": args.batch,
           "iters_batch": args.iters_batch, "engine": engine, "input": "CIFAR-10 test images, 3x32x32",
           "timer": "time.perf_counter around one sess.run / model(x) call", "smoke": args.smoke}
    common.update_json(res_dir / "benchmark.json", tag, {"config": cfg, "variants": variants, "gpu_context": gpu,
                                                         "env_at_run": {k: env_now.get(k) for k in
                                                                        ("ac_power", "battery_percent", "power_plan")},
                                                         "provenance": common.provenance(args)})
    write_csv(res_dir)
    common.write_env(args.results_dir, engine)
    print(f"[benchmark] wrote {res_dir / 'benchmark.json'} and benchmark.csv")


def write_csv(res_dir: Path) -> None:
    data = common.load_json(res_dir / "benchmark.json", {}) or {}
    rows = []
    for tag, d in data.items():
        for name, v in d.get("variants", {}).items():
            for key, lat in v["latency"].items():
                t, b = key.split("_")
                rows.append({"arch": tag, "variant": name, "runtime": v["runtime"], "threads": int(t[1:]),
                             "batch": int(b[1:]), "median_ms": lat["median_ms"], "p90_ms": lat["p90_ms"],
                             "mean_ms": lat["mean_ms"], "std_ms": lat["std_ms"],
                             "throughput_img_s": lat.get("throughput_img_s", 1e3 / lat["median_ms"]),
                             "size_mb": v["size_mb"], "top1": v["top1"], "executes_int8": v["executes_int8"]})
    if rows:
        with open(res_dir / "benchmark.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
