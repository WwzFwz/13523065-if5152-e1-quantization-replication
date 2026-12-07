"""Orchestrate the full E1 pipeline for one or more architectures.

Stages per architecture (each runs as its own Python process, exactly as the README commands):
    train   -> src/train_fp32.py        FP32 baseline (GPU, AMP)
    ptq     -> src/ptq.py               PyTorch PTQ (3 schemes) + calibration-size ablation
    qat     -> src/qat.py               QAT fine-tuning (one run per --qat-schemes entry)
    export  -> src/export_onnx.py       ONNX export + ORT static PTQ + verification
    bench   -> src/benchmark.py         CPU latency/throughput/size (+ GPU context)
    sens    -> src/sensitivity.py       per-layer sensitivity diagnosis
    intarith-> src/intarith_check.py    integer-only arithmetic replication
then make_figures.py (figures + summary table for all architectures; PDF copies to report/figures/ for
non-smoke results) and stats.py (binomial CIs + McNemar tests -> results/stats.json).

Full stdout/stderr of every stage is saved to results/logs/<stage>_<arch>.log; the console shows the
same output without Python warning lines. Stage timings -> results/run_all_timing.json.

Examples:
    python src/run_all.py --smoke                       # tiny end-to-end check (both archs, ~10 min)
    python src/run_all.py                               # full run, both archs
    python src/run_all.py --archs mobilenet_v2 --stages ptq export bench sens intarith
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import common

SRC = Path(__file__).resolve().parent
STAGES = ("train", "ptq", "qat", "export", "bench", "sens", "intarith")
NOISE = ("Warning", "warnings.warn", "warn(", "device=storage.device", "_check_is_size", "torch.tensor(",
         "return torch.", "  return ")


def run_stage(name: str, cmd: list[str], log_path: Path) -> tuple[int, float]:
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    print(f"\n>>> [{name}] {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as log:
        log.write(" ".join(cmd) + "\n\n")
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
                                encoding="utf-8", errors="replace", cwd=str(common.ROOT))
        for line in proc.stdout:
            log.write(line)
            if not any(tok in line for tok in NOISE):
                print(line, end="", flush=True)
        rc = proc.wait()
    return rc, time.perf_counter() - t0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--archs", nargs="+", default=list(common.ARCHS), choices=list(common.ARCHS))
    p.add_argument("--act", choices=("relu", "relu6"), default="relu")
    p.add_argument("--stages", nargs="+", default=list(STAGES), choices=list(STAGES))
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--fp32-epochs", type=int, default=None)
    p.add_argument("--qat-epochs", type=int, default=None)
    p.add_argument("--qat-schemes", nargs="+", default=["perchannel", "pertensor"])
    p.add_argument("--threads", type=int, nargs="+", default=None, help="benchmark intra-op threads")
    p.add_argument("--results-dir", default=None)
    p.add_argument("--ckpt-dir", default=None)
    args = p.parse_args()

    res_dir = Path(args.results_dir or (common.ROOT / ("results_smoke" if args.smoke else "results")))
    res_dir.mkdir(parents=True, exist_ok=True)
    base = ["--seed", str(args.seed), "--act", args.act]
    if args.smoke:
        base.append("--smoke")
    for flag, val in (("--device", args.device), ("--num-workers", args.num_workers),
                      ("--results-dir", args.results_dir), ("--ckpt-dir", args.ckpt_dir)):
        if val is not None:
            base += [flag, str(val)]
    py = sys.executable
    timing = common.load_json(res_dir / "run_all_timing.json", {}) or {}
    failures = []
    t_all = time.perf_counter()
    for arch in args.archs:
        a = ["--arch", arch] + base
        plan = []
        if "train" in args.stages:
            plan.append(("train", [py, str(SRC / "train_fp32.py"), *a] +
                         (["--epochs", str(args.fp32_epochs)] if args.fp32_epochs else [])))
        if "ptq" in args.stages:
            plan.append(("ptq", [py, str(SRC / "ptq.py"), *a]))
        if "qat" in args.stages:
            for s in args.qat_schemes:
                plan.append((f"qat_{s}", [py, str(SRC / "qat.py"), *a, "--scheme", s] +
                             (["--epochs", str(args.qat_epochs)] if args.qat_epochs else [])))
        if "export" in args.stages:
            plan.append(("export", [py, str(SRC / "export_onnx.py"), *a, "--qat-schemes", *args.qat_schemes]))
        if "bench" in args.stages:
            plan.append(("bench", [py, str(SRC / "benchmark.py"), *a] +
                         (["--threads", *map(str, args.threads)] if args.threads else [])))
        if "sens" in args.stages:
            plan.append(("sens", [py, str(SRC / "sensitivity.py"), *a]))
        if "intarith" in args.stages:
            plan.append(("intarith", [py, str(SRC / "intarith_check.py"), *a]))
        tag = arch if not (arch == "mobilenet_v2" and args.act == "relu6") else "mobilenet_v2_relu6"
        for name, cmd in plan:
            rc, dt = run_stage(f"{name}:{tag}", cmd, res_dir / "logs" / f"{name}_{tag}.log")
            timing.setdefault(tag, {})[name] = {"seconds": round(dt, 1), "returncode": rc, "smoke": args.smoke,
                                                "finished": common.now_iso()}
            common.save_json(timing, res_dir / "run_all_timing.json")
            print(f"<<< [{name}:{tag}] returncode {rc}  ({dt / 60:.1f} min)", flush=True)
            if rc != 0:
                failures.append(f"{name}:{tag}")
                common.log_error(res_dir, f"run_all_{name}_{tag}", None,
                                 text=f"stage failed with return code {rc}; see {res_dir / 'logs' / f'{name}_{tag}.log'}")
                print(f"!!! stage {name} failed for {tag}; skipping its remaining stages")
                break
    rc, _ = run_stage("figures", [py, str(SRC / "make_figures.py"), "--results-dir", str(res_dir)],
                      res_dir / "logs" / "make_figures.log")
    rc, _ = run_stage("stats", [py, str(SRC / "stats.py"), "--results-dir", str(res_dir)],
                      res_dir / "logs" / "stats.log")
    print(f"\n[run_all] total {(time.perf_counter() - t_all) / 60:.1f} min; failures: {failures or 'none'}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
