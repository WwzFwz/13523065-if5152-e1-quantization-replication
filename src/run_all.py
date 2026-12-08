"""Orchestrate the full E1 pipeline for one or more architectures.

Stages per architecture (each runs as its own Python process, exactly as the README commands):
    train    -> src/train_fp32.py        FP32 baseline (GPU, AMP)                    [alias: train_fp32]
    ptq      -> src/ptq.py               PyTorch PTQ (4 schemes) + calibration-size ablation
    qat      -> src/qat.py               QAT fine-tuning (one run per --qat-schemes entry)
    export   -> src/export_onnx.py       ONNX export + ORT static PTQ + verification  [alias: export_onnx]
    bench    -> src/benchmark.py         CPU latency/throughput/size (+ GPU context)  [alias: benchmark]
    sens     -> src/sensitivity.py       per-layer sensitivity diagnosis              [alias: sensitivity]
    intarith -> src/intarith_check.py    integer-only arithmetic (conv, linear, residual add)
    sat      -> src/saturation_check.py  INT8 kernel saturation: PyTorch vs exact reference [alias: saturation]
    bitwidth -> src/bitwidth_sweep.py    fake-quant weight x activation bit-depth sweep [alias: bitwidth_sweep]
After every stage src/sanity_check.py checks its outputs (results/sanity.json, loud "!!! SANITY" lines).
At the end: make_figures.py (figures + summary table; PDF copies to report/figures/ for non-smoke results),
stats.py (binomial CIs + McNemar tests), a final sanity pass (expected files/keys, report placeholders)
and manifest.py (sha256 of every checkpoint / ONNX / result file -> results/manifest.json).

--resume skips a stage when its output JSON exists AND the provenance stored in it matches: the same stage
command-line arguments and the same code hash (stage script + the src/ modules it imports). A stage also re-runs
when one of its upstream stages ran in this invocation or has a newer stored result (e.g. FP32 re-trained earlier). train/qat additionally get --resume, so an interrupted
training continues from its *_last.pth checkpoint (not when the re-run is caused by a changed upstream stage;
qat.py also refuses a *_last.pth whose FP32 checkpoint sha256 differs and starts from epoch 1).

Full stdout/stderr of every stage is saved to results/logs/<stage>_<arch>.log; the console shows the
same output without Python warning lines. Stage timings -> results/run_all_timing.json.

Examples:
    python src/run_all.py --smoke                       # tiny end-to-end check (both archs)
    python src/run_all.py --stages train_fp32           # step 1: FP32 only, then inspect results/sanity.json
    python src/run_all.py --resume                      # step 2: everything else (FP32 is skipped)
    python src/run_all.py --archs mobilenet_v2 --stages ptq export bench --stop-on-fail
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
STAGES = ("train", "ptq", "qat", "export", "bench", "sens", "intarith", "sat", "bitwidth")
ALIASES = {"train_fp32": "train", "export_onnx": "export", "benchmark": "bench", "sensitivity": "sens",
           "intarith_check": "intarith", "saturation": "sat", "saturation_check": "sat", "bitwidth_sweep": "bitwidth"}
SCRIPTS = {"train": "train_fp32.py", "ptq": "ptq.py", "qat": "qat.py", "export": "export_onnx.py",
           "bench": "benchmark.py", "sens": "sensitivity.py", "intarith": "intarith_check.py",
           "sat": "saturation_check.py", "bitwidth": "bitwidth_sweep.py"}
# a stage re-runs (even with --resume) when one of these upstream stages ran in this invocation
DEPS = {"ptq": {"train"}, "qat": {"train"}, "export": {"train", "ptq", "qat"}, "bench": {"train", "ptq", "qat", "export"},
        "sens": {"train"}, "intarith": {"ptq"}, "sat": {"ptq"}, "bitwidth": {"train"}}
NOISE = ("Warning", "warnings.warn", "warn(", "device=storage.device", "_check_is_size", "torch.tensor(",
         "return torch.", "  return ")
VOLATILE_ARGS = {"--resume"}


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


def stage_record(res: Path, stage: str, tag: str, scheme: str | None = None):
    """(result record holding 'provenance', list of files that must exist) for a stage, or (None, [])."""
    L = lambda n: common.load_json(res / n, None)  # noqa: E731
    if stage == "train":
        r = L(f"train_fp32_{tag}.json")
        return r, [r["checkpoint"]] if r else []
    if stage == "ptq":
        r = L(f"ptq_{tag}.json")
        files = [res / f"ablation_calibration_{tag}.json"] + ([s["checkpoint"] for s in r["schemes"].values()] if r else [])
        return r, files
    if stage == "qat":
        r = L(f"qat_{tag}_{scheme}.json")
        return r, ([r["checkpoints"]["fq"], r["checkpoints"]["int8"]] if r else [])
    if stage in ("export", "bench", "intarith"):
        name = {"export": "onnx_verification.json", "bench": "benchmark.json", "intarith": "intarith_check.json"}[stage]
        r = (L(name) or {}).get(tag)
        files = [v["onnx_path"] for v in r["variants"].values() if v.get("status") == "ok"] if (r and stage == "export") else []
        return r, files
    name = {"sens": f"sensitivity_{tag}.json", "sat": f"saturation_{tag}.json", "bitwidth": f"bitwidth_{tag}.json"}[stage]
    return L(name), []


def _norm(argv) -> list[str]:
    return [a for a in map(str, argv) if a not in VOLATILE_ARGS]


def upstream_newer(res: Path, stage: str, tag: str, created: str, qat_schemes) -> list[str]:
    """Upstream stages whose stored result is newer than this stage's result (e.g. FP32 re-trained in an earlier
    invocation): the downstream result is then stale even if its own arguments and code are unchanged."""
    newer = []
    for dep in sorted(DEPS.get(stage, set())):
        for sch in (qat_schemes if dep == "qat" else [None]):
            rec, _ = stage_record(res, dep, tag, sch)
            t = ((rec or {}).get("provenance") or {}).get("created")
            if t and created and t > created:
                newer.append(dep if sch is None else f"qat_{sch}")
    return newer


def can_skip(res: Path, stage: str, tag: str, cmd: list[str], scheme: str | None, ignore_code: bool,
             qat_schemes=()) -> tuple[bool, str]:
    rec, files = stage_record(res, stage, tag, scheme)
    if not rec:
        return False, "no previous result"
    prov = rec.get("provenance")
    if not prov:
        return False, "previous result has no provenance (older code)"
    # checked first: the reason decides whether train/qat may continue from their *_last.pth
    newer = upstream_newer(res, stage, tag, prov.get("created"), qat_schemes)
    if newer:
        return False, f"upstream result(s) {newer} are newer than this stage's result"
    if rec.get("smoke") is not None and bool(rec.get("smoke")) != ("--smoke" in cmd):
        return False, "smoke flag differs"
    if _norm(prov.get("argv", [])) != _norm(cmd[2:]):
        return False, f"arguments differ: stored {_norm(prov.get('argv', []))} vs now {_norm(cmd[2:])}"
    code = common.code_hash(SCRIPTS[stage])
    if not ignore_code and prov.get("code_hash") != code:
        return False, f"code changed (hash {prov.get('code_hash')} -> {code})"
    missing = [str(f) for f in files if not Path(f).exists()]
    if missing:
        return False, f"output files missing: {missing[:2]}"
    return True, f"up to date (code {code}, {prov.get('created')})"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--archs", nargs="+", default=list(common.ARCHS), choices=list(common.ARCHS))
    p.add_argument("--act", choices=("relu", "relu6"), default="relu")
    p.add_argument("--stages", nargs="+", default=list(STAGES), choices=list(STAGES) + list(ALIASES))
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--fp32-epochs", type=int, default=None)
    p.add_argument("--qat-epochs", type=int, default=None)
    p.add_argument("--qat-schemes", nargs="+", default=list(common.QAT_SCHEMES), choices=list(common.QAT_SCHEMES))
    p.add_argument("--threads", type=int, nargs="+", default=None, help="benchmark intra-op threads")
    p.add_argument("--results-dir", default=None)
    p.add_argument("--ckpt-dir", default=None)
    p.add_argument("--resume", action="store_true",
                   help="skip stages whose stored results match the current arguments and code; resume training")
    p.add_argument("--resume-ignore-code", action="store_true",
                   help="with --resume: ignore code-hash differences (only compare arguments)")
    p.add_argument("--stop-on-fail", action="store_true",
                   help="abort the whole run after a stage that crashes or fails a hard sanity check")
    p.add_argument("--no-sanity", action="store_true")
    args = p.parse_args()
    stages = [ALIASES.get(s, s) for s in args.stages]
    stages = [s for s in STAGES if s in stages]

    res_dir = Path(args.results_dir or (common.ROOT / ("results_smoke" if args.smoke else "results")))
    ckpt_dir = Path(args.ckpt_dir or (common.ROOT / ("checkpoints_smoke" if args.smoke else "checkpoints")))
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
    failures, sanity_fails, aborted = [], [], False
    t_all = time.perf_counter()

    def sanity(tag, stage_name):
        if args.no_sanity:
            return 0
        cmd = [py, str(SRC / "sanity_check.py"), "--results-dir", str(res_dir), "--ckpt-dir", str(ckpt_dir),
               "--arch", tag, "--stage", stage_name, "--strict"] + (["--smoke"] if args.smoke else [])
        rc, _ = run_stage(f"sanity:{stage_name}:{tag}", cmd, res_dir / "logs" / f"sanity_{stage_name}_{tag}.log")
        return rc

    for arch in args.archs:
        a = ["--arch", arch] + base
        tag = arch if not (arch == "mobilenet_v2" and args.act == "relu6") else "mobilenet_v2_relu6"
        plan = []  # (timing name, stage, scheme, cmd)
        for st in stages:
            script = [py, str(SRC / SCRIPTS[st]), *a]
            if st == "train":
                plan.append(("train", st, None, script + (["--epochs", str(args.fp32_epochs)] if args.fp32_epochs else [])))
            elif st == "qat":
                for s in args.qat_schemes:
                    plan.append((f"qat_{s}", st, s, script + ["--scheme", s] +
                                 (["--epochs", str(args.qat_epochs)] if args.qat_epochs else [])))
            elif st == "export":
                plan.append(("export", st, None, script + ["--qat-schemes", *args.qat_schemes]))
            elif st == "bench":
                plan.append(("bench", st, None, script + (["--threads", *map(str, args.threads)] if args.threads else [])))
            else:
                plan.append((st, st, None, script))
        ran: set[str] = set()
        for name, st, scheme, cmd in plan:
            if args.resume:
                if DEPS.get(st, set()) & ran:
                    why, skip = f"upstream stage(s) {sorted(DEPS[st] & ran)} re-ran", False
                else:
                    skip, why = can_skip(res_dir, st, tag, cmd, scheme, args.resume_ignore_code, args.qat_schemes)
                if skip:
                    print(f"\n=== [{name}:{tag}] SKIPPED (--resume): {why}", flush=True)
                    timing.setdefault(tag, {})[name] = {**timing.get(tag, {}).get(name, {}), "skipped_at": common.now_iso()}
                    common.save_json(timing, res_dir / "run_all_timing.json")
                    continue
                print(f"\n=== [{name}:{tag}] running (--resume): {why}", flush=True)
                # continue an interrupted training run, but never from a *_last.pth built on an upstream result
                # that has since changed (qat.py additionally checks the FP32 checkpoint sha256 itself)
                if st in ("train", "qat") and "upstream" not in why:
                    cmd = cmd + ["--resume"]
            rc, dt = run_stage(f"{name}:{tag}", cmd, res_dir / "logs" / f"{name}_{tag}.log")
            ran.add(st)
            timing.setdefault(tag, {})[name] = {"seconds": round(dt, 1), "returncode": rc, "smoke": args.smoke,
                                                "finished": common.now_iso()}
            common.save_json(timing, res_dir / "run_all_timing.json")
            print(f"<<< [{name}:{tag}] returncode {rc}  ({dt / 60:.1f} min)", flush=True)
            if rc != 0:
                failures.append(f"{name}:{tag}")
                common.log_error(res_dir, f"run_all_{name}_{tag}", None,
                                 text=f"stage failed with return code {rc}; see {res_dir / 'logs' / f'{name}_{tag}.log'}")
                print(f"!!! stage {name} failed for {tag}; skipping its remaining stages")
                aborted = args.stop_on_fail
                break
            src = sanity(tag, name if st == "qat" else st)
            if src == 2:
                sanity_fails.append(f"{name}:{tag}")
                if args.stop_on_fail:
                    print(f"!!! --stop-on-fail: hard sanity failure after {name}:{tag}; aborting the run")
                    aborted = True
                    break
        if aborted:
            break
    for nm, script, extra in (("figures", "make_figures.py", []), ("stats", "stats.py", [])):
        run_stage(nm, [py, str(SRC / script), "--results-dir", str(res_dir), *extra], res_dir / "logs" / f"{nm}.log")
    if not args.no_sanity:
        final = stages + (["final"] if set(stages) == set(STAGES) and not aborted else [])
        run_stage("sanity:all", [py, str(SRC / "sanity_check.py"), "--results-dir", str(res_dir), "--ckpt-dir",
                                 str(ckpt_dir), "--arch", *[a if not (a == "mobilenet_v2" and args.act == "relu6")
                                                           else "mobilenet_v2_relu6" for a in args.archs],
                                 "--stage", *final, "--qat-schemes", *args.qat_schemes]
                  + (["--smoke"] if args.smoke else []), res_dir / "logs" / "sanity_all.log")
    run_stage("manifest", [py, str(SRC / "manifest.py"), "--results-dir", str(res_dir), "--ckpt-dir", str(ckpt_dir)],
              res_dir / "logs" / "manifest.log")
    print(f"\n[run_all] total {(time.perf_counter() - t_all) / 60:.1f} min; stage failures: {failures or 'none'}; "
          f"hard sanity failures: {sanity_fails or 'none'}{'; ABORTED (--stop-on-fail)' if aborted else ''}")
    print(f"[run_all] sanity report: {res_dir / 'sanity.json'}")
    sys.exit(1 if (failures or (aborted and sanity_fails)) else 0)


if __name__ == "__main__":
    main()
