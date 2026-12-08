"""Stage 2 - PyTorch eager-mode post-training static quantization (PTQ), CPU.

For each scheme (perchannel / pertensor / pertensor_hist / paper, see models.py):
fuse Conv+BN(+ReLU) -> attach observers -> calibrate on N validation batches -> convert to INT8
-> evaluate on the test set (CPU, quantized engine x86/fbgemm).
Also runs the calibration-size ablation (accuracy vs number of calibration batches).

Outputs
    checkpoints/{arch}_ptq_{scheme}_int8.pth       INT8 state_dict
    results/ptq_{arch}.json                        accuracy, calibration time, sizes per scheme
    results/ablation_calibration_{arch}.json       accuracy vs #calibration batches per scheme
    results/qparams/{arch}_torch_ptq_{scheme}.json/.npz   scales, zero-points, observer ranges
    results/preds|logits/{arch}_torch_ptq_{scheme}.npy    per-image test predictions / float16 logits

Example:
    python src/ptq.py --arch resnet18 --calib-batches 16 --ablation-batches 1 4 16 64
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

import common
import qparams
from data import TensorSplit, accuracy, accuracy_and_logits, calibration_batches, get_eval_splits
from models import calibrate, convert_int8, load_fp32, prepare_ptq


def run_ptq(fp32, scheme, batches):
    t0 = time.perf_counter()
    prepared = prepare_ptq(fp32, scheme)
    calibrate(prepared, batches)
    t_cal = time.perf_counter() - t0
    q = convert_int8(prepared)
    return q, t_cal, prepared


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_common_args(p)
    p.add_argument("--schemes", nargs="+", default=["perchannel", "pertensor", "pertensor_hist", "paper"],
                   choices=list(common.SCHEMES))
    p.add_argument("--calib-batches", type=int, default=None, help="default 16 (2 with --smoke)")
    p.add_argument("--calib-batch-size", type=int, default=32)
    p.add_argument("--ablation-batches", type=int, nargs="*", default=None,
                   help="calibration-size ablation; default 1 4 16 64 (1 2 with --smoke); empty list disables")
    p.add_argument("--ablation-schemes", nargs="+", default=["perchannel", "pertensor", "paper"])
    p.add_argument("--ablation-eval", choices=("val", "test"), default="val",
                   help="split used to score the calibration ablation. 'val' (default) = the validation images "
                        "AFTER the largest calibration set, so scoring never overlaps calibration; test is kept "
                        "for the headline numbers only")
    p.add_argument("--engine", default="x86")
    args = p.parse_args()
    if args.calib_batches is None:
        args.calib_batches = 2 if args.smoke else 16
    if args.ablation_batches is None:
        args.ablation_batches = [1, 2] if args.smoke else [1, 4, 16, 64]
    args = common.finalize_args(args)
    tag = common.arch_tag(args)
    common.print_header(f"[ptq] {tag}", args)
    common.seed_everything(args.seed)
    engine = common.set_quant_engine(args.engine)
    print(f"quantized engine: {engine}")

    ckpt_dir, res_dir = Path(args.ckpt_dir), Path(args.results_dir)
    fp32 = load_fp32(ckpt_dir / f"{tag}_fp32.pth", args.arch, args.act)
    val, test = get_eval_splits(args.data_dir, args.val_subset, args.test_subset)
    fp32_test, lg = accuracy_and_logits(fp32, test, "cpu", args.eval_batch_size)
    common.save_preds(res_dir, tag, "torch_fp32", lg, test.y)
    fp32_val = accuracy(fp32, val, "cpu", args.eval_batch_size)
    print(f"FP32 (CPU) val {fp32_val:.2f}%  test {fp32_test:.2f}%")

    batches = calibration_batches(val, args.calib_batches, args.calib_batch_size)
    out = {"arch": tag, "engine": engine, "calib_batches": args.calib_batches,
           "val_top1_note": "val_top1 uses the full val split, which contains the calibration images "
                            "(val[0:calib_images]); test_top1 is the headline number",
           "calib_batch_size": args.calib_batch_size, "calib_images": sum(len(b) for b in batches),
           "n_val": len(val), "n_test": len(test), "fp32": {"val_top1": fp32_val, "test_top1": fp32_test,
                                                           "state_dict_mb": common.state_dict_size_mb(fp32)},
           "schemes": {}, "smoke": args.smoke, "provenance": common.provenance(args)}
    for scheme in args.schemes:
        q, t_cal, prepared = run_ptq(fp32, scheme, batches)
        t0 = time.perf_counter()
        test_acc, lg = accuracy_and_logits(q, test, "cpu", args.eval_batch_size)
        t_eval = time.perf_counter() - t0
        val_acc = accuracy(q, val, "cpu", args.eval_batch_size)
        path = ckpt_dir / f"{tag}_ptq_{scheme}_int8.pth"
        torch.save(q.state_dict(), path)
        common.save_preds(res_dir, tag, f"torch_ptq_{scheme}", lg, test.y)
        qparams.save_torch(res_dir, tag, f"torch_ptq_{scheme}", q, prepared, {"scheme": scheme, "checkpoint": str(path)})
        out["schemes"][scheme] = {"test_top1": test_acc, "val_top1": val_acc, "drop_vs_fp32": fp32_test - test_acc,
                                  "calib_time_s": t_cal, "test_eval_time_s": t_eval,
                                  "state_dict_mb": common.state_dict_size_mb(q), "checkpoint": str(path),
                                  "qconfig": str(q.qconfig) if hasattr(q, "qconfig") else None}
        print(f"PTQ {scheme:15s} test {test_acc:.2f}% (drop {fp32_test - test_acc:+.2f})  val {val_acc:.2f}%  "
              f"calib {t_cal:.1f}s", flush=True)
    common.save_json(out, res_dir / f"ptq_{tag}.json")

    if args.ablation_batches:
        n_cal_max = max(args.ablation_batches) * args.calib_batch_size
        if args.ablation_eval == "test":
            eval_split, eval_desc = test, f"test ({len(test)} images)"
        else:
            eval_split = TensorSplit(val.x[n_cal_max:], val.y[n_cal_max:])
            eval_desc = (f"val[{n_cal_max}:{len(val)}] ({len(eval_split)} images; disjoint from every calibration "
                         f"set, which are val[0:k*{args.calib_batch_size}])")
            if len(eval_split) < 500:
                print(f"[ptq] WARNING: only {len(eval_split)} disjoint validation images for the ablation")
        fp32_abl = accuracy(fp32, eval_split, "cpu", args.eval_batch_size)
        abl = {"arch": tag, "engine": engine, "eval_split": args.ablation_eval, "eval_desc": eval_desc,
               "n_eval": len(eval_split), "calib_batch_size": args.calib_batch_size,
               "fp32_top1": fp32_abl, "results": {}, "smoke": args.smoke, "provenance": common.provenance(args)}
        for scheme in args.ablation_schemes:
            rows = []
            for nb in args.ablation_batches:
                b = calibration_batches(val, nb, args.calib_batch_size)
                q, t_cal, _ = run_ptq(fp32, scheme, b)
                acc = accuracy(q, eval_split, "cpu", args.eval_batch_size)
                rows.append({"calib_batches": nb, "calib_images": sum(len(x) for x in b), "top1": acc,
                             "calib_time_s": t_cal})
                print(f"  ablation {scheme:12s} batches={nb:3d} ({rows[-1]['calib_images']} img) -> {acc:.2f}%",
                      flush=True)
            abl["results"][scheme] = rows
        common.save_json(abl, res_dir / f"ablation_calibration_{tag}.json")
    common.write_env(args.results_dir, engine)


if __name__ == "__main__":
    main()
