"""Stage 10 - bit-depth sweep with fake quantization (PTQ, no retraining), weights x activations in {4..8} bits.

Purpose: test the paper's claims from Tables 4.7 / 4.8 ("weights are more sensitive to reduced quantization bit
depth than activations"; 8 and 7 bits are close to float) and the 7- vs 8-bit row of Table 4.3, on CIFAR-10.
NB: the paper's numbers come from quantization-aware *training*; this sweep is post-training (calibrate only),
so absolute drops are larger, and only the *ordering* (weights vs activations) is compared.

Scheme (paper style, generalised to b bits): BN folded into the conv weights (eval fusion), then
  activations  per-tensor affine, uint [0, 2^a - 1], ranges = MinMax over the calibration images;
  weights      per-tensor affine, int [-(2^(w-1) - 1), 2^(w-1) - 1]  (b = 8 gives the paper's [-127, 127]);
  ``perchannel`` granularity: same weight range, symmetric, one scale per output channel.
Implemented with torch.ao FakeQuantize (MinMaxObserver / PerChannelMinMaxObserver) inserted by prepare_qat on
the BN-folded model; calibration runs with fake quantization off (as in eager PTQ: observers see the float
network), then observers are frozen and fake quantization is switched on. Runs on --device (GPU if available).

Grid: w_bits x a_bits in --bits (default 4 5 6 7 8), plus weight-only rows (activations float) and
activation-only rows (weights float). Calibration = the usual first --calib-batches x 32 validation images
(default 16 -> val[0:512]); evaluation = --subset validation images starting at --eval-start (default
val[2048:4048]), disjoint from calibration and identical to the calibration ablation's split.

Outputs
    results/bitwidth_{arch}.json, results/bitwidth_{arch}.csv, results/figures/bitwidth_{arch}.png/.pdf

Example:
    python src/bitwidth_sweep.py --arch mobilenet_v2 --granularities pertensor perchannel
"""
from __future__ import annotations

import argparse
import copy
import csv
import time
from pathlib import Path

import torch
import torch.ao.quantization as tq
from torch.ao.quantization import FakeQuantize, MinMaxObserver, PerChannelMinMaxObserver, QConfig

import common
from data import TensorSplit, accuracy, calibration_batches, get_eval_splits
from models import fused_float, load_fp32

FLOAT = 32  # marker for "not quantized" in the json / csv


def make_qconfig(w_bits: int, a_bits: int, granularity: str) -> QConfig:
    if a_bits >= FLOAT:
        act = torch.nn.Identity
    else:
        act = FakeQuantize.with_args(observer=MinMaxObserver, quant_min=0, quant_max=2 ** a_bits - 1,
                                     dtype=torch.quint8, qscheme=torch.per_tensor_affine, reduce_range=False)
    if w_bits >= FLOAT:
        wt = torch.nn.Identity
    elif granularity == "perchannel":
        wt = FakeQuantize.with_args(observer=PerChannelMinMaxObserver, quant_min=-(2 ** (w_bits - 1) - 1),
                                    quant_max=2 ** (w_bits - 1) - 1, dtype=torch.qint8,
                                    qscheme=torch.per_channel_symmetric, ch_axis=0)
    else:
        wt = FakeQuantize.with_args(observer=MinMaxObserver, quant_min=-(2 ** (w_bits - 1) - 1),
                                    quant_max=2 ** (w_bits - 1) - 1, dtype=torch.qint8,
                                    qscheme=torch.per_tensor_affine)
    return QConfig(activation=act, weight=wt)


@torch.no_grad()
def evaluate_config(fused, w_bits, a_bits, gran, calib, ev, device, bs) -> float:
    m = copy.deepcopy(fused).train()
    m.qconfig = make_qconfig(w_bits, a_bits, gran)
    tq.prepare_qat(m, inplace=True)
    m = m.to(device).eval()
    m.apply(tq.disable_fake_quant)
    m.apply(tq.enable_observer)
    for xb in calib:
        m(xb.to(device))
    m.apply(tq.disable_observer)
    m.apply(tq.enable_fake_quant)
    return accuracy(m, ev, device, bs)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_common_args(p)
    p.add_argument("--bits", type=int, nargs="+", default=[4, 5, 6, 7, 8])
    p.add_argument("--granularities", nargs="+", default=["pertensor", "perchannel"],
                   choices=("pertensor", "perchannel"))
    p.add_argument("--calib-batches", type=int, default=None, help="default 16 (2 with --smoke)")
    p.add_argument("--calib-batch-size", type=int, default=32)
    p.add_argument("--eval-start", type=int, default=None, help="first val index scored; default 2048 (128 smoke)")
    p.add_argument("--subset", type=int, default=None, help="val images scored; default 2000 (256 with --smoke)")
    args = p.parse_args()
    if args.calib_batches is None:
        args.calib_batches = 2 if args.smoke else 16
    if args.eval_start is None:
        args.eval_start = 128 if args.smoke else 2048
    if args.subset is None:
        args.subset = 256 if args.smoke else 2000
    args = common.finalize_args(args)
    tag = common.arch_tag(args)
    common.print_header(f"[bitwidth_sweep] {tag}", args)
    common.seed_everything(args.seed)
    device = common.get_device(args.device)
    res_dir = Path(args.results_dir)
    n_cal = args.calib_batches * args.calib_batch_size
    if args.eval_start < n_cal:
        raise SystemExit(f"--eval-start {args.eval_start} overlaps the calibration images val[0:{n_cal}]")

    fp32 = load_fp32(Path(args.ckpt_dir) / f"{tag}_fp32.pth", args.arch, args.act)
    val, _ = get_eval_splits(args.data_dir, args.val_subset, test_subset=1)
    calib = calibration_batches(val, args.calib_batches, args.calib_batch_size)
    ev = TensorSplit(val.x[args.eval_start:args.eval_start + args.subset],
                     val.y[args.eval_start:args.eval_start + args.subset])
    fused = fused_float(fp32)
    fp32_acc = accuracy(fused.to(device), ev, device, args.eval_batch_size)
    fused = fused.cpu()
    print(f"FP32 (BN folded) on val[{args.eval_start}:{args.eval_start + len(ev)}] = {fp32_acc:.2f}% "
          f"({len(ev)} images); calibration val[0:{n_cal}]")

    bits = sorted(args.bits)
    rows, grids, w_only, a_only = [], {}, {}, {}
    t0 = time.perf_counter()

    def run(w, a, g):
        acc = evaluate_config(fused, w, a, g, calib, ev, device, args.eval_batch_size)
        rows.append({"granularity": g, "w_bits": w, "a_bits": a, "top1": acc, "drop_pp": fp32_acc - acc})
        print(f"  {g:10s} W{w if w < FLOAT else 'fp':>2} A{a if a < FLOAT else 'fp':>2} -> {acc:6.2f}% "
              f"(drop {fp32_acc - acc:+.2f})", flush=True)
        return acc

    for g in args.granularities:
        grids[g] = [[run(w, a, g) for a in bits] for w in bits]  # rows = weight bits, cols = activation bits
        w_only[g] = {str(w): run(w, FLOAT, g) for w in bits}
    a_only = {str(a): run(FLOAT, a, args.granularities[0]) for a in bits}  # weights float: granularity irrelevant
    ix = {b: i for i, b in enumerate(bits)}
    summary = {}
    for g, grid in grids.items():
        s = {}
        if 8 in ix:
            s["w8a8"] = grid[ix[8]][ix[8]]
        if 7 in ix:
            s["w7a7"] = grid[ix[7]][ix[7]]
        if 7 in ix and 8 in ix:
            s["w8a8_minus_w7a7_pp"] = s["w8a8"] - s["w7a7"]
        lo, hi = bits[0], bits[-1]
        s[f"w{lo}a{hi}"] = grid[ix[lo]][ix[hi]]
        s[f"w{hi}a{lo}"] = grid[ix[hi]][ix[lo]]
        # weights more sensitive than activations: lowering weights to b bits (activations at max bits) hurts more
        # than lowering activations to b bits (weights at max bits), for each b < max
        diffs = {str(b): grid[ix[hi]][ix[b]] - grid[ix[b]][ix[hi]] for b in bits if b < hi}
        s["acc_a_low_minus_w_low_pp"] = diffs
        s["weights_more_sensitive_all_bits"] = all(v >= 0 for v in diffs.values()) if diffs else None
        s["weights_more_sensitive_count"] = sum(v > 0 for v in diffs.values())
        s["mean_drop_by_w_bits"] = {str(w): sum(fp32_acc - v for v in grid[ix[w]]) / len(bits) for w in bits}
        s["mean_drop_by_a_bits"] = {str(a): sum(fp32_acc - grid[ix[w]][ix[a]] for w in bits) / len(bits) for a in bits}
        summary[g] = s
    wo, ao = w_only[args.granularities[0]], a_only
    only_cmp = {str(b): ao[str(b)] - wo[str(b)] for b in bits}
    out = {"arch": tag, "device": str(device), "bits": bits, "granularities": args.granularities,
           "grid_layout": "top1[granularity][i][j]: weights = bits[i], activations = bits[j]",
           "scheme": {"activations": "per-tensor affine uint [0, 2^a-1], MinMax", "weights_pertensor":
                      "per-tensor affine int [-(2^(w-1)-1), 2^(w-1)-1], MinMax", "weights_perchannel":
                      "per-channel symmetric int [-(2^(w-1)-1), 2^(w-1)-1], MinMax", "bn": "folded (eval fusion)",
                      "method": "post-training fake quantization (FakeQuantize), no retraining"},
           "calib_images": n_cal, "calib_desc": f"val[0:{n_cal}]", "eval_desc":
           f"val[{args.eval_start}:{args.eval_start + len(ev)}] (disjoint from calibration)", "n_eval": len(ev),
           "fp32_top1": fp32_acc, "top1": grids, "weight_only_top1": w_only, "act_only_top1": a_only,
           "act_only_minus_weight_only_pp": only_cmp,
           "summary": summary, "rows": rows, "time_s": time.perf_counter() - t0, "smoke": args.smoke,
           "provenance": common.provenance(args)}
    g0 = args.granularities[0]
    out["headline"] = {"granularity": g0, **{k: v for k, v in summary[g0].items() if not isinstance(v, dict)},
                       "weight_only_lowest_bits_top1": wo[str(bits[0])], "act_only_lowest_bits_top1": ao[str(bits[0])]}
    common.save_json(out, res_dir / f"bitwidth_{tag}.json")
    with open(res_dir / f"bitwidth_{tag}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    try:
        import make_figures
        make_figures.fig_bitwidth(res_dir, tag)
    except Exception as e:  # noqa: BLE001
        common.log_error(res_dir, f"{tag}_bitwidth_figure", e)
    print(f"[bitwidth_sweep] {len(rows)} configs in {out['time_s']:.0f}s -> {res_dir / f'bitwidth_{tag}.json'}")


if __name__ == "__main__":
    main()
