"""Stage 6 - diagnose quantization-sensitive layers (PTQ, PyTorch eager, CPU).

For every quantizable layer (conv / conv+relu / linear of the BN-folded model):
 (a) activation SQNR (dB) between the FP32 output and the de-quantized INT8 output of the *same* layer,
     measured with forward hooks on one calibration-sized batch. Errors accumulate along the network
     (same definition as torch.ao.ns._numeric_suite.compare_model_outputs).
 (b) one-at-a-time ablation: the whole network is INT8 except layer i, which runs in FP32
     (DeQuantStub -> float layer -> QuantStub; the QuantStub re-uses the layer's calibrated output
     observer, so no re-calibration is needed). Accuracy recovery = acc(layer i in FP32) - acc(all INT8),
     measured on a validation subset that is disjoint from the calibration images.
 (c) weight statistics of the BN-folded weights: max|w|, per-tensor range vs per-output-channel ranges,
     "levels used" by the median channel under per-tensor quantization (= 255 * median channel range /
     tensor range), and weight SQNR under per-tensor affine vs per-channel symmetric int8 quantization.
     This explains why depthwise convs (1 input channel per filter, BN folding scales each channel
     independently) suffer under per-tensor (paper-style) quantization.

Outputs
    results/sensitivity_{arch}_{scheme}.csv, results/weight_stats_{arch}.csv,
    results/sensitivity_{arch}.json, results/figures/sensitivity_{arch}.png

Example:
    python src/sensitivity.py --arch mobilenet_v2 --schemes pertensor perchannel --subset 2000
"""
from __future__ import annotations

import argparse
import copy
import csv
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.ao.quantization as tq
from torch.ao.quantization import MinMaxObserver, PerChannelMinMaxObserver

import common
from data import TensorSplit, accuracy, get_eval_splits
from models import calibrate, conv_of, convert_int8, fused_float, layer_kind, load_fp32, prepare_ptq, quant_layer_names


def sqnr_db(ref: torch.Tensor, test: torch.Tensor) -> float:
    ref, test = ref.float(), test.float()
    noise = (ref - test).pow(2).sum().item()
    sig = ref.pow(2).sum().item()
    if noise == 0:
        return float("inf")
    return 10.0 * math.log10(max(sig, 1e-30) / noise)


def spearman(a: list, b: list) -> float | None:
    """Spearman rank correlation (average ranks for ties); None if undefined."""
    import pandas as pd
    if len(a) < 3:
        return None
    ra, rb = pd.Series(a, dtype=float).rank(), pd.Series(b, dtype=float).rank()
    if ra.std() == 0 or rb.std() == 0:
        return None
    return float(ra.corr(rb))


def weight_stats(fused: nn.Module, names: list[str]) -> list[dict]:
    rows = []
    for i, n in enumerate(names):
        m = fused.get_submodule(n)
        c = conv_of(m)
        w = c.weight.detach().float()
        wc = w.reshape(w.shape[0], -1)
        ch_rng = (wc.max(1).values - wc.min(1).values)
        t_rng = (w.max() - w.min()).item()
        # per-tensor affine int8 (paper-style, one scale/zero-point per layer)
        ob = MinMaxObserver(dtype=torch.qint8, qscheme=torch.per_tensor_affine)
        ob(w)
        s, z = ob.calculate_qparams()
        w_pt = torch.quantize_per_tensor(w, float(s), int(z), torch.qint8).dequantize()
        # per-channel symmetric int8 (PyTorch x86 default)
        obc = PerChannelMinMaxObserver(ch_axis=0, dtype=torch.qint8, qscheme=torch.per_channel_symmetric)
        obc(w)
        sc, zc = obc.calculate_qparams()
        w_pc = torch.quantize_per_channel(w, sc, zc.to(torch.int64), 0, torch.qint8).dequantize()
        rows.append({
            "idx": i, "layer": n, "kind": layer_kind(m),
            "in_ch": getattr(c, "in_channels", getattr(c, "in_features", None)),
            "out_ch": getattr(c, "out_channels", getattr(c, "out_features", None)),
            "groups": getattr(c, "groups", 1), "n_weights": w.numel(),
            "w_max_abs": w.abs().max().item(), "w_tensor_range": t_rng,
            "w_ch_range_median": ch_rng.median().item(), "w_ch_range_min": ch_rng.min().item(),
            "w_range_ratio_tensor_over_median_ch": t_rng / max(ch_rng.median().item(), 1e-12),
            "levels_median_ch_pertensor": 255.0 * ch_rng.median().item() / max(t_rng, 1e-12),
            "frac_ch_below_8_levels_pertensor": (255.0 * ch_rng / max(t_rng, 1e-12) < 8).float().mean().item(),
            "w_sqnr_pertensor_db": sqnr_db(w, w_pt), "w_sqnr_perchannel_db": sqnr_db(w, w_pc),
        })
    return rows


@torch.no_grad()
def activation_sqnr(fused: nn.Module, q: nn.Module, names: list[str], x: torch.Tensor) -> dict:
    acts_f, acts_q, hooks = {}, {}, []
    for n in names:
        hooks.append(fused.get_submodule(n).register_forward_hook(
            lambda mod, i, o, n=n: acts_f.__setitem__(n, o.detach().clone())))
        hooks.append(q.get_submodule(n).register_forward_hook(
            lambda mod, i, o, n=n: acts_q.__setitem__(n, o.dequantize() if o.is_quantized else o.detach().clone())))
    fused(x)
    q(x)
    for h in hooks:
        h.remove()
    return {n: sqnr_db(acts_f[n], acts_q[n]) for n in names if n in acts_f and n in acts_q}


def keep_layer_float(prepared: nn.Module, fused: nn.Module, name: str, qconfig) -> nn.Module:
    """Copy of a calibrated prepared model in which layer `name` will stay FP32 after convert()."""
    m = copy.deepcopy(prepared)
    prep_layer = m.get_submodule(name)
    float_layer = copy.deepcopy(fused.get_submodule(name))
    float_layer.qconfig = None
    for sub in float_layer.modules():
        sub.qconfig = None
    deq = tq.DeQuantStub()
    deq.qconfig = qconfig
    qs = tq.QuantStub()
    qs.qconfig = qconfig
    qs.activation_post_process = copy.deepcopy(prep_layer.activation_post_process)  # calibrated output range
    wrapper = nn.Sequential(deq, float_layer, qs)
    parent_name, child = name.rsplit(".", 1) if "." in name else ("", name)
    parent = m.get_submodule(parent_name) if parent_name else m
    setattr(parent, child, wrapper)
    return m


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_common_args(p)
    p.add_argument("--schemes", nargs="+", default=["pertensor", "perchannel", "paper"], choices=list(common.SCHEMES))
    p.add_argument("--subset", type=int, default=None, help="val images for the ablation; default 2000 (256 smoke)")
    p.add_argument("--calib-batches", type=int, default=None, help="default 8 (2 with --smoke)")
    p.add_argument("--calib-batch-size", type=int, default=32)
    p.add_argument("--max-layers", type=int, default=None, help="limit the one-at-a-time ablation (default all; 6 smoke)")
    p.add_argument("--engine", default="x86")
    args = p.parse_args()
    if args.subset is None:
        args.subset = 256 if args.smoke else 2000
    if args.calib_batches is None:
        args.calib_batches = 2 if args.smoke else 8
    if args.max_layers is None and args.smoke:
        args.max_layers = 6
    args = common.finalize_args(args)
    tag = common.arch_tag(args)
    common.print_header(f"[sensitivity] {tag}", args)
    common.seed_everything(args.seed)
    engine = common.set_quant_engine(args.engine)
    res_dir = Path(args.results_dir)

    fp32 = load_fp32(Path(args.ckpt_dir) / f"{tag}_fp32.pth", args.arch, args.act)
    val, _ = get_eval_splits(args.data_dir, args.val_subset, test_subset=1)
    n_cal = args.calib_batches * args.calib_batch_size
    cal = [val.x[i:i + args.calib_batch_size] for i in range(0, n_cal, args.calib_batch_size)]
    ev = TensorSplit(val.x[n_cal:n_cal + args.subset], val.y[n_cal:n_cal + args.subset])
    if len(ev) < args.subset:
        print(f"[sensitivity] evaluation subset has only {len(ev)} images")
    fused = fused_float(fp32)
    names = quant_layer_names(fused)
    acc_fp32 = accuracy(fused, ev, "cpu", args.eval_batch_size)
    print(f"{len(names)} quantizable layers; FP32 acc on val subset ({len(ev)} img) = {acc_fp32:.2f}%")

    wstats = weight_stats(fused, names)
    with open(res_dir / f"weight_stats_{tag}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(wstats[0].keys()))
        w.writeheader()
        w.writerows(wstats)
    out = {"arch": tag, "engine": engine, "n_layers": len(names), "eval_split": "val subset disjoint from calibration",
           "n_eval": len(ev), "calib_images": n_cal, "acc_fp32": acc_fp32, "schemes": {}, "smoke": args.smoke,
           "provenance": common.provenance(args)}

    ablate = names if args.max_layers is None else names[:args.max_layers]
    for scheme in args.schemes:
        t0 = time.perf_counter()
        prepared = prepare_ptq(fp32, scheme)
        calibrate(prepared, cal)
        q = convert_int8(prepared)
        acc_q = accuracy(q, ev, "cpu", args.eval_batch_size)
        a_sqnr = activation_sqnr(fused, q, names, cal[0])
        print(f"[{scheme}] all-INT8 acc {acc_q:.2f}% (FP32 {acc_fp32:.2f}%)", flush=True)
        rows = []
        for i, n in enumerate(names):
            r = {**wstats[i], "act_sqnr_db": a_sqnr.get(n)}
            if n in ablate:
                qi = convert_int8(keep_layer_float(prepared, fused, n, prepared.qconfig))
                r["acc_layer_fp32"] = accuracy(qi, ev, "cpu", args.eval_batch_size)
                r["recovery_pp"] = r["acc_layer_fp32"] - acc_q
                print(f"  {i:2d} {n:28s} {r['kind']:9s} actSQNR {r['act_sqnr_db']:6.2f} dB  wSQNR pt/pc "
                      f"{r['w_sqnr_pertensor_db']:6.2f}/{r['w_sqnr_perchannel_db']:6.2f}  keep-FP32 acc "
                      f"{r['acc_layer_fp32']:.2f}% ({r['recovery_pp']:+.2f})", flush=True)
            else:
                r["acc_layer_fp32"], r["recovery_pp"] = None, None
            rows.append(r)
        with open(res_dir / f"sensitivity_{tag}_{scheme}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        ranked = sorted([r for r in rows if r["recovery_pp"] is not None], key=lambda r: -r["recovery_pp"])
        w_key = "w_sqnr_perchannel_db" if scheme == "perchannel" else "w_sqnr_pertensor_db"
        by_kind = {}
        for r in rows:
            by_kind.setdefault(r["kind"], []).append(r)
        out["schemes"][scheme] = {
            "acc_int8_all": acc_q, "drop_pp": acc_fp32 - acc_q, "time_s": time.perf_counter() - t0,
            "top5_sensitive": [{k: r[k] for k in ("layer", "kind", "recovery_pp", "act_sqnr_db", "w_sqnr_pertensor_db",
                                                  "w_sqnr_perchannel_db", "levels_median_ch_pertensor",
                                                  "w_range_ratio_tensor_over_median_ch")} for r in ranked[:5]],
            "spearman_wsqnr_recovery": spearman([r[w_key] for r in ranked], [r["recovery_pp"] for r in ranked]),
            "spearman_wsqnr_key": w_key,
            "spearman_actsqnr_recovery": spearman([r["act_sqnr_db"] for r in ranked], [r["recovery_pp"] for r in ranked]),
            "mean_by_kind": {k: {"n": len(v),
                                 "w_sqnr_pertensor_db": sum(x["w_sqnr_pertensor_db"] for x in v) / len(v),
                                 "w_sqnr_perchannel_db": sum(x["w_sqnr_perchannel_db"] for x in v) / len(v),
                                 "levels_median_ch_pertensor": sum(x["levels_median_ch_pertensor"] for x in v) / len(v),
                                 "frac_ch_below_8_levels_pertensor":
                                     sum(x["frac_ch_below_8_levels_pertensor"] for x in v) / len(v)}
                             for k, v in by_kind.items()},
            "layers": rows}
    # ---- flat headline keys (used by the report; documented in docs/RESULTS_SCHEMA.md) ----
    import statistics as st
    hs = "pertensor" if "pertensor" in out["schemes"] else next(iter(out["schemes"]))
    L = out["schemes"][hs]["layers"]
    ratios = [r["w_range_ratio_tensor_over_median_ch"] for r in wstats]
    dw = [r["w_range_ratio_tensor_over_median_ch"] for r in wstats if r["kind"] == "depthwise"]
    sq = [r["act_sqnr_db"] for r in L if r["act_sqnr_db"] is not None and math.isfinite(r["act_sqnr_db"])]
    out.update({
        "headline_scheme": hs,
        "ranked": [{"layer": r["layer"], "kind": r["kind"], "fp32_recovery_pp": r["recovery_pp"],
                    "acc_layer_fp32": r["acc_layer_fp32"], "sqnr_db": r["act_sqnr_db"],
                    "w_sqnr_pertensor_db": r["w_sqnr_pertensor_db"], "w_sqnr_perchannel_db": r["w_sqnr_perchannel_db"]}
                   for r in sorted([r for r in L if r["recovery_pp"] is not None], key=lambda r: -r["recovery_pp"])],
        "sqnr_median_db": st.median(sq) if sq else None,
        "range_ratio_definition": "per layer: (max(w)-min(w)) over the whole BN-folded weight tensor divided by the "
                                  "median over output channels of (max(w_c)-min(w_c))",
        "max_channel_range_ratio": max(ratios),
        "median_channel_range_ratio": st.median(ratios),
        "depthwise_median_channel_range_ratio": st.median(dw) if dw else None,
        "n_ablated_layers": len(ablate),
    })
    common.save_json(out, res_dir / f"sensitivity_{tag}.json")
    try:
        import make_figures
        make_figures.fig_sensitivity(res_dir, tag)
    except Exception as e:  # noqa: BLE001
        common.log_error(res_dir, f"{tag}_sensitivity_figure", e)
    print(f"[sensitivity] wrote sensitivity_{tag}.json / csv")


if __name__ == "__main__":
    main()
