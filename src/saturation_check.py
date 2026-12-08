"""Stage 8 - does the INT8 CPU kernel saturate? PyTorch INT8 output vs an exact (non-saturating) reference.

Motivation: fbgemm's AVX2 u8*s8 GEMM (CPUs without VNNI, e.g. this Ryzen 9 6900HS) uses vpmaddubsw, which adds
two u8*s8 products into a *saturating int16*. With full-range uint8 activations (the paper's scheme, no
reduce_range) one pair can reach 2*255*127 = 64770 > 32767, so the int16 can clip. PyTorch's default
qconfigs avoid this with reduce_range=True (7-bit activations: 2*127*128 = 32512 fits). The ``paper`` scheme
(models.py) deliberately keeps 8-bit activations; this script measures whether that costs accuracy.

Reference ("exact" = what a fake-quant / float simulation of the same quantized layer computes):
    acc   = sum (q1 - Z1)(q2 - Z2)            exact, in float64 (all partial sums are integers < 2^53)
    q3    = clamp(round_half_even((acc * S1*S2 + bias) / S3) + Z3, Z3 if fused ReLU else 0, 255)
This is the same float requantization that fbgemm performs, so without saturation the PyTorch output can
differ from it only by rare 1-LSB rounding ties (float32 vs float64). A difference > 1 LSB is therefore
evidence of an arithmetic error inside the kernel (saturation), not of rounding.

Two measurements per scheme (default: paper and pertensor) on the first --n-images test images:
 (1) per layer, identical inputs: every quantized Conv/Linear of the PyTorch INT8 model is wrapped; on the input
     the PyTorch chain actually produced, the PyTorch output is compared with the exact output
     (fraction of outputs that differ at all / by > 1 LSB, max |diff| in LSB and in real units = LSB * S3).
 (2) end to end: the same model with every Conv/Linear replaced by the exact reference (adds, pooling and
     quantize stubs stay PyTorch) -> top-1 accuracy. acc(exact) - acc(PyTorch) is the accuracy lost to the kernel.
Plus a pairwise-overflow *estimate* on the first --pair-images images: the fraction of adjacent pairs of raw
u8*s8 products whose sum leaves the int16 range, assuming fbgemm's packing order (K = kh, kw, input channel
within the group; adjacent K elements share one vpmaddubsw lane). This is an estimate of the kernel's
internals, not a measurement; measurement (1) is the evidence.

Outputs
    results/saturation_{arch}.json, results/saturation_{arch}.csv (one row per scheme x layer)
    results/logits/{arch}_satcheck_{scheme}_{pytorch|exact}.npy  (float16 logits, first n test images)

Example:
    python src/saturation_check.py --arch resnet18 --schemes paper pertensor --n-images 2000
"""
from __future__ import annotations

import argparse
import copy
import csv
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.ao.nn.intrinsic.quantized as nniq
import torch.ao.nn.quantized as nnq

import common
from data import TensorSplit, get_eval_splits, predict_logits
from models import load_fp32, load_int8

INT16_MAX = 32767


def _kind(m) -> str:
    if isinstance(m, nnq.Linear):
        return "linear"
    if m.groups > 1 and m.groups == m.in_channels:
        return "depthwise"
    return "pointwise" if tuple(m.kernel_size) == (1, 1) else "conv"


def _wparams(m):
    w = m.weight()
    wi = w.int_repr().to(torch.float64)
    if w.qscheme() in (torch.per_channel_affine, torch.per_channel_symmetric):
        s2 = w.q_per_channel_scales().to(torch.float64)
        z2 = w.q_per_channel_zero_points().to(torch.float64)
    else:
        s2 = torch.full((wi.shape[0],), float(w.q_scale()), dtype=torch.float64)
        z2 = torch.full((wi.shape[0],), float(w.q_zero_point()), dtype=torch.float64)
    return w, wi, s2, z2


@torch.no_grad()
def exact_output(m, q_in: torch.Tensor) -> torch.Tensor:
    """Integer output (int64 tensor) of quantized Conv/Linear `m` computed without any intermediate saturation."""
    is_lin = isinstance(m, nnq.Linear)
    relu = isinstance(m, (nniq.ConvReLU2d, nniq.LinearReLU))
    s1, z1 = float(q_in.q_scale()), float(q_in.q_zero_point())
    x = q_in.int_repr().to(torch.float64) - z1
    _, wi, s2, z2 = _wparams(m)
    shape = (1, -1) if is_lin else (1, -1, 1, 1)
    w = wi - z2.view(-1, *([1] * (wi.dim() - 1)))
    acc = x @ w.t() if is_lin else F.conv2d(x, w, None, m.stride, m.padding, m.dilation, m.groups)
    b = m.bias()
    b = torch.zeros(wi.shape[0], dtype=torch.float64) if b is None else b.detach().to(torch.float64)
    y = torch.round((acc * (s1 * s2).view(shape) + b.view(shape)) / float(m.scale)) + int(m.zero_point)
    lo = int(m.zero_point) if relu else 0
    return y.clamp_(lo, 255).to(torch.int64)


@torch.no_grad()
def pair_overflow(m, q_in: torch.Tensor, n_img: int) -> dict:
    """Fraction of adjacent raw (u8 * s8) product pairs whose sum is outside int16 (estimate, see module doc)."""
    xr = q_in.int_repr()[:n_img].to(torch.int32)
    wr = m.weight().int_repr().to(torch.int32)
    if isinstance(m, nnq.Linear):
        X = xr[:, None, :, None]                       # (N, G=1, K, L=1)
        W = wr[None]                                   # (G=1, OC, K)
    else:
        kh, kw = m.kernel_size
        g = m.groups
        z1 = int(q_in.q_zero_point())
        ph, pw = m.padding
        xp = F.pad(xr.to(torch.float32), (pw, pw, ph, ph), value=float(z1))   # fbgemm pads with Z1
        cols = F.unfold(xp, (kh, kw), dilation=m.dilation, stride=m.stride).round().to(torch.int32)
        n, _, L = cols.shape
        c = xr.shape[1]
        cg = c // g
        cols = cols.view(n, g, cg, kh * kw, L).permute(0, 1, 3, 2, 4).reshape(n, g, kh * kw * cg, L)
        X = cols                                       # (N, G, K, L), K order = (kh, kw, ic)
        oc = wr.shape[0]
        W = wr.view(g, oc // g, cg, kh * kw).permute(0, 1, 3, 2).reshape(g, oc // g, kh * kw * cg)
    if X.shape[2] % 2:
        X = F.pad(X, (0, 0, 0, 1))
        W = F.pad(W, (0, 1))
    n_pairs, n_over, max_abs = 0, 0, 0
    G, OCg = W.shape[0], W.shape[1]
    step = max(1, int(2e7 // max(1, X.shape[0] * X.shape[2] * X.shape[3])))
    for o0 in range(0, OCg, step):
        Wc = W[:, o0:o0 + step]                        # (G, oc, K)
        P = X[:, :, None, :, :] * Wc[None, :, :, :, None]   # (N, G, oc, K, L)
        S = P[:, :, :, 0::2, :] + P[:, :, :, 1::2, :]
        n_pairs += S.numel()
        n_over += int((S.abs() > INT16_MAX).sum())
        max_abs = max(max_abs, int(S.abs().max()))
    return {"pair_sums": n_pairs, "pair_overflow_frac": n_over / max(1, n_pairs), "pair_max_abs": max_abs}


class Checked(nn.Module):
    """Wraps a quantized Conv/Linear. mode 'compare': return the PyTorch output and record its difference to the
    exact output on the same input; mode 'exact': return the exact output only."""

    def __init__(self, mod, name: str, mode: str, stats: dict, pair_images: int):
        super().__init__()
        self.mod, self.name, self.mode, self.stats, self.pair_images = mod, name, mode, stats, pair_images

    def forward(self, q_in):
        y_ex = exact_output(self.mod, q_in)
        if self.mode == "exact":
            return torch._make_per_tensor_quantized_tensor(y_ex.to(torch.uint8), float(self.mod.scale),
                                                           int(self.mod.zero_point))
        y_pt = self.mod(q_in)
        d = (y_pt.int_repr().to(torch.int64) - y_ex).abs()
        st = self.stats.setdefault(self.name, {"layer": self.name, "type": type(self.mod).__name__,
                                               "kind": _kind(self.mod), "S3": float(self.mod.scale),
                                               "Z3": int(self.mod.zero_point), "input_zero_point": int(q_in.q_zero_point()),
                                               "n_outputs": 0, "n_diff": 0, "n_gt1lsb": 0, "max_lsb": 0, "sum_lsb": 0,
                                               "input_q_max": 0, "n_inputs": 0, "n_inputs_gt127": 0})
        st["n_outputs"] += d.numel()
        st["n_diff"] += int((d > 0).sum())
        st["n_gt1lsb"] += int((d > 1).sum())
        st["max_lsb"] = max(st["max_lsb"], int(d.max()))
        st["sum_lsb"] += int(d.sum())
        qi = q_in.int_repr()
        st["input_q_max"] = max(st["input_q_max"], int(qi.max()))
        st["n_inputs"] += qi.numel()
        st["n_inputs_gt127"] += int((qi > 127).sum())
        if "pair_overflow_frac" not in st and self.pair_images > 0:
            st.update(pair_overflow(self.mod, q_in, self.pair_images))
        return y_pt


def wrap(q: nn.Module, mode: str, stats: dict, pair_images: int) -> nn.Module:
    m = copy.deepcopy(q)
    for name, mod in list(m.named_modules()):
        if isinstance(mod, (nnq.Conv2d, nnq.Linear)):
            parent, _, child = name.rpartition(".")
            setattr(m.get_submodule(parent) if parent else m, child, Checked(mod, name, mode, stats, pair_images))
    return m


def finish_layer(st: dict) -> dict:
    n = max(1, st["n_outputs"])
    return {**st, "frac_inputs_gt127": st["n_inputs_gt127"] / max(1, st["n_inputs"]), "frac_diff": st["n_diff"] / n, "frac_gt1lsb": st["n_gt1lsb"] / n, "mean_abs_lsb": st["sum_lsb"] / n,
            "max_abs_err_real": st["max_lsb"] * st["S3"]}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_common_args(p)
    p.add_argument("--schemes", nargs="+", default=["paper", "pertensor"], choices=list(common.SCHEMES))
    p.add_argument("--n-images", type=int, default=None, help="first N test images; default 2000 (200 with --smoke)")
    p.add_argument("--batch-size", type=int, default=100)
    p.add_argument("--pair-images", type=int, default=2, help="images used for the pairwise-overflow estimate")
    p.add_argument("--engine", default="x86")
    args = p.parse_args()
    if args.n_images is None:
        args.n_images = 200 if args.smoke else 2000
    args = common.finalize_args(args)
    tag = common.arch_tag(args)
    common.print_header(f"[saturation_check] {tag}", args)
    common.seed_everything(args.seed)
    engine = common.set_quant_engine(args.engine)
    res_dir, ckpt_dir = Path(args.results_dir), Path(args.ckpt_dir)
    _, test = get_eval_splits(args.data_dir, val_subset=1, test_subset=args.n_images)
    ev = TensorSplit(test.x, test.y)
    fp32 = load_fp32(ckpt_dir / f"{tag}_fp32.pth", args.arch, args.act)
    lg_fp = predict_logits(fp32, ev, "cpu", args.eval_batch_size)
    acc = lambda lg: 100.0 * (lg.argmax(1) == ev.y[:len(lg)]).float().mean().item()  # noqa: E731
    out = {"arch": tag, "engine": engine, "torch_cpu_capability": torch.backends.cpu.get_cpu_capability(),
           "eval_split": f"test[0:{len(ev)}]", "n_eval": len(ev), "pair_images": args.pair_images,
           "fp32_top1": acc(lg_fp), "schemes": {}, "smoke": args.smoke,
           "definition": {
               "exact_reference": "clamp(round_half_even((sum (q1-Z1)(q2-Z2) * S1*S2 + bias) / S3) + Z3), float64",
               "frac_gt1lsb": "fraction of a layer's outputs where |q_pytorch - q_exact| > 1 (identical inputs)",
               "max_abs_err_real": "max |q_pytorch - q_exact| * S3 (real units of the layer output)",
               "pair_overflow_frac": "ESTIMATE: fraction of adjacent raw u8*s8 product pairs with |sum| > 32767, "
                                     "assuming fbgemm's K order (kh, kw, ic); depends on kernel internals",
               "acc_gap_pp": "top-1 with exact Conv/Linear kernels minus top-1 with PyTorch kernels (same images)",
               "frac_inputs_gt127": "fraction of a layer's uint8 input values above 127. reduce_range only shrinks the "
                                    "*calibrated* range to [0,127]; values beyond the calibration maximum still "
                                    "quantize up to 255 (quint8 clamp), so reduce_range lowers but does not remove "
                                    "the saturation risk"},
           "provenance": common.provenance(args)}
    rows = []
    for scheme in args.schemes:
        path = ckpt_dir / f"{tag}_ptq_{scheme}_int8.pth"
        if not path.exists():
            print(f"  missing {path}; run ptq.py first")
            continue
        t0 = time.perf_counter()
        q = load_int8(path, args.arch, args.act, scheme, "ptq")
        stats: dict = {}
        lg_pt = predict_logits(wrap(q, "compare", stats, args.pair_images), ev, "cpu", args.batch_size)
        lg_ex = predict_logits(wrap(q, "exact", {}, 0), ev, "cpu", args.batch_size)
        common.save_logits(res_dir, tag, f"satcheck_{scheme}_pytorch", lg_pt)
        common.save_logits(res_dir, tag, f"satcheck_{scheme}_exact", lg_ex)
        layers = [finish_layer(s) for s in stats.values()]
        n_tot = sum(r["n_outputs"] for r in layers)
        worst = max(layers, key=lambda r: (r["frac_gt1lsb"], r["max_lsb"]))
        pairs = [r for r in layers if "pair_sums" in r]
        summ = {"n_layers": len(layers), "n_layers_with_gt1lsb": sum(r["n_gt1lsb"] > 0 for r in layers),
                "frac_outputs_diff": sum(r["n_diff"] for r in layers) / n_tot,
                "frac_outputs_gt1lsb": sum(r["n_gt1lsb"] for r in layers) / n_tot,
                "max_lsb": max(r["max_lsb"] for r in layers), "worst_layer": worst["layer"],
                "worst_layer_kind": worst["kind"], "worst_layer_frac_gt1lsb": worst["frac_gt1lsb"],
                "worst_layer_max_lsb": worst["max_lsb"],
                "pair_overflow_frac": (sum(r["pair_overflow_frac"] * r["pair_sums"] for r in pairs) /
                                       max(1, sum(r["pair_sums"] for r in pairs))) if pairs else None,
                "pair_max_abs": max((r["pair_max_abs"] for r in pairs), default=None),
                "n_layers_with_pair_overflow": sum(r["pair_overflow_frac"] > 0 for r in pairs)}
        a_pt, a_ex = acc(lg_pt), acc(lg_ex)
        out["schemes"][scheme] = {"acc_int8_pytorch": a_pt, "acc_int8_exact_kernels": a_ex, "acc_gap_pp": a_ex - a_pt,
                                  "drop_vs_fp32_pytorch_pp": out["fp32_top1"] - a_pt,
                                  "drop_vs_fp32_exact_pp": out["fp32_top1"] - a_ex,
                                  "top1_agreement_pytorch_vs_exact": 100.0 * (lg_pt.argmax(1) == lg_ex.argmax(1))
                                  .float().mean().item(), "time_s": time.perf_counter() - t0,
                                  "summary": summ, "layers": layers}
        rows += [{"scheme": scheme, **{k: r.get(k) for k in ("layer", "kind", "type", "n_outputs", "frac_diff",
                                                              "frac_gt1lsb", "max_lsb", "mean_abs_lsb",
                                                              "max_abs_err_real", "S3", "input_zero_point",
                                                              "input_q_max", "frac_inputs_gt127", "pair_overflow_frac",
                                                              "pair_max_abs")}}
                 for r in layers]
        print(f"[{scheme}] top-1 PyTorch {a_pt:.2f}% | exact kernels {a_ex:.2f}% (gap {a_ex - a_pt:+.2f} pp) | "
              f"outputs >1 LSB off: {100 * summ['frac_outputs_gt1lsb']:.4f}% in {summ['n_layers_with_gt1lsb']}/"
              f"{summ['n_layers']} layers, max {summ['max_lsb']} LSB (worst {worst['layer']}) | pair-overflow est. "
              f"{100 * (summ['pair_overflow_frac'] or 0):.4f}%  [{time.perf_counter() - t0:.0f}s]", flush=True)
    for s, r in out["schemes"].items():  # flat headline keys for the report
        sm = r["summary"]
        out.update({f"{s}_acc_pytorch": r["acc_int8_pytorch"], f"{s}_acc_exact": r["acc_int8_exact_kernels"],
                    f"{s}_acc_gap_pp": r["acc_gap_pp"], f"{s}_frac_outputs_gt1lsb": sm["frac_outputs_gt1lsb"],
                    f"{s}_max_lsb": sm["max_lsb"], f"{s}_n_layers_with_gt1lsb": sm["n_layers_with_gt1lsb"],
                    f"{s}_pair_overflow_frac": sm["pair_overflow_frac"]})
    common.save_json(out, res_dir / f"saturation_{tag}.json")
    if rows:
        with open(res_dir / f"saturation_{tag}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(f"[saturation_check] wrote {res_dir / f'saturation_{tag}.json'}")


if __name__ == "__main__":
    main()
