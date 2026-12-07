"""Stage 7 - replicate the integer-only arithmetic of Jacob et al. (2018), Sec. 2, in pure NumPy.

For one quantized Conv(+ReLU) layer and the final quantized Linear layer of a converted PTQ model:

  real value  r = S (q - Z)                                         (paper eq. 1)
  accumulate  acc_i = sum_k (q1_k - Z1)(q2_ik - Z2)                  in int32
              = sum q1 q2 - Z2 sum q1 - Z1 sum q2 + N Z1 Z2          (paper eq. 7-8, checked to be identical)
  bias        q_bias = round(bias / (S1 S2)),  zero-point 0, int32   (paper Sec. 2.4)
  requantize  M = S1 S2 / S3 = 2^-n M0,  M0 in [0.5, 1) as int32 Q31  (paper eq. 5-6)
              q3 = Z3 + RoundingDivideByPOT(SaturatingRoundingDoublingHighMul(acc + q_bias, M0), n)
  activation  clamp to [0, 255]; fused ReLU -> lower clamp at Z3      (paper Sec. 2.4)

The NumPy result is compared bit-for-bit with PyTorch's quantized kernel output (x86 engine).
NOTE: fbgemm requantizes in *float* (acc * S1*S2 + float bias) / S3 with round-half-even, not with the
gemmlowp fixed-point multiplier, so occasional 1-LSB differences are expected; we therefore also report a
float-requantization reference to show where the residual differences come from.
Padding is done with Z1 (the quantized representation of real 0, paper Sec. 2.1 requirement).

Output: results/intarith_check.json (keyed by arch).

Example:
    python src/intarith_check.py --arch resnet18 --schemes pertensor perchannel
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.ao.nn.intrinsic.quantized as nniq
import torch.ao.nn.quantized as nnq

import common
from data import get_eval_splits
from models import load_int8

INT32_MIN, INT32_MAX = -(2 ** 31), 2 ** 31 - 1


# ---------------------------------------------------------------- gemmlowp fixed-point primitives
def quantize_multiplier(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """M (0<M<1) -> (M0 int32 Q31 in [2^30, 2^31), right shift n) with M ~= M0 * 2^-31 * 2^-n."""
    m = np.asarray(m, dtype=np.float64)
    frac, exp = np.frexp(m)  # m = frac * 2^exp, frac in [0.5, 1)
    m0 = np.round(frac * (1 << 31)).astype(np.int64)
    over = m0 == (1 << 31)
    m0[over] //= 2
    exp[over] += 1
    return m0, (-exp).astype(np.int64)


def srdhm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """SaturatingRoundingDoublingHighMul(a, b) for int32 a, b (computed in int64)."""
    a = a.astype(np.int64)
    b = np.broadcast_to(np.asarray(b, dtype=np.int64), a.shape)
    sat = (a == INT32_MIN) & (b == INT32_MIN)
    ab = a * b
    nudge = np.where(ab >= 0, 1 << 30, 1 - (1 << 30))
    s = ab + nudge
    res = np.where(s >= 0, s >> 31, -((-s) >> 31))  # C-style truncating division by 2^31
    return np.where(sat, INT32_MAX, res)


def rounding_divide_by_pot(x: np.ndarray, exponent: np.ndarray) -> np.ndarray:
    x = x.astype(np.int64)
    e = np.broadcast_to(np.asarray(exponent, dtype=np.int64), x.shape)
    mask = (np.int64(1) << e) - 1
    remainder = x & mask
    threshold = (mask >> 1) + (x < 0).astype(np.int64)
    return (x >> e) + (remainder > threshold).astype(np.int64)


def requantize_fixed_point(acc: np.ndarray, m0: np.ndarray, n_shift: np.ndarray) -> np.ndarray:
    """acc * M with M = M0 * 2^-31 * 2^-n, TFLite/gemmlowp style.

    A negative n (M >= 1) is applied as a left shift *before* the high-mul (TFLite
    MultiplyByQuantizedMultiplier); RoundingDivideByPOT is only defined for exponents >= 0.
    """
    n_shift = np.asarray(n_shift, dtype=np.int64)
    left = np.maximum(-n_shift, 0)
    right = np.maximum(n_shift, 0)
    return rounding_divide_by_pot(srdhm(acc.astype(np.int64) * (np.int64(1) << left), m0), right)


# ---------------------------------------------------------------- integer conv / linear
def im2col(q1: np.ndarray, kh, kw, stride, padding, dilation, pad_value) -> tuple[np.ndarray, int, int]:
    n, c, h, w = q1.shape
    ph, pw = padding
    x = np.pad(q1, ((0, 0), (0, 0), (ph, ph), (pw, pw)), constant_values=pad_value)
    oh = (h + 2 * ph - dilation[0] * (kh - 1) - 1) // stride[0] + 1
    ow = (w + 2 * pw - dilation[1] * (kw - 1) - 1) // stride[1] + 1
    cols = np.empty((n, c, kh, kw, oh, ow), dtype=np.int64)
    for i in range(kh):
        for j in range(kw):
            hi, wj = i * dilation[0], j * dilation[1]
            cols[:, :, i, j] = x[:, :, hi:hi + stride[0] * oh:stride[0], wj:wj + stride[1] * ow:stride[1]]
    return cols, oh, ow


def int_accumulate(cols: np.ndarray, q2: np.ndarray, z1: int, z2: np.ndarray, groups: int):
    """cols (N,C,kh,kw,OH,OW) uint8 values, q2 (OC,C/g,kh,kw) int8 values.
    Returns acc (N,OC,OH,OW) computed directly and via the paper's expanded form (eq. 7-8)."""
    n, c, kh, kw, oh, ow = cols.shape
    oc = q2.shape[0]
    cg, ocg = c // groups, oc // groups
    k = cg * kh * kw
    X = cols.reshape(n, groups, k, oh * ow)                      # q1
    W = q2.reshape(groups, ocg, k).astype(np.int64)              # q2
    Z2 = np.broadcast_to(z2, (oc,)).reshape(groups, ocg, 1).astype(np.int64)
    direct = np.einsum("ngkl,gok->ngol", X - z1, W - Z2)
    s12 = np.einsum("ngkl,gok->ngol", X, W)                      # sum q1 q2
    s1 = X.sum(axis=2)[:, :, None, :]                            # sum_k q1   (N,G,1,L)
    s2 = W.sum(axis=2)[None, :, :, None]                         # sum_k q2   (1,G,OCg,1)
    expanded = s12 - Z2[None] * s1 - z1 * s2 + k * z1 * Z2[None]
    return direct.reshape(n, oc, oh, ow), expanded.reshape(n, oc, oh, ow)


def check_layer(mod, q_in: torch.Tensor) -> dict:
    is_linear = isinstance(mod, nnq.Linear)
    relu = isinstance(mod, (nniq.ConvReLU2d, nniq.LinearReLU))
    q1 = q_in.int_repr().numpy().astype(np.int64)
    s1, z1 = float(q_in.q_scale()), int(q_in.q_zero_point())
    wq = mod.weight()
    q2 = wq.int_repr().numpy().astype(np.int64)
    if wq.qscheme() in (torch.per_channel_affine, torch.per_channel_symmetric):
        s2 = wq.q_per_channel_scales().numpy().astype(np.float64)
        z2 = wq.q_per_channel_zero_points().numpy().astype(np.int64)
        granularity = "per-channel"
    else:
        s2 = np.full(q2.shape[0], wq.q_scale(), dtype=np.float64)
        z2 = np.full(q2.shape[0], wq.q_zero_point(), dtype=np.int64)
        granularity = "per-tensor"
    s3, z3 = float(mod.scale), int(mod.zero_point)
    bias = mod.bias()
    bias = np.zeros(q2.shape[0]) if bias is None else bias.detach().numpy().astype(np.float64)

    if is_linear:
        cols = q1.reshape(q1.shape[0], q1.shape[1], 1, 1, 1, 1)
        acc, acc_exp = int_accumulate(cols, q2.reshape(q2.shape[0], q2.shape[1], 1, 1), z1, z2, 1)
        shape_info = {"in_features": int(q2.shape[1]), "out_features": int(q2.shape[0])}
    else:
        kh, kw = mod.kernel_size
        cols, oh, ow = im2col(q1, kh, kw, mod.stride, mod.padding, mod.dilation, pad_value=z1)
        acc, acc_exp = int_accumulate(cols, q2, z1, z2, mod.groups)
        shape_info = {"in_channels": int(q1.shape[1]), "out_channels": int(q2.shape[0]), "kernel": [kh, kw],
                      "stride": list(mod.stride), "groups": int(mod.groups)}
    eq7_identical = bool(np.array_equal(acc, acc_exp))

    bshape = (1, -1) if is_linear else (1, -1, 1, 1)
    q_bias = np.round(bias / (s1 * s2)).astype(np.int64)        # int32 bias, scale S1*S2, zero-point 0
    if is_linear:
        acc = acc.reshape(acc.shape[0], acc.shape[1])
    acc_b = acc + q_bias.reshape(bshape)
    int32_ok = bool(acc_b.min() >= INT32_MIN and acc_b.max() <= INT32_MAX)

    m_real = s1 * s2 / s3
    m0, n_shift = quantize_multiplier(m_real)
    lo = z3 if relu else 0
    y_int = requantize_fixed_point(acc_b, m0.reshape(bshape), n_shift.reshape(bshape)) + z3
    y_int = np.clip(y_int, lo, 255)
    # float requantization reference (what fbgemm does): round_half_even((acc*S1*S2 + bias)/S3) + Z3
    y_flt = np.rint((acc * (s1 * s2).reshape(bshape) + bias.reshape(bshape)) / s3) + z3
    y_flt = np.clip(y_flt, lo, 255).astype(np.int64)

    with torch.no_grad():
        y_pt = mod(q_in).int_repr().numpy().astype(np.int64)
    d_int, d_flt = np.abs(y_int - y_pt), np.abs(y_flt - y_pt)
    return {
        "type": type(mod).__name__, "fused_relu": relu, "weight_granularity": granularity, **shape_info,
        "n_outputs": int(y_pt.size), "S1": s1, "Z1": z1, "S3": s3, "Z3": z3,
        "S2_example": float(s2[0]), "Z2_example": int(z2[0]),
        "M_example": float(np.atleast_1d(m_real)[0]), "M0_example": int(m0[0]), "n_shift_example": int(n_shift[0]),
        "M_range": [float(np.min(m_real)), float(np.max(m_real))],
        "eq7_expanded_equals_direct": eq7_identical, "acc_fits_int32": int32_ok,
        "acc_abs_max": int(np.abs(acc_b).max()), "acc_abs_max_frac_of_int32": float(np.abs(acc_b).max() / INT32_MAX),
        "intonly_vs_pytorch_exact_frac": float((d_int == 0).mean()), "intonly_vs_pytorch_max_lsb": int(d_int.max()),
        "intonly_vs_pytorch_hist_lsb": {str(k): int((d_int == k).sum()) for k in range(int(d_int.max()) + 1)},
        "floatreq_vs_pytorch_exact_frac": float((d_flt == 0).mean()), "floatreq_vs_pytorch_max_lsb": int(d_flt.max()),
        "intonly_vs_floatreq_exact_frac": float((y_int == y_flt).mean()),
        "y_pytorch_saturated_frac": float(((y_pt == 255) | (y_pt == lo)).mean()),
    }


def pick_layers(q, conv_name: str | None, linear_name: str | None):
    convs = [n for n, m in q.named_modules() if isinstance(m, (nniq.ConvReLU2d, nnq.Conv2d))]
    lins = [n for n, m in q.named_modules() if isinstance(m, nnq.Linear)]
    if conv_name is None:
        relu_convs = [n for n in convs if isinstance(q.get_submodule(n), nniq.ConvReLU2d)]
        conv_name = relu_convs[1] if len(relu_convs) > 1 else convs[0]  # first ConvReLU after the stem
    return conv_name, (linear_name or lins[-1])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_common_args(p)
    p.add_argument("--schemes", nargs="+", default=["pertensor", "perchannel"])
    p.add_argument("--conv-layer", default=None, help="module name (default: first ConvReLU2d after the stem)")
    p.add_argument("--extra-conv-layers", nargs="*", default=None,
                   help="additional conv layers to check (default: a depthwise conv for mobilenet_v2)")
    p.add_argument("--linear-layer", default=None)
    p.add_argument("--n-images", type=int, default=8)
    p.add_argument("--engine", default="x86")
    args = p.parse_args()
    args = common.finalize_args(args)
    tag = common.arch_tag(args)
    common.print_header(f"[intarith_check] {tag}", args)
    common.seed_everything(args.seed)
    engine = common.set_quant_engine(args.engine)
    val, _ = get_eval_splits(args.data_dir, args.val_subset, test_subset=1)
    x = val.x[:args.n_images]
    out = {"arch": tag, "engine": engine, "n_images": int(len(x)), "schemes": {}, "smoke": args.smoke}
    for scheme in args.schemes:
        path = Path(args.ckpt_dir) / f"{tag}_ptq_{scheme}_int8.pth"
        if not path.exists():
            print(f"  missing {path}; run ptq.py first")
            continue
        q = load_int8(path, args.arch, args.act, scheme, "ptq")
        conv_name, lin_name = pick_layers(q, args.conv_layer, args.linear_layer)
        extra = args.extra_conv_layers
        if extra is None:
            extra = [n for n, m in q.named_modules() if isinstance(m, (nniq.ConvReLU2d, nnq.Conv2d))
                     and m.groups > 1 and n != conv_name][:1]
        layers = [conv_name, *extra, lin_name]
        captured = {}
        hooks = [q.get_submodule(n).register_forward_pre_hook(lambda mod, inp, n=n: captured.__setitem__(n, inp[0]))
                 for n in layers]
        with torch.no_grad():
            q(x)
        for h in hooks:
            h.remove()
        res = {}
        for n in layers:
            r = check_layer(q.get_submodule(n), captured[n])
            res[n] = r
            print(f"  [{scheme}] {n:24s} {r['type']:12s} eq7 ok={r['eq7_expanded_equals_direct']} "
                  f"int-only exact {100 * r['intonly_vs_pytorch_exact_frac']:.2f}% (max {r['intonly_vs_pytorch_max_lsb']} LSB) | "
                  f"float-requant exact {100 * r['floatreq_vs_pytorch_exact_frac']:.2f}% | M={r['M_example']:.3e} "
                  f"-> M0={r['M0_example']}, n={r['n_shift_example']}")
        out["schemes"][scheme] = res
    data = common.update_json(Path(args.results_dir) / "intarith_check.json", tag, out)
    # flat "headline" entry for the report: first conv layer, paper-style per-tensor scheme, ResNet-18 preferred
    if out["schemes"] and (tag == "resnet18" or "headline" not in data):
        hs = "pertensor" if "pertensor" in out["schemes"] else next(iter(out["schemes"]))
        ln, r = next(iter(out["schemes"][hs].items()))
        data["headline"] = {"arch": tag, "scheme": hs, "layer": ln, "type": r["type"], "M_real": r["M_example"],
                            "M0": r["M0_example"], "n_shift": r["n_shift_example"],
                            "exact_match_frac": r["intonly_vs_pytorch_exact_frac"],
                            "float_requant_exact_frac": r["floatreq_vs_pytorch_exact_frac"],
                            "max_lsb_diff": r["intonly_vs_pytorch_max_lsb"], "num_outputs": r["n_outputs"],
                            "eq7_expanded_equals_direct": r["eq7_expanded_equals_direct"]}
        common.save_json(data, Path(args.results_dir) / "intarith_check.json")
    print(f"[intarith_check] wrote {Path(args.results_dir) / 'intarith_check.json'}")


if __name__ == "__main__":
    main()
