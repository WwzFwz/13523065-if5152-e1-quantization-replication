"""Statistical tests on the per-image test predictions written by ptq.py / qat.py / export_onnx.py.

* Top-1 of every variant with an exact (Clopper-Pearson) binomial 95% confidence interval.
* McNemar's exact test (two-sided binomial test on the discordant pairs b, c with p = 0.5) for:
    - every variant vs the FP32 model of the same runtime (torch_* vs torch_fp32, ONNX variants vs fp32);
    - PTQ vs QAT of the same scheme (torch_ptq_s vs torch_qat_s, ptq_torch_s vs qat_torch_s, ptq_ort_s vs qat_torch_s);
    - pertensor vs paper (same granularity; paper = full 8-bit activations, weights [-127, 127]);
    - QAT simulated (fake-quant) graph vs its converted INT8 model in PyTorch (torch_qat_fq_s vs torch_qat_s);
    - ORT PTQ per-channel vs the same with reduce_range (ptq_ort_perchannel vs ptq_ort_perchannel_rr);
    - saturation check: exact-kernel vs PyTorch-kernel predictions of the same PTQ model on the first n test
      images (results/logits/<arch>_satcheck_<s>_{exact,pytorch}.npy; key satcheck_<s>_exact__vs__satcheck_<s>_pytorch).
  b = images only the first model gets right, c = images only the second gets right.

Input : results/preds/<arch>_<variant>.npy (int8 (N, 2): predicted class, correct flag), <arch>_labels.npy;
        results/logits/<arch>_satcheck_*.npy + <arch>_labels.npy (saturation check)
Output: results/stats.json (keyed by arch)

Example:
    python src/stats.py --results-dir results
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

import common


def _log_binom_pmf(n: int) -> np.ndarray:
    """log C(n, k) for k = 0..n (log-factorial table, exact enough for n <= 1e6)."""
    lf = np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, n + 1, dtype=np.float64)))])
    return lf[n] - lf[: n + 1] - lf[n::-1]


def binom_cdf(k: int, n: int, p: float, logc: np.ndarray | None = None) -> float:
    """P(X <= k), X ~ Bin(n, p)."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    logc = _log_binom_pmf(n) if logc is None else logc
    j = np.arange(k + 1)
    lp = logc[: k + 1] + j * math.log(p) + (n - j) * math.log1p(-p)
    m = lp.max()
    return float(min(1.0, math.exp(m) * np.exp(lp - m).sum()))


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact binomial CI for k successes out of n (bisection on the binomial CDF)."""
    if n == 0:
        return (math.nan, math.nan)
    logc = _log_binom_pmf(n)

    def solve(target, fn, increasing):  # root of fn(p) = target on [0, 1], fn monotone
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if (fn(mid) < target) == increasing:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    # lower: P(X >= k | p) = alpha/2 ; upper: P(X <= k | p) = alpha/2
    lower = 0.0 if k == 0 else solve(alpha / 2, lambda p: 1.0 - binom_cdf(k - 1, n, p, logc), True)
    upper = 1.0 if k == n else solve(alpha / 2, lambda p: binom_cdf(k, n, p, logc), False)
    return lower, upper


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    a, b = correct_a.astype(bool), correct_b.astype(bool)
    n01 = int((a & ~b).sum())  # only A correct
    n10 = int((~a & b).sum())  # only B correct
    n = n01 + n10
    p = 1.0 if n == 0 else min(1.0, 2.0 * binom_cdf(min(n01, n10), n, 0.5))
    return {"only_a_correct": n01, "only_b_correct": n10, "n_discordant": n, "p_value": p,
            "acc_diff_pp": 100.0 * (a.mean() - b.mean()), "significant_0.05": bool(p < 0.05)}


def _pairs(variants: list[str]) -> list[tuple[str, str]]:
    out = []
    for v in variants:
        if v.startswith("torch_") and v != "torch_fp32" and "torch_fp32" in variants:
            out.append(("torch_fp32", v))
        elif not v.startswith("torch_") and v != "fp32" and "fp32" in variants:
            out.append(("fp32", v))
    for s in ("perchannel", "pertensor", "paper"):
        for a, b in ((f"torch_ptq_{s}", f"torch_qat_{s}"), (f"ptq_torch_{s}", f"qat_torch_{s}"),
                     (f"ptq_ort_{s}", f"qat_torch_{s}")):
            if a in variants and b in variants:
                out.append((a, b))
    for s in ("perchannel", "pertensor", "paper"):
        a, b = f"torch_qat_fq_{s}", f"torch_qat_{s}"
        if a in variants and b in variants:
            out.append((a, b))
    for a, b in (("torch_ptq_pertensor", "torch_ptq_paper"), ("torch_qat_pertensor", "torch_qat_paper"),
                 ("ptq_torch_pertensor", "ptq_torch_paper"), ("ptq_ort_perchannel", "ptq_ort_perchannel_rr")):
        if a in variants and b in variants:
            out.append((a, b))
    return out


def _satcheck_tests(res_dir: Path, tag: str) -> dict:
    """Exact vs PyTorch INT8 kernels on the same PTQ model (saturation_check.py logits, first n test images)."""
    ldir = res_dir / "logits"
    lab_f = ldir / f"{tag}_labels.npy"
    out = {}
    if not lab_f.exists():
        return out
    labels = np.load(lab_f)
    for fe in sorted(ldir.glob(f"{tag}_satcheck_*_exact.npy")):
        s = fe.stem[len(f"{tag}_satcheck_"):-len("_exact")]
        fp = ldir / f"{tag}_satcheck_{s}_pytorch.npy"
        if not fp.exists():
            continue
        ex = np.load(fe).astype(np.float32).argmax(1)
        pt = np.load(fp).astype(np.float32).argmax(1)
        if len(ex) != len(pt) or len(ex) > len(labels):
            print(f"[stats] skip satcheck {tag}/{s}: lengths {len(ex)}, {len(pt)}, labels {len(labels)}")
            continue
        y = labels[: len(ex)]
        a, b = f"satcheck_{s}_exact", f"satcheck_{s}_pytorch"
        out[f"{a}__vs__{b}"] = {"a": a, "b": b, "n_images": int(len(ex)), "subset": f"test[0:{len(ex)}]",
                                "acc_a": 100.0 * float((ex == y).mean()), "acc_b": 100.0 * float((pt == y).mean()),
                                "top1_agreement": 100.0 * float((ex == pt).mean()),
                                **mcnemar_exact(ex == y, pt == y)}
    return out


def compute(res_dir: Path) -> dict:
    pdir = res_dir / "preds"
    out: dict = {}
    tags = [lab.name[: -len("_labels.npy")] for lab in sorted(pdir.glob("*_labels.npy"))]
    for tag in tags:
        lab = pdir / f"{tag}_labels.npy"
        longer = [t for t in tags if t != tag and t.startswith(tag + "_")]  # e.g. mobilenet_v2_relu6
        n_lab = len(np.load(lab))
        preds = {}
        for f in sorted(pdir.glob(f"{tag}_*.npy")):
            v = f.stem[len(tag) + 1:]
            if f == lab or any(f.stem.startswith(t + "_") for t in longer):
                continue
            arr = np.load(f)
            if arr.ndim != 2 or len(arr) != n_lab:
                print(f"[stats] skip {f.name}: shape {arr.shape} vs {n_lab} labels (stale file from another run?)")
                continue
            preds[v] = arr

        acc = {}
        for v, arr in preds.items():
            k, n = int(arr[:, 1].sum()), len(arr)
            lo, hi = clopper_pearson(k, n)
            acc[v] = {"top1": 100.0 * k / n, "n": n, "n_correct": k, "ci95_top1": [100.0 * lo, 100.0 * hi],
                      "ci_method": "Clopper-Pearson exact binomial"}
        tests = {f"{a}__vs__{b}": {"a": a, "b": b, **mcnemar_exact(preds[a][:, 1], preds[b][:, 1])}
                 for a, b in _pairs(sorted(preds))}
        tests.update(_satcheck_tests(res_dir, tag))
        out[tag] = {"n_test": n_lab, "accuracy": acc, "mcnemar": tests,
                    "mcnemar_note": "exact two-sided binomial test on discordant pairs (p=0.5); acc_diff_pp = a - b"}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--results-dir", default=None)
    args = p.parse_args()
    res = Path(args.results_dir or (common.ROOT / ("results_smoke" if args.smoke else "results")))
    data = compute(res)
    if not data:
        print(f"[stats] no predictions in {res / 'preds'}; run ptq/qat/export first")
        return
    smoke = any(bool((common.load_json(f, {}) or {}).get("smoke")) for f in res.glob("ptq_*.json"))
    data["smoke"] = smoke
    data["provenance"] = common.provenance(args)
    common.save_json(data, res / "stats.json")
    for tag, d in data.items():
        if not isinstance(d, dict) or "mcnemar" not in d:
            continue
        for k, t in d["mcnemar"].items():
            print(f"  {tag:14s} {k:48s} diff {t['acc_diff_pp']:+6.2f} pp  b={t['only_a_correct']:4d} "
                  f"c={t['only_b_correct']:4d}  p={t['p_value']:.4g}")
    print(f"[stats] wrote {res / 'stats.json'}")


if __name__ == "__main__":
    main()
