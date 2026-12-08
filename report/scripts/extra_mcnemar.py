"""Exact McNemar tests that src/stats.py does not (yet) compute, from saved outputs only.

Pairs:
  * saturation check: PyTorch INT8 kernels vs exact kernels on the same PTQ model
    (results/logits/<arch>_satcheck_<scheme>_{pytorch,exact}.npy, first n test images);
  * H4-ii: QAT simulated graph vs its INT8 model in PyTorch
    (results/preds/<arch>_torch_qat_fq_<scheme>.npy vs results/preds/<arch>_torch_qat_<scheme>.npy).

Usage (from final-project-2/):  python report/scripts/extra_mcnemar.py [--results-dir results]
Prints a table; writes nothing. The report cites these p-values qualitatively only, because
tools/fill_numbers.py reads results/ (owned by the pipeline). Ask for the pairs to be added to src/stats.py.
"""
import argparse
from math import comb
from pathlib import Path

import numpy as np


def mcnemar_exact(ca: np.ndarray, cb: np.ndarray):
    """Two-sided exact McNemar p-value from per-image correctness vectors."""
    b = int((ca & ~cb).sum())  # only a correct
    c = int((cb & ~ca).sum())  # only b correct
    n, k = b + c, min(b, c)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return b, c, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    r = Path(ap.parse_args().results_dir)
    print(f"{'arch':13s} {'pair':40s} {'n':>6s} {'a-only':>7s} {'b-only':>7s} {'p':>8s}")
    for a in ("resnet18", "mobilenet_v2"):
        lab = np.load(r / "logits" / f"{a}_labels.npy")
        for s in ("paper", "pertensor"):
            pt = np.load(r / "logits" / f"{a}_satcheck_{s}_pytorch.npy").astype(np.float32).argmax(1)
            ex = np.load(r / "logits" / f"{a}_satcheck_{s}_exact.npy").astype(np.float32).argmax(1)
            y = lab[: len(pt)]
            b, c, p = mcnemar_exact(ex == y, pt == y)
            print(f"{a:13s} {'satcheck ' + s + ': exact vs pytorch':40s} {len(pt):6d} {b:7d} {c:7d} {p:8.4f}")
        ylab = np.load(r / "preds" / f"{a}_labels.npy")
        for s in ("pertensor", "perchannel", "paper"):
            # preds: int8 (N, 2), column 0 = predicted class (src/common.py)
            fq = np.load(r / "preds" / f"{a}_torch_qat_fq_{s}.npy")[:, 0]
            i8 = np.load(r / "preds" / f"{a}_torch_qat_{s}.npy")[:, 0]
            b, c, p = mcnemar_exact(fq == ylab, i8 == ylab)
            print(f"{a:13s} {'H4-ii ' + s + ': fake-quant vs INT8':40s} {len(fq):6d} {b:7d} {c:7d} {p:8.4f}")


if __name__ == "__main__":
    main()
