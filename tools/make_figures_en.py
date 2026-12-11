"""English copies of the report figures, for report/main_en.tex.

Runs the report-figure functions of src/make_figures.py unchanged, but with English labels and a decimal point, and
writes <stem>.pdf/.png to report/figures_en/ (results/figures/ and report/figures/ are not touched). src/ is not
modified, so the code hashes used by run_all.py --resume stay the same. Reads results/ only, like make_figures.py.

Usage:
    python tools/make_figures_en.py                    # results/ -> report/figures_en/
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.text  # noqa: E402

import make_figures as mf  # noqa: E402

# substring replacements, applied in order (longer phrases first)
SUBS = [
    ("SMOKE RUN - angka tidak bermakna", "SMOKE RUN - numbers not meaningful"),
    ("blok features.$N$ (satu batang = satu lapisan)", "block features.$N$ (one bar = one layer)"),
    ("latensi median (ms), ORT, batch 1, 1 thread; skala log", "median latency (ms), ORT, batch 1, 1 thread; log scale"),
    ("akurasi uji top-1 (%)", "test top-1 accuracy (%)"),
    ("akurasi validasi top-1 (%)", "validation top-1 accuracy (%)"),
    ("akurasi FP32", "FP32 accuracy"),
    ("ukuran berkas (MB)", "file size (MB)"),
    ("jumlah citra kalibrasi", "number of calibration images"),
    ("FP32: loss latih", "FP32: training loss"),
    ("FP32: akurasi validasi", "FP32: validation accuracy"),
    ("FP32 terbaik", "best FP32"),
    ("observer dibekukan", "observers frozen"),
    ("BN dibekukan", "BN frozen"),
    ("epoch QAT", "QAT epoch"),
    ("bobot per-tensor afin (PTQ-pt, PTQ-mk)", "per-tensor affine weights (PTQ-pt, PTQ-mk)"),
    ("bobot per-channel simetris (PTQ-pc)", "per-channel symmetric weights (PTQ-pc)"),
    ("pemulihan akurasi bila lapisan dibiarkan FP32", "accuracy recovered when only this layer stays FP32"),
    ("SQNR aktivasi (kumulatif)", "activation SQNR (cumulative)"),
    ("SQNR bobot", "weight SQNR"),
    ("(semua INT8: ", "(all INT8: "),
    ("bobot per-tensor (afin)", "per-tensor weights (affine)"),
    ("bobot per-channel (simetris)", "per-channel weights (symmetric)"),
    ("lebar bit tensor yang dikuantisasi (lainnya float)", "bit width of the quantized tensor (others float)"),
    ("lebar bit aktivasi", "activation bit width"),
    ("lebar bit bobot", "weight bit width"),
    ("hanya bobot (", "weights only ("),
    ("hanya aktivasi (per-tensor)", "activations only (per-tensor)"),
    ("bobot vs aktivasi", "weights vs activations"),
    ("PTQ-mk (aktivasi 8 bit penuh)", "PTQ-mk (full 8-bit activations)"),
    ("PTQ-pt (aktivasi 7 bit, reduce_range)", "PTQ-pt (7-bit activations, reduce_range)"),
    (": keluaran meleset > 1 LSB (%)", ": outputs off by > 1 LSB (%)"),
    ("selisih maksimum |kernel − eksak| (LSB)", "maximum |kernel − exact| difference (LSB)"),
]
EXACT = {"lapisan": "layer"}

_orig_set_text = matplotlib.text.Text.set_text


def _set_text_en(self, s):
    if isinstance(s, str):
        s = EXACT.get(s, s)
        for a, b in SUBS:
            s = s.replace(a, b)
    return _orig_set_text(self, s)


def num_en(v: float, nd: int = 1) -> str:
    """English number: decimal point, comma as thousands separator (2,048; 94.40)."""
    return f"{v:,.{nd}f}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", default=str(ROOT / "results"))
    p.add_argument("--out-dir", default=str(ROOT / "report" / "figures_en"))
    args = p.parse_args()
    res, out = Path(args.results_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    matplotlib.text.Text.set_text = _set_text_en
    mf.num = num_en
    mf._comma_all = lambda fig: None

    def save_print_en(fig, path):
        target = out / Path(path).name
        fig.savefig(target, dpi=300)
        fig.savefig(target.with_suffix(".pdf"))
        mf.plt.close(fig)
        print(f"[fig-en] {target} (+ .pdf)")

    mf._save_print = save_print_en

    for fn in (mf.fig_accuracy_vs_latency, mf.fig_size, mf.fig_calibration, mf.fig_training, mf.fig_saturation):
        fn(res)
    for f in sorted(res.glob("sensitivity_*.json")):
        mf.fig_sensitivity(res, f.stem.replace("sensitivity_", ""))
    for f in sorted(res.glob("bitwidth_*.json")):
        mf.fig_bitwidth(res, f.stem.replace("bitwidth_", ""))


if __name__ == "__main__":
    main()
