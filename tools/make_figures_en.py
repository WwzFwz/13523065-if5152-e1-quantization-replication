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


# label offsets tried in order (points): right, left, above, below, then the diagonals, then further out
_OFFSETS = [(5, 0, "left", "center"), (-5, 0, "right", "center"), (0, 6, "center", "bottom"),
            (0, -6, "center", "top"), (5, 5, "left", "bottom"), (5, -5, "left", "top"), (-5, 5, "right", "bottom"),
            (-5, -5, "right", "top"), (11, 0, "left", "center"), (-11, 0, "right", "center"),
            (0, 12, "center", "bottom"), (0, -12, "center", "top")]


def _label_points(fig, ax, pts):
    """Direct labels next to scatter points, each placed where it overlaps no marker, no other label, and stays inside
    the axes (first free candidate of _OFFSETS; otherwise the one with the least overlap)."""
    from matplotlib.transforms import Bbox
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    ax_box = ax.get_window_extent(rend)
    r = 4.5 * fig.dpi / 72  # marker half-size in pixels
    marks = []
    for x, y, _ in pts:
        px, py = ax.transData.transform((x, y))
        marks.append(Bbox.from_extents(px - r, py - r, px + r, py + r))
    placed = []

    def cost(bb, own):
        c = sum(bb.overlaps(m) for i, m in enumerate(marks) if i != own) + sum(bb.overlaps(p) for p in placed)
        inside = (bb.x0 >= ax_box.x0 and bb.x1 <= ax_box.x1 and bb.y0 >= ax_box.y0 and bb.y1 <= ax_box.y1)
        return c + (0 if inside else 10)

    for i, (x, y, text) in enumerate(pts):
        best = None
        for dx, dy, ha, va in _OFFSETS:
            t = ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=6,
                            color=mf.TEXT, zorder=5,
                            bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.9))
            bb = t.get_window_extent(rend).expanded(1.04, 1.1)
            c = cost(bb, i)
            if best is None or c < best[0]:
                if best is not None:
                    best[1].remove()
                best = (c, t, bb)
            else:
                t.remove()
            if c == 0:
                break
        placed.append(best[2])


def fig_accuracy_vs_latency_en(res: Path):
    """Same figure as make_figures.fig_accuracy_vs_latency (ORT, batch 1, 1 thread, main variants), plus a direct
    label next to every point so that overlapping markers stay readable."""
    bench = mf.common.load_json(res / "benchmark.json", {}) or {}
    if not bench:
        return
    tags = list(bench)
    fig, axes = mf.plt.subplots(len(tags), 1, figsize=(mf.SINGLE_W, 1.75 * len(tags) + 0.55), layout="constrained",
                                squeeze=False)
    todo = []
    for r, tag in enumerate(tags):
        d, ax = bench[tag], axes[r][0]
        V = d["variants"]
        xs, pts = [], []
        for key, name, scheme, method in mf.MAIN_VARIANTS:
            v = V.get(key)
            lat = (v or {}).get("latency", {}).get("t1_b1")
            if not v or not lat or v.get("top1") is None:
                continue
            col = mf.SCHEME_COLOR[scheme]
            hollow = scheme == "perchannel_rr"
            ax.scatter(lat["median_ms"], v["top1"], marker=mf.METHOD_MARKER[method], s=30 if method != "qat" else 34,
                       facecolor="none" if hollow else col, edgecolor=col if hollow else "white",
                       linewidth=1.1 if hollow else 0.5, zorder=4 if hollow else 3)
            xs.append(lat["median_ms"])
            pts.append((lat["median_ms"], v["top1"], name))
        if "fp32" in V and V["fp32"].get("top1") is not None:
            ax.axhline(V["fp32"]["top1"], color=mf.C_FP32, lw=0.8, ls=":", zorder=1)
        if xs:
            ax.set_xscale("log")
            lo, hi = min(xs) / 1.12, max(xs) * 1.12
            ax.set_xlim(lo, hi)
            mf._fixed_log_ticks(ax.xaxis, lo, hi)
        ax.margins(y=0.18)
        ax.set_ylabel("test top-1 accuracy (%)")
        ax.set_title(mf.ARCH_NAME.get(tag, tag), loc="left")
        todo.append((ax, pts))
    axes[-1][0].set_xlabel("median latency (ms), ORT, batch 1, 1 thread; log scale")
    hs = {n: mf._variant_handle(n, s, m) for _, n, s, m in mf.MAIN_VARIANTS}
    ref = mf.Line2D([], [], color=mf.C_FP32, lw=0.8, ls=":", label="FP32 accuracy")
    order = [hs["FP32"], ref, hs["PTQ-pc"], hs["QAT-pc"], hs["PTQ-pt"], hs["QAT-pt"], hs["PTQ-mk"], hs["QAT-mk"],
             hs["PTQ-pc-rr"], mf._blank()]
    fig.legend(handles=order, loc="outside lower center", ncol=5, handlelength=1.0, columnspacing=0.8)
    for ax, pts in todo:
        _label_points(fig, ax, pts)
    mf._save_print(fig, res / "figures" / "accuracy_vs_latency.png")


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

    for fn in (fig_accuracy_vs_latency_en, mf.fig_size, mf.fig_calibration, mf.fig_training, mf.fig_saturation):
        fn(res)
    for f in sorted(res.glob("sensitivity_*.json")):
        mf.fig_sensitivity(res, f.stem.replace("sensitivity_", ""))
    for f in sorted(res.glob("bitwidth_*.json")):
        mf.fig_bitwidth(res, f.stem.replace("bitwidth_", ""))


if __name__ == "__main__":
    main()
