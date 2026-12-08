"""Stage 8 - figures and the final summary table, built only from results/*.json.

Report figures (results/figures/, PDF copied to report/figures/; text in Bahasa Indonesia, decimal comma,
sized for the IEEE two-column layout: single column 3.5 in, double column 7.16 in, fonts >= 7 pt at 100 %)
    accuracy_vs_latency     single   top-1 vs ORT batch-1 1-thread median latency, main variants, per arch
    model_size              single   ONNX file size per main variant, per arch
    calibration_ablation    single   PyTorch PTQ top-1 vs number of calibration images
    training_curves         single   FP32 training (loss, val top-1) and QAT fine-tuning (INT8 val top-1)
    sensitivity_{arch}      double   per-layer recovery, cumulative activation SQNR, weight SQNR
    bitwidth_{arch}         double   fake-quant PTQ top-1 for weight x activation bits + weight-/activation-only
    saturation              double   per-layer PyTorch INT8 kernel error vs the exact reference (PTQ-mk vs PTQ-pt)
Notebook-only figures (results/figures/, English, not copied)
    variant_overview        every benchmarked variant as a dot table (incl. diagnostics and PyTorch eager)
    speedup                 latency speed-up of every INT8 variant vs FP32 of the same runtime
Encoding used in every report figure: colour = quantization scheme (FP32 grey, pc blue, pt orange, mk aqua;
PTQ-pc-rr = hollow / hatched blue), marker = method (FP32 square, PTQ circle, QAT triangle). Variant names are the
report's (FP32, PTQ-pc, PTQ-pc-rr, PTQ-pt, PTQ-mk, QAT-pc, QAT-pt, QAT-mk).
Every figure is written as PNG (300 dpi) and as a vector PDF (TrueType fonts embedded, pdf.fonttype 42).
Nothing here loads a checkpoint: all figures can be regenerated from results/ alone.
Table
    results/summary_table.csv    one row per (arch, variant): top1, size, latency t1/t4, throughput, int8 executed

Example:
    python src/make_figures.py
"""
from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, ScalarFormatter  # noqa: E402

import common  # noqa: E402

# ---------------------------------------------------------------- style
SINGLE_W, DOUBLE_W = 3.5, 7.16          # IEEE column / text width (in)
TEXT, TEXT2, GRID, BAND = "#191919", "#555555", "#e6e6e6", "#ececec"
# colour = scheme. pc/pt/mk take the first three slots of the dataviz reference palette (all-pairs CVD-safe:
# worst deutan dE 12.6, normal-vision dE 23.0); FP32 is a neutral grey; pt-hist (notebook only) the 4th slot.
C_PC, C_PT, C_MK, C_HIST, C_FP32 = "#257de0", "#f47230", "#00b894", "#f2a600", "#4d4d4d"
SCHEME_COLOR = {"fp32": C_FP32, "perchannel": C_PC, "perchannel_rr": C_PC, "pertensor": C_PT, "paper": C_MK,
                "pertensor_hist": C_HIST}
SCHEME_SHORT = {"perchannel": "pc", "pertensor": "pt", "paper": "mk", "pertensor_hist": "pt-hist"}
SCHEME_ORDER = ("perchannel", "pertensor", "paper", "pertensor_hist")
METHOD_MARKER = {"fp32": "s", "ptq": "o", "qat": "^"}
ARCH_NAME = {"resnet18": "ResNet-18", "mobilenet_v2": "MobileNetV2", "mobilenet_v2_relu6": "MobileNetV2 (ReLU6)"}
ARCH_LS = {"resnet18": "-", "mobilenet_v2": "--", "mobilenet_v2_relu6": ":"}
# sequential blue ramp (dataviz reference palette, steps 100 -> 700)
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
# main variants of the report: (benchmark key, report name, scheme, method)
MAIN_VARIANTS = (("fp32", "FP32", "fp32", "fp32"),
                 ("ptq_ort_perchannel", "PTQ-pc", "perchannel", "ptq"),
                 ("ptq_ort_perchannel_rr", "PTQ-pc-rr", "perchannel_rr", "ptq"),
                 ("ptq_ort_pertensor", "PTQ-pt", "pertensor", "ptq"),
                 ("ptq_torch_paper", "PTQ-mk", "paper", "ptq"),
                 ("qat_torch_perchannel", "QAT-pc", "perchannel", "qat"),
                 ("qat_torch_pertensor", "QAT-pt", "pertensor", "qat"),
                 ("qat_torch_paper", "QAT-mk", "paper", "qat"))

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": True,
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "legend.title_fontsize": 7, "figure.titlesize": 8,
    "text.color": TEXT, "axes.labelcolor": TEXT, "axes.edgecolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "xtick.labelcolor": TEXT, "ytick.labelcolor": TEXT,
    "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.minor.width": 0.8,
    "ytick.minor.width": 0.8, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5, "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2, "axes.titlepad": 3,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.2, "lines.markersize": 4, "patch.linewidth": 0.8, "hatch.linewidth": 0.8,
    "legend.frameon": False, "legend.handlelength": 1.5, "legend.handletextpad": 0.4, "legend.columnspacing": 1.0,
    "legend.borderaxespad": 0.2, "legend.labelspacing": 0.3, "legend.borderpad": 0.2,
    "figure.dpi": 100, "savefig.dpi": 300, "figure.constrained_layout.h_pad": 0.02,
    "figure.constrained_layout.w_pad": 0.02,
})

LABELS = {  # notebook-only figures (all variants, English)
    "fp32": "FP32", "ptq_ort_perchannel": "PTQ ORT per-ch", "ptq_ort_pertensor": "PTQ ORT per-tensor",
    "ptq_ort_perchannel_rr": "PTQ ORT per-ch (reduce_range)", "ptq_torch_perchannel": "PTQ torch->ONNX per-ch",
    "ptq_torch_pertensor": "PTQ torch->ONNX per-tensor", "qat_torch_perchannel": "QAT ONNX per-ch",
    "qat_torch_pertensor": "QAT ONNX per-tensor", "qat_fakequant_perchannel": "QAT fake-quant ONNX per-ch",
    "qat_fakequant_pertensor": "QAT fake-quant ONNX per-tensor", "qat_ort_static_perchannel": "QAT w + ORT static per-ch",
    "qat_ort_static_pertensor": "QAT w + ORT static per-tensor", "torch_fp32": "FP32 (torch)",
    "torch_ptq_perchannel": "PTQ per-ch (torch)", "torch_ptq_pertensor": "PTQ per-tensor (torch)",
    "torch_qat_perchannel": "QAT per-ch (torch)", "torch_qat_pertensor": "QAT per-tensor (torch)",
    "ptq_torch_paper": "PTQ torch->ONNX paper", "qat_torch_paper": "QAT ONNX paper",
    "torch_ptq_paper": "PTQ paper (torch)", "torch_qat_paper": "QAT paper (torch)",
    "ptq_torch_pertensor_hist": "PTQ torch->ONNX per-tensor hist",
}


def family(variant: str) -> str:
    v = variant.replace("torch_", "", 1) if variant.startswith("torch_") else variant
    return "fp32" if v.startswith("fp32") else ("qat" if v.startswith("qat") else "ptq")


def scheme_of(variant: str) -> str:
    if family(variant) == "fp32":
        return "fp32"
    for s in ("pertensor_hist", "perchannel", "pertensor", "paper"):
        if s in variant:
            return s
    return "fp32"


def fcolor(variant: str) -> str:
    """Colour of any benchmark variant = colour of its scheme (same code as the report figures)."""
    return SCHEME_COLOR[scheme_of(variant)]


# ---------------------------------------------------------------- number formatting (Indonesian)
def num(v: float, nd: int = 1) -> str:
    """Indonesian number: decimal comma, dot as thousands separator (2.048; 94,40)."""
    s = f"{v:,.{nd}f}"
    return s.replace(",", "\0").replace(".", ",").replace("\0", ".")


class _CommaFormatter(ScalarFormatter):
    """ScalarFormatter with a decimal comma and no offset / scientific notation."""

    def __init__(self):
        super().__init__(useOffset=False)
        self.set_scientific(False)

    def __call__(self, x, pos=None):
        return super().__call__(x, pos).replace(".", ",")


def _comma_all(fig):
    """Decimal comma on every linear axis that still uses the default number formatter."""
    for ax in fig.axes:
        for axis, scale in ((ax.xaxis, ax.get_xscale()), (ax.yaxis, ax.get_yscale())):
            if scale == "linear" and type(axis.get_major_formatter()) is ScalarFormatter:
                axis.set_major_formatter(_CommaFormatter())


def _fixed_log_ticks(axis, lo, hi, cands=(1, 1.2, 1.4, 1.6, 1.8, 2, 2.5, 3, 4, 4.5, 5, 6, 7, 8, 10, 12, 15, 20)):
    ticks = [c for c in cands if lo <= c <= hi]
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FuncFormatter(lambda v, _p: num(v, 0 if float(v).is_integer() else 1)))
    axis.set_minor_formatter(NullFormatter())


def _symlog_pct_formatter(v, _p):
    if v == 0:
        return "0"
    e = math.log10(abs(v))
    return f"$10^{{{int(round(e))}}}$" if abs(e - round(e)) < 1e-6 else ""


def _save(fig, path: Path):
    """Notebook figures: PNG + PDF, layout tightened."""
    if fig.get_layout_engine() is None:
        fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(Path(path).with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {path} (+ .pdf)")


def _save_print(fig, path: Path):
    """Report figures: exact physical size (no bbox cropping, so 100 % in LaTeX = the designed font sizes)."""
    _comma_all(fig)
    fig.savefig(path, dpi=300)
    fig.savefig(Path(path).with_suffix(".pdf"))
    w, h = fig.get_size_inches()
    plt.close(fig)
    print(f"[fig] {path} (+ .pdf)  {w:.2f} x {h:.2f} in")


# figure stems used by report/main.tex (figfile{<stem>}); copied as <stem>.pdf into report/figures/
REPORT_FIGURES = ("accuracy_vs_latency", "sensitivity_resnet18", "sensitivity_mobilenet_v2", "calibration_ablation",
                  "training_curves", "model_size", "bitwidth_resnet18", "bitwidth_mobilenet_v2", "saturation")
# intended LaTeX width of every report figure (printed by main() for the report writer)
REPORT_WIDTH = {"accuracy_vs_latency": "single", "model_size": "single", "calibration_ablation": "single",
                "training_curves": "single", "sensitivity_resnet18": "double", "sensitivity_mobilenet_v2": "double",
                "bitwidth_resnet18": "double", "bitwidth_mobilenet_v2": "double", "saturation": "double"}


def _results_are_smoke(res: Path) -> bool:
    for f in res.glob("*.json"):
        d = common.load_json(f, {}) or {}
        if isinstance(d, dict) and (d.get("smoke") or any(isinstance(x, dict) and x.get("smoke") for x in d.values())):
            return True
    return False


def copy_report_figures(res: Path, dest: Path, force: bool = False) -> list[str]:
    """Copy results/figures/<stem>.pdf -> report/figures/<stem>.pdf. Refuses smoke results unless force=True,
    so a smoke run can never overwrite the report's real figures."""
    import shutil
    if _results_are_smoke(res) and not force:
        print(f"[fig] {res} contains SMOKE results -> not copying figures to {dest}")
        return []
    dest.mkdir(parents=True, exist_ok=True)
    copied = []
    for stem in REPORT_FIGURES:
        src = res / "figures" / f"{stem}.pdf"
        if src.exists():
            shutil.copy2(src, dest / src.name)
            copied.append(src.name)
        else:
            print(f"[fig] missing {src} (report will show its placeholder box)")
    print(f"[fig] copied {len(copied)} PDF figure(s) to {dest}: {', '.join(copied) or '-'}")
    return copied


def _note_smoke(fig, smoke: bool):
    if smoke:
        fig.text(0.99, 0.005, "SMOKE RUN - angka tidak bermakna", ha="right", va="bottom", color=TEXT2, fontsize=7)


def _variant_handle(name, scheme, method, ms=4.5):
    col = SCHEME_COLOR[scheme]
    hollow = scheme == "perchannel_rr"
    return Line2D([], [], ls="", marker=METHOD_MARKER[method], ms=ms, mfc="none" if hollow else col,
                  mec=col if hollow else "white", mew=1.0 if hollow else 0.4, label=name)


def _blank():
    return Line2D([], [], ls="", label=" ")


# ---------------------------------------------------------------- layer axes
def _short_layer(name: str) -> str:
    m = re.match(r"layer(\d)\.(\d)\.(?:conv(\d)|downsample\.0)$", name)
    if m:
        return f"L{m[1]}.{m[2]}." + (f"c{m[3]}" if m[3] else "ds")
    return {"classifier.1": "fc"}.get(name, name)


def _layer_axis(ax, names: list[str], tag: str, xlabel: bool = True, min_gap: int = 1):
    """x axis of a per-layer plot: ResNet-18 -> compact layer names; MobileNetV2 -> block numbers of features.N
    at the first layer of each block (one bar = one layer)."""
    x = list(range(len(names)))
    if tag.startswith("mobilenet"):
        blocks = [n.split(".")[1] if n.startswith("features.") else "fc" for n in names]
        starts = [i for i, b in enumerate(blocks) if i == 0 or b != blocks[i - 1]]
        labels, last = [], None
        for i in starts:  # leave a label out when it would sit closer than min_gap layers to the previous one
            ok = last is None or i - last >= min_gap
            labels.append(blocks[i] if ok else "")
            last = i if ok else last
        ax.set_xticks(starts, labels)
        ax.set_xticks(x, minor=True)
        if xlabel:
            ax.set_xlabel("blok features.$N$ (satu batang = satu lapisan)")
    else:
        ax.set_xticks(x, [_short_layer(n) for n in names], rotation=90)
        if xlabel:
            ax.set_xlabel("lapisan")
    ax.set_xlim(-0.6, len(names) - 0.4)
    for a in ax.get_shared_x_axes().get_siblings(ax):
        a.grid(axis="x", visible=False)


def _depthwise_bands(ax, kinds):
    for i, k in enumerate(kinds):
        if k == "depthwise":
            ax.axvspan(i - 0.5, i + 0.5, color=BAND, zorder=0, lw=0)


# ---------------------------------------------------------------- report figures
def fig_accuracy_vs_latency(res: Path):
    """One panel per architecture: ORT, batch 1, 1 thread (the setting comparable with the paper), main variants
    only. Colour = scheme, marker = method, hollow = PTQ-pc-rr. Log x axis spreads the INT8 cluster."""
    bench = common.load_json(res / "benchmark.json", {}) or {}
    if not bench:
        return
    tags = list(bench)
    fig, axes = plt.subplots(len(tags), 1, figsize=(SINGLE_W, 1.55 * len(tags) + 0.55), layout="constrained",
                             squeeze=False)
    smoke = False
    for r, tag in enumerate(tags):
        d, ax = bench[tag], axes[r][0]
        smoke |= d["config"].get("smoke", False)
        V = d["variants"]
        xs = []
        for key, name, scheme, method in MAIN_VARIANTS:
            v = V.get(key)
            lat = (v or {}).get("latency", {}).get("t1_b1")
            if not v or not lat or v.get("top1") is None:
                continue
            col = SCHEME_COLOR[scheme]
            hollow = scheme == "perchannel_rr"
            ax.scatter(lat["median_ms"], v["top1"], marker=METHOD_MARKER[method], s=30 if method != "qat" else 34,
                       facecolor="none" if hollow else col, edgecolor=col if hollow else "white",
                       linewidth=1.1 if hollow else 0.5, zorder=4 if hollow else 3)
            xs.append(lat["median_ms"])
        if "fp32" in V and V["fp32"].get("top1") is not None:
            ax.axhline(V["fp32"]["top1"], color=C_FP32, lw=0.8, ls=":", zorder=1)
        if xs:
            ax.set_xscale("log")
            lo, hi = min(xs) / 1.08, max(xs) * 1.08
            ax.set_xlim(lo, hi)
            _fixed_log_ticks(ax.xaxis, lo, hi)
        ax.margins(y=0.12)
        ax.set_ylabel("akurasi uji top-1 (%)")
        ax.set_title(ARCH_NAME.get(tag, tag), loc="left")
    axes[-1][0].set_xlabel("latensi median (ms), ORT, batch 1, 1 thread; skala log")
    hs = {n: _variant_handle(n, s, m) for _, n, s, m in MAIN_VARIANTS}
    ref = Line2D([], [], color=C_FP32, lw=0.8, ls=":", label="akurasi FP32")
    order = [hs["FP32"], ref, hs["PTQ-pc"], hs["QAT-pc"], hs["PTQ-pt"], hs["QAT-pt"], hs["PTQ-mk"], hs["QAT-mk"],
             hs["PTQ-pc-rr"], _blank()]
    fig.legend(handles=order, loc="outside lower center", ncol=5, handlelength=1.0, columnspacing=0.8)
    _note_smoke(fig, smoke)
    _save_print(fig, res / "figures" / "accuracy_vs_latency.png")


def fig_size(res: Path):
    bench = common.load_json(res / "benchmark.json", {}) or {}
    if not bench:
        return
    tags = list(bench)
    fig, axes = plt.subplots(1, len(tags), figsize=(SINGLE_W, 1.75), layout="constrained", squeeze=False,
                             sharey=True)
    for i, tag in enumerate(tags):
        ax, V = axes[0][i], bench[tag]["variants"]
        rows = [(n, s, V[k]["size_mb"]) for k, n, s, _m in MAIN_VARIANTS if k in V]
        y = list(range(len(rows)))[::-1]
        for yy, (n, s, mb) in zip(y, rows):
            col = SCHEME_COLOR[s]
            rr = s == "perchannel_rr"
            ax.barh(yy, mb, height=0.68, color="white" if rr else col, edgecolor=col, hatch="/////" if rr else None,
                    linewidth=0.8)
            ax.text(mb, yy, " " + num(mb, 1), va="center", ha="left", fontsize=7, color=TEXT)
        top = max(mb for *_, mb in rows)
        fp = V.get("fp32", {}).get("size_mb")
        if fp:
            ax.axvline(fp / 4, color=TEXT2, lw=0.8, ls=":", zorder=1)
            ax.text(fp / 4, len(rows) - 0.45, " ¼ FP32", fontsize=7, color=TEXT2, va="bottom", ha="left")
        ax.set_xlim(0, top * 1.28)
        ax.set_ylim(-0.6, len(rows) + 0.35)
        ax.set_yticks(y, [n for n, *_ in rows])
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="y", visible=False)
        ax.set_title(ARCH_NAME.get(tag, tag), loc="left")
        ax.set_xlabel("ukuran berkas (MB)")
        _note_smoke(fig, bench[tag]["config"].get("smoke", False))
    _save_print(fig, res / "figures" / "model_size.png")


def fig_calibration(res: Path):
    files = sorted(res.glob("ablation_calibration_*.json"), key=lambda f: list(ARCH_NAME).index(
        f.stem.replace("ablation_calibration_", "")) if f.stem.replace("ablation_calibration_", "") in ARCH_NAME else 9)
    if not files:
        return
    fig, axes = plt.subplots(1, len(files), figsize=(SINGLE_W, 1.85), layout="constrained", squeeze=False)
    smoke = False
    for i, f in enumerate(files):
        d = common.load_json(f)
        smoke |= bool(d.get("smoke"))
        ax = axes[0][i]
        ks = sorted({r["calib_images"] for rows in d["results"].values() for r in rows})
        for scheme in [s for s in SCHEME_ORDER if s in d["results"]]:
            rows = d["results"][scheme]
            ax.plot([r["calib_images"] for r in rows], [r["top1"] for r in rows], marker="o", ms=3.5, mec="white",
                    mew=0.4, color=SCHEME_COLOR[scheme], lw=1.1)
        ax.axhline(d["fp32_top1"], color=C_FP32, ls=":", lw=0.8)
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_locator(FixedLocator(ks))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: num(v, 0)))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlim(ks[0] / 1.4, ks[-1] * 1.4)
        ax.margins(y=0.15)
        ax.set_xlabel("jumlah citra kalibrasi")
        if i == 0:
            ax.set_ylabel(("akurasi validasi" if d["eval_split"] == "val" else "akurasi uji") + " top-1 (%)")
        ax.set_title(ARCH_NAME.get(d["arch"], d["arch"]), loc="left")
    schemes = [s for s in SCHEME_ORDER if any(s in common.load_json(f)["results"] for f in files)]
    hs = [Line2D([], [], color=SCHEME_COLOR[s], marker="o", ms=3.5, mec="white", mew=0.4, lw=1.1,
                 label=f"PTQ-{SCHEME_SHORT[s]}") for s in schemes]
    hs.append(Line2D([], [], color=C_FP32, ls=":", lw=0.8, label="FP32"))
    fig.legend(handles=hs, loc="outside lower center", ncol=len(hs))
    _note_smoke(fig, smoke)
    _save_print(fig, res / "figures" / "calibration_ablation.png")


def fig_training(res: Path):
    fp = {common.load_json(f)["arch"]: common.load_json(f) for f in sorted(res.glob("train_fp32_*.json"))}
    qa = [common.load_json(f) for f in sorted(res.glob("qat_*_*.json"))]
    if not fp and not qa:
        return
    archs = [a for a in ARCH_NAME if a in fp or any(q["arch"] == a for q in qa)]
    fig, axes = plt.subplots(2, 2, figsize=(SINGLE_W, 3.3), layout="constrained")
    a_loss, a_val = axes[0]
    for a in archs:
        if a not in fp:
            continue
        L = fp[a]["log"]
        a_loss.plot([r["epoch"] for r in L], [r["train_loss"] for r in L], color=C_FP32, ls=ARCH_LS.get(a, "-"),
                    lw=1.0)
        a_val.plot([r["epoch"] for r in L], [r["val_acc"] for r in L], color=C_FP32, ls=ARCH_LS.get(a, "-"), lw=1.0,
                   label=ARCH_NAME.get(a, a))
    a_loss.set_yscale("log")
    a_loss.set_title("FP32: loss latih", loc="left")
    a_loss.set_ylabel("loss")
    a_val.set_title("FP32: akurasi validasi", loc="left")
    a_val.set_ylabel("top-1 (%)")
    a_val.legend(loc="lower right", handlelength=2.0)
    for ax in (a_loss, a_val):
        ax.set_xlabel("epoch")
    for c, a in enumerate(archs[:2]):
        ax = axes[1][c]
        runs = sorted([q for q in qa if q["arch"] == a], key=lambda q: SCHEME_ORDER.index(q["scheme"]))
        for q in runs:
            L = q["log"]
            ax.plot([r["epoch"] for r in L], [r["val_acc_int8"] for r in L], color=SCHEME_COLOR[q["scheme"]],
                    marker="^", ms=3.2, mec="white", mew=0.3, lw=1.0)
        if runs:
            L = runs[0]["log"]
            bn = next((r["epoch"] for r in L if r.get("bn_frozen")), None)
            ob = next((r["epoch"] for r in L if r.get("observers_frozen")), None)
            if bn:
                ax.axvline(bn - 0.5, color=TEXT2, lw=0.8, ls="--", zorder=1)
            if ob:
                ax.axvline(ob - 0.5, color=TEXT2, lw=0.8, ls="-.", zorder=1)
            ax.set_xticks(range(1, len(L) + 1, 2 if len(L) > 6 else 1))
        if a in fp and fp[a].get("best_val_acc") is not None:
            ax.axhline(fp[a]["best_val_acc"], color=C_FP32, lw=0.8, ls=":")
        ax.margins(y=0.15)
        ax.set_title(f"QAT {ARCH_NAME.get(a, a)} (INT8)", loc="left")
        ax.set_xlabel("epoch QAT")
        ax.set_ylabel("top-1 (%)")
    hs = [Line2D([], [], color=SCHEME_COLOR[s], marker="^", ms=3.2, mec="white", mew=0.3, lw=1.0,
                 label=f"QAT-{SCHEME_SHORT[s]}") for s in ("perchannel", "pertensor", "paper")]
    hs += [Line2D([], [], color=C_FP32, ls=":", lw=0.8, label="FP32 terbaik"),
           Line2D([], [], color=TEXT2, ls="--", lw=0.8, label="BN dibekukan"),
           Line2D([], [], color=TEXT2, ls="-.", lw=0.8, label="observer dibekukan")]
    fig.legend(handles=hs, loc="outside lower center", ncol=3, handlelength=1.8)
    _note_smoke(fig, any(d.get("smoke") for d in list(fp.values()) + qa))
    _save_print(fig, res / "figures" / "training_curves.png")


def fig_sensitivity(res: Path, tag: str):
    d = common.load_json(Path(res) / f"sensitivity_{tag}.json")
    if not d:
        return
    schemes = [s for s in SCHEME_ORDER if s in d["schemes"]]
    layers = d["schemes"][schemes[0]]["layers"]
    names, kinds = [r["layer"] for r in layers], [r["kind"] for r in layers]
    x = list(range(len(layers)))
    mob = tag.startswith("mobilenet")
    fig, axes = plt.subplots(3, 1, figsize=(DOUBLE_W, 4.1 if mob else 4.5), layout="constrained", sharex=True)
    width = 0.84 / len(schemes)
    for j, s in enumerate(schemes):
        L = {r["layer"]: r for r in d["schemes"][s]["layers"]}
        off = (j - (len(schemes) - 1) / 2) * width
        axes[0].bar([i + off for i in x], [L[n]["recovery_pp"] or 0 for n in names], width=width, lw=0,
                    color=SCHEME_COLOR[s], zorder=2)
        axes[1].plot(x, [L[n]["act_sqnr_db"] for n in names], color=SCHEME_COLOR[s], lw=1.0, marker="o", ms=2.6,
                     mec="white", mew=0.3, zorder=3)
    axes[0].axhline(0, color=TEXT2, lw=0.8, zorder=2)
    axes[2].plot(x, [r["w_sqnr_pertensor_db"] for r in layers], color=C_PT, lw=1.0, marker="o", ms=2.6, mec="white",
                 mew=0.3, label="bobot per-tensor afin (PTQ-pt, PTQ-mk)")
    axes[2].plot(x, [r["w_sqnr_perchannel_db"] for r in layers], color=C_PC, lw=1.0, marker="o", ms=2.6,
                 mec="white", mew=0.3, label="bobot per-channel simetris (PTQ-pc)")
    for ax in axes:
        _depthwise_bands(ax, kinds)
    axes[0].set_title("pemulihan akurasi bila lapisan dibiarkan FP32", loc="left")
    axes[0].set_ylabel("pp")
    axes[1].set_title("SQNR aktivasi (kumulatif)", loc="left")
    axes[1].set_ylabel("dB")
    axes[2].set_title("SQNR bobot", loc="left")
    axes[2].set_ylabel("dB")
    axes[2].legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, borderaxespad=0.1)
    axes[1].margins(y=0.1)
    axes[2].margins(y=0.12)
    _layer_axis(axes[2], names, tag)
    hs = [Patch(color=SCHEME_COLOR[s], label=f"PTQ-{SCHEME_SHORT[s]} (semua INT8: "
                                             f"{num(d['schemes'][s]['acc_int8_all'], 2)}%)") for s in schemes]
    hs.append(Line2D([], [], ls="", label=f"FP32: {num(d['acc_fp32'], 2)}%"))
    if "depthwise" in kinds:
        hs.append(Patch(color=BAND, label="depthwise conv"))
    fig.legend(handles=hs, loc="outside upper center", ncol=len(hs), handlelength=1.0)
    _note_smoke(fig, d.get("smoke", False))
    _save_print(fig, Path(res) / "figures" / f"sensitivity_{tag}.png")


def fig_bitwidth(res: Path, tag: str):
    d = common.load_json(Path(res) / f"bitwidth_{tag}.json")
    if not d:
        return
    from matplotlib.colors import LinearSegmentedColormap, PowerNorm
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)
    bits, grans = d["bits"], [g for g in ("pertensor", "perchannel") if g in d["top1"]]
    vals = [v for g in grans for row in d["top1"][g] for v in row]
    # gamma > 1 spends most of the ramp on the high-accuracy end, where the 5-8 bit cells differ
    norm = PowerNorm(3.0, min(vals), max(max(vals), d["fp32_top1"]))
    fig = plt.figure(figsize=(DOUBLE_W, 2.35), layout="constrained")
    gs = fig.add_gridspec(1, len(grans) + 3, width_ratios=[1] * len(grans) + [0.06, 0.1, 1.35])
    gname = {"pertensor": "bobot per-tensor (afin)", "perchannel": "bobot per-channel (simetris)"}
    im = None
    for k, g in enumerate(grans):
        ax = fig.add_subplot(gs[0, k])
        grid = d["top1"][g]  # grid[i][j]: weights = bits[i], activations = bits[j]
        im = ax.imshow(grid, cmap=cmap, norm=norm, origin="lower", aspect="auto")
        for i in range(len(bits)):
            for j in range(len(bits)):
                v = grid[i][j]
                ax.text(j, i, num(v, 1), ha="center", va="center", fontsize=7,
                        color="white" if norm(v) > 0.55 else TEXT)
        i8, j8 = bits.index(8) if 8 in bits else None, bits.index(8) if 8 in bits else None
        if i8 is not None:
            for ec, lw in ((TEXT, 2.6), ("white", 1.0)):  # dark outline with a white core: visible on any cell
                ax.add_patch(Rectangle((j8 - 0.45, i8 - 0.45), 0.9, 0.9, fill=False, ec=ec, lw=lw, zorder=5))
            ax.text(j8, i8 + 0.62, "W8A8", ha="center", va="bottom", fontsize=7, color=TEXT)
        ax.set_xticks(range(len(bits)), bits)
        ax.set_yticks(range(len(bits)), bits if k == 0 else [])
        ax.tick_params(length=0)
        ax.set_xlabel("lebar bit aktivasi")
        if k == 0:
            ax.set_ylabel("lebar bit bobot")
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(gname.get(g, g), loc="left", pad=11)
    cax = fig.add_subplot(gs[0, len(grans)])
    cb = fig.colorbar(im, cax=cax)
    cb.ax.set_title("top-1 (%)", fontsize=7, loc="left", pad=7)
    # ticks evenly spaced in colour (not in value), rounded to whole percent, so they never crowd under PowerNorm
    lo, hi = norm.vmin, norm.vmax
    ticks = sorted({round(lo + (hi - lo) * q ** (1 / norm.gamma)) for q in (0.05, 0.3, 0.55, 0.8, 1.0)})
    ticks = [t for t in ticks if lo <= t <= hi]
    cb.set_ticks(ticks, labels=[num(t, 0) for t in ticks])
    cb.ax.minorticks_off()
    cb.outline.set_linewidth(0.8)
    ax = fig.add_subplot(gs[0, len(grans) + 2])
    for g, col in (("pertensor", C_PT), ("perchannel", C_PC)):
        wo = d["weight_only_top1"].get(g)
        if wo:
            ax.plot(bits, [wo[str(b)] for b in bits], color=col, marker="o", ms=3.5, mec="white", mew=0.4, lw=1.1,
                    label=f"hanya bobot ({'per-tensor' if g == 'pertensor' else 'per-channel'})")
    ax.plot(bits, [d["act_only_top1"][str(b)] for b in bits], color=TEXT, marker="D", ms=3.2, mec="white", mew=0.4,
            lw=1.1, label="hanya aktivasi (per-tensor)")
    ax.axhline(d["fp32_top1"], color=C_FP32, ls=":", lw=0.8, label="FP32")
    ax.set_xticks(bits)
    ax.set_xlabel("lebar bit tensor yang dikuantisasi (lainnya float)")
    ax.set_ylabel("akurasi validasi top-1 (%)")
    ax.set_title("bobot vs aktivasi", loc="left", pad=11)
    ax.legend(loc="lower right")
    _note_smoke(fig, d.get("smoke", False))
    _save_print(fig, Path(res) / "figures" / f"bitwidth_{tag}.png")


def fig_saturation(res: Path):
    data = [common.load_json(f) for f in Path(res).glob("saturation_*.json")]
    data = sorted([d for d in data if d and d.get("schemes")],
                  key=lambda d: list(ARCH_NAME).index(d["arch"]) if d["arch"] in ARCH_NAME else 9)
    if not data:
        return
    n = [len(next(iter(d["schemes"].values()))["layers"]) for d in data]
    fig, axes = plt.subplots(2, len(data), figsize=(DOUBLE_W, 3.1), layout="constrained", squeeze=False,
                             sharex="col", gridspec_kw={"width_ratios": [max(k, 24) for k in n]})
    order = [s for s in ("paper", "pertensor", "perchannel") if any(s in d["schemes"] for d in data)]
    desc = {"paper": "PTQ-mk (aktivasi 8 bit penuh)", "pertensor": "PTQ-pt (aktivasi 7 bit, reduce_range)",
            "perchannel": "PTQ-pc"}
    for c, d in enumerate(data):
        schemes = [s for s in order if s in d["schemes"]]
        layers = d["schemes"][schemes[0]]["layers"]
        names, kinds = [r["layer"] for r in layers], [r.get("kind") for r in layers]
        x = range(len(names))
        width = 0.84 / len(schemes)
        for j, s in enumerate(schemes):
            L = {r["layer"]: r for r in d["schemes"][s]["layers"]}
            xs = [i + (j - (len(schemes) - 1) / 2) * width for i in x]
            axes[0][c].bar(xs, [100 * L[nm]["frac_gt1lsb"] for nm in names], width=width, lw=0,
                           color=SCHEME_COLOR[s], zorder=2)
            axes[1][c].bar(xs, [L[nm]["max_lsb"] for nm in names], width=width, lw=0, color=SCHEME_COLOR[s], zorder=2)
        for ax in axes[:, c]:
            _depthwise_bands(ax, kinds)
        axes[0][c].set_yscale("symlog", linthresh=1e-4, linscale=0.4)
        axes[0][c].set_ylim(0, 3)
        axes[0][c].yaxis.set_major_locator(FixedLocator([0, 1e-4, 1e-3, 1e-2, 1e-1, 1]))
        axes[0][c].yaxis.set_major_formatter(FuncFormatter(_symlog_pct_formatter))
        axes[0][c].yaxis.set_minor_formatter(NullFormatter())
        axes[1][c].set_yscale("symlog", linthresh=1, linscale=0.5)
        axes[1][c].set_ylim(0, 200)
        axes[1][c].yaxis.set_major_locator(FixedLocator([0, 1, 10, 100]))
        axes[1][c].yaxis.set_major_formatter(FuncFormatter(lambda v, _p: num(v, 0)))
        axes[1][c].yaxis.set_minor_formatter(NullFormatter())
        axes[0][c].set_title(f"{ARCH_NAME.get(d['arch'], d['arch'])}: keluaran meleset > 1 LSB (%)", loc="left")
        axes[1][c].set_title("selisih maksimum |kernel − eksak| (LSB)", loc="left")
        _layer_axis(axes[1][c], names, d["arch"], min_gap=2)
    hs = [Patch(color=SCHEME_COLOR[s], label=desc[s]) for s in order]
    if any(r.get("kind") == "depthwise" for d in data for r in next(iter(d["schemes"].values()))["layers"]):
        hs.append(Patch(color=BAND, label="depthwise conv"))
    fig.legend(handles=hs, loc="outside upper center", ncol=len(hs), handlelength=1.0)
    _note_smoke(fig, any(d.get("smoke") for d in data))
    _save_print(fig, Path(res) / "figures" / "saturation.png")


# ---------------------------------------------------------------- notebook-only figures (English)
def fig_overview(res: Path):
    """Collision-free companion to the scatter: one row per variant, top-1 (left) and batch-1 latency (right)."""
    bench = common.load_json(res / "benchmark.json", {}) or {}
    if not bench:
        return
    fig, axes = plt.subplots(len(bench), 2, figsize=(11, 0.32 * max(len(d["variants"]) for d in bench.values()) *
                                                      len(bench) + 1.2), squeeze=False,
                             gridspec_kw={"width_ratios": [1, 1.3]})
    for r, (tag, d) in enumerate(bench.items()):
        items = sorted(d["variants"].items(), key=lambda kv: (["fp32", "ptq", "qat"].index(family(kv[0])), kv[0]))
        y = list(range(len(items)))[::-1]
        a0, a1 = axes[r]
        for yy, (name, v) in zip(y, items):
            hollow = v.get("executes_int8") is False and family(name) != "fp32"
            mk = "o" if v["runtime"].startswith("onnx") else "s"
            if v.get("top1") is not None:
                a0.scatter(v["top1"], yy, marker=mk, s=40, facecolor="white" if hollow else fcolor(name),
                           edgecolor=fcolor(name), linewidth=1.5, zorder=3)
                a0.text(v["top1"], yy + 0.28, f"{v['top1']:.2f}", ha="center", fontsize=7, color=TEXT)
            for k, shade in (("t1_b1", fcolor(name)), ("t4_b1", "#9c9c9c")):
                lat = v["latency"].get(k)
                if lat:
                    a1.scatter(lat["median_ms"], yy, marker=mk, s=34, color=shade, zorder=3)
                    a1.text(lat["median_ms"], yy + 0.28, f"{lat['median_ms']:.2f}", ha="center", fontsize=7,
                            color=TEXT)
        a0.set_yticks(y, [LABELS.get(n, n) for n, _ in items], fontsize=7)
        a1.set_yticks(y, [""] * len(y))
        a0.set_xlabel("test top-1 (%)")
        a1.set_xlabel("median latency, batch 1 (ms)  - coloured: 1 thread, grey: 4 threads")
        a0.set_title(f"{tag} - accuracy (colour = scheme; circle ONNX, square PyTorch; hollow = no INT8 kernels)",
                     color=TEXT, fontsize=8)
        a1.set_title(f"{tag} - CPU latency", color=TEXT, fontsize=8)
        for ax in (a0, a1):
            ax.grid(axis="y", visible=False)
            ax.margins(x=0.08)
        _note_smoke(fig, d["config"].get("smoke", False))
    _save(fig, res / "figures" / "variant_overview.png")


def fig_speedup(res: Path):
    bench = common.load_json(res / "benchmark.json", {}) or {}
    if not bench:
        return
    fig, axes = plt.subplots(1, len(bench), figsize=(6.2 * len(bench), 4.2), squeeze=False)
    for i, (tag, d) in enumerate(bench.items()):
        ax = axes[0][i]
        V = d["variants"]
        keys = sorted({k for v in V.values() for k in v["latency"]})
        rows = []
        for name, v in V.items():
            if family(name) == "fp32":
                continue
            base = V.get("torch_fp32" if name.startswith("torch_") else "fp32")
            if base is None:
                continue
            rows.append((name, [base["latency"][k]["median_ms"] / v["latency"][k]["median_ms"]
                                if k in v["latency"] and k in base["latency"] else math.nan for k in keys]))
        if not rows:
            continue
        width = 0.8 / len(keys)
        shades = SEQ_BLUE[1::2]
        for j, k in enumerate(keys):
            ax.bar([r + j * width for r in range(len(rows))], [s[j] for _, s in rows], width=width * 0.92,
                   label=k.replace("t", "threads=").replace("_b", ", batch="), color=shades[j % len(shades)])
        ax.axhline(1.0, color=TEXT2, lw=1, ls="--")
        ax.set_xticks([r + 0.4 - width / 2 for r in range(len(rows))], [LABELS.get(n, n) for n, _ in rows],
                      rotation=35, ha="right", fontsize=7)
        ax.set_ylabel("speed-up vs FP32 of the same runtime (x)")
        ax.set_title(f"{tag} - INT8 speed-up on CPU (median latency ratio)", color=TEXT, fontsize=8)
        ax.legend(fontsize=7)
        _note_smoke(fig, d["config"].get("smoke", False))
    _save(fig, res / "figures" / "speedup.png")


def summary_table(res: Path) -> list[dict]:
    bench = common.load_json(res / "benchmark.json", {}) or {}
    rows = []
    for tag, d in bench.items():
        b = d["config"]["batch"]
        for name, v in d["variants"].items():
            L = v["latency"]
            g = lambda k, f="median_ms": L.get(k, {}).get(f)  # noqa: E731
            rows.append({"arch": tag, "variant": name, "runtime": v["runtime"], "top1": v.get("top1"),
                         "size_mb": round(v["size_mb"], 3), "executes_int8": v.get("executes_int8"),
                         "lat_t1_b1_ms": g("t1_b1"), "lat_t4_b1_ms": g("t4_b1"),
                         f"thr_t1_b{b}_img_s": g(f"t1_b{b}", "throughput_img_s"),
                         f"thr_t4_b{b}_img_s": g(f"t4_b{b}", "throughput_img_s")})
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(res / "summary_table.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        hdr = f"{'arch':14s} {'variant':28s} {'top1':>7s} {'MB':>7s} {'t1 b1 ms':>9s} {'t4 b1 ms':>9s} {'int8?':>6s}"
        print("=" * len(hdr))
        print(hdr)
        print("-" * len(hdr))
        fmt = lambda v, p=2: "-" if v is None else f"{v:.{p}f}"  # noqa: E731
        for r in rows:
            print(f"{r['arch']:14s} {r['variant']:28s} {fmt(r['top1']):>7s} {fmt(r['size_mb']):>7s} "
                  f"{fmt(r['lat_t1_b1_ms'], 3):>9s} {fmt(r['lat_t4_b1_ms'], 3):>9s} {str(r['executes_int8']):>6s}")
        print("=" * len(hdr))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--results-dir", default=None)
    p.add_argument("--report-figures-dir", default=str(common.ROOT / "report" / "figures"),
                   help="where the report's PDF figures are copied (skipped for smoke results)")
    p.add_argument("--no-report-copy", action="store_true")
    p.add_argument("--force-report-copy", action="store_true", help="copy even if the results are a smoke run")
    p.add_argument("--only", nargs="*", default=None, help="only these figure stems (e.g. saturation model_size)")
    args = p.parse_args()
    res = Path(args.results_dir or (common.ROOT / ("results_smoke" if args.smoke else "results")))
    (res / "figures").mkdir(parents=True, exist_ok=True)
    want = lambda stem: args.only is None or stem in args.only  # noqa: E731
    for stem, fn in (("accuracy_vs_latency", fig_accuracy_vs_latency), ("variant_overview", fig_overview),
                     ("model_size", fig_size), ("speedup", fig_speedup), ("calibration_ablation", fig_calibration),
                     ("training_curves", fig_training), ("saturation", fig_saturation)):
        if not want(stem):
            continue
        try:
            fn(res)
        except Exception as e:  # noqa: BLE001
            common.log_error(res, f"figure_{fn.__name__}", e)
    for f in sorted(res.glob("sensitivity_*.json")):
        if want(f.stem):
            try:
                fig_sensitivity(res, f.stem.replace("sensitivity_", ""))
            except Exception as e:  # noqa: BLE001
                common.log_error(res, f"figure_sensitivity_{f.stem}", e)
    for f in sorted(res.glob("bitwidth_*.json")):
        if want(f.stem):
            try:
                fig_bitwidth(res, f.stem.replace("bitwidth_", ""))
            except Exception as e:  # noqa: BLE001
                common.log_error(res, f"figure_bitwidth_{f.stem}", e)
    summary_table(res)
    print("[fig] report widths: " + ", ".join(f"{k}={v}" for k, v in REPORT_WIDTH.items()))
    if not args.no_report_copy:
        copy_report_figures(res, Path(args.report_figures_dir), args.force_report_copy)


if __name__ == "__main__":
    main()
