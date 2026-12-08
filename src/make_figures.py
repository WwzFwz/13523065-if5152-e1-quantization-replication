"""Stage 8 - figures and the final summary table, built only from results/*.json.

Figures (results/figures/)
    accuracy_vs_latency.png      top-1 vs CPU batch-1 median latency (1 and 4 threads), per arch
    variant_overview.png         same data as a per-variant dot table (no overlapping labels, values printed)
    model_size.png               on-disk size per variant
    speedup.png                  latency speed-up of INT8 variants vs FP32 of the same runtime
    calibration_ablation.png     PTQ top-1 vs number of calibration images
    training_curves.png          FP32 training and QAT fine-tuning curves
    sensitivity_{arch}.png       per-layer diagnosis (recovery, activation SQNR, weight SQNR)
    bitwidth_{arch}.png          fake-quant PTQ top-1 for weight x activation bits (heatmaps) + weight-only vs
                                 activation-only curves
    saturation.png               per-layer INT8 kernel error vs the exact reference (paper vs pertensor scheme)
Every figure is also written as a PDF with the same stem. Nothing here loads a checkpoint: all figures can be
regenerated from results/ alone.
Table
    results/summary_table.csv    one row per (arch, variant): top1, size, latency t1/t4, throughput, int8 executed

Example:
    python src/make_figures.py
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import common  # noqa: E402

# Reference categorical palette (dataviz skill, light mode), fixed order: FP32, PTQ, QAT.
C_FP32, C_PTQ, C_QAT = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
# the three main schemes take the first three (all-pairs CVD-safe) slots; pertensor_hist the 4th (yellow)
C_SLOT4 = "#f2a600"
SCHEME_COLOR = {"perchannel": C_FP32, "pertensor": C_PTQ, "paper": C_QAT, "pertensor_hist": C_SLOT4}
SCHEME_MARKER = {"perchannel": "o", "pertensor": "s", "paper": "D", "pertensor_hist": "^"}
ARCH_LS = {"resnet18": "-", "mobilenet_v2": "--", "mobilenet_v2_relu6": ":"}
# sequential blue ramp (dataviz reference palette, steps 100 -> 700)
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 2,
})

LABELS = {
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


def fcolor(variant: str) -> str:
    return {"fp32": C_FP32, "ptq": C_PTQ, "qat": C_QAT}[family(variant)]


def _save(fig, path: Path):
    """PNG (results/figures, notebook) + vector PDF with the same stem (copied to report/figures/)."""
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(Path(path).with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {path} (+ .pdf)")


# figure stems used by report/main.tex (igfile{<stem>}); copied as <stem>.pdf into report/figures/
REPORT_FIGURES = ("accuracy_vs_latency", "sensitivity_resnet18", "sensitivity_mobilenet_v2", "calibration_ablation",
                  "training_curves", "model_size", "bitwidth_resnet18", "bitwidth_mobilenet_v2", "saturation")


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
        fig.text(0.99, 0.01, "SMOKE RUN - numbers not meaningful", ha="right", va="bottom", color=TEXT2, fontsize=7)


def _place_labels(fig, ax, pts, fontsize=6.5):
    """Greedy label placement: labels go right of their point and are pushed vertically until they do not
    overlap an already placed label; a thin leader line links moved labels to their point."""
    ax.margins(x=0.25, y=0.12)
    fig.canvas.draw()
    to_disp = ax.transData.transform
    placed = []
    char_w, line_h = fontsize * 0.55 * fig.dpi / 72, fontsize * 1.25 * fig.dpi / 72
    for x, y, text in sorted(pts, key=lambda p: (-p[1], p[0])):
        px, py = to_disp((x, y))
        w = char_w * len(text)
        dy, step = 0.0, 0
        while True:
            box = (px + 6, py + dy - line_h / 2, px + 6 + w, py + dy + line_h / 2)
            if not any(box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3] for b in placed):
                break
            step += 1
            dy = line_h * ((step + 1) // 2) * (1 if step % 2 else -1)
        placed.append(box)
        dy_pt = dy * 72 / fig.dpi
        ax.annotate(text, (x, y), textcoords="offset points", xytext=(6, dy_pt), va="center", fontsize=fontsize,
                    color=TEXT, arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.5) if abs(dy) > 1 else None)


def fig_accuracy_vs_latency(res: Path):
    bench = common.load_json(res / "benchmark.json", {}) or {}
    if not bench:
        return
    threads = sorted({int(k.split("_")[0][1:]) for d in bench.values() for v in d["variants"].values()
                      for k in v["latency"] if k.endswith("_b1")})
    fig, axes = plt.subplots(len(bench), len(threads), figsize=(5.2 * len(threads), 4.0 * len(bench)), squeeze=False)
    smoke = False
    for r, (tag, d) in enumerate(bench.items()):
        smoke |= d["config"].get("smoke", False)
        for c, t in enumerate(threads):
            ax = axes[r][c]
            pts = []
            for name, v in d["variants"].items():
                lat = v["latency"].get(f"t{t}_b1")
                if lat is None or v.get("top1") is None:
                    continue
                marker = "o" if v["runtime"].startswith("onnx") else "s"
                hollow = v.get("executes_int8") is False and family(name) != "fp32"
                ax.scatter(lat["median_ms"], v["top1"], s=46, marker=marker, zorder=3,
                           facecolor="white" if hollow else fcolor(name), edgecolor=fcolor(name), linewidth=1.6)
                pts.append((lat["median_ms"], v["top1"], LABELS.get(name, name)))
            _place_labels(fig, ax, pts)
            ax.set_title(f"{tag} - CPU, batch 1, {t} thread{'s' if t > 1 else ''}", color=TEXT, fontsize=9)
            ax.set_xlabel("median latency (ms)")
            ax.set_ylabel("test top-1 (%)")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", color=C_FP32, label="FP32"),
               Line2D([], [], marker="o", ls="", color=C_PTQ, label="PTQ INT8"),
               Line2D([], [], marker="o", ls="", color=C_QAT, label="QAT INT8"),
               Line2D([], [], marker="o", ls="", mfc="white", mec=TEXT2, label="hollow: no INT8 kernels executed"),
               Line2D([], [], marker="o", ls="", color=TEXT2, label="circle: ONNX Runtime"),
               Line2D([], [], marker="s", ls="", color=TEXT2, label="square: PyTorch eager")]
    fig.legend(handles=handles, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.02), fontsize=7)
    _note_smoke(fig, smoke)
    _save(fig, res / "figures" / "accuracy_vs_latency.png")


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
                a0.text(v["top1"], yy + 0.28, f"{v['top1']:.2f}", ha="center", fontsize=6, color=TEXT)
            for k, shade in (("t1_b1", fcolor(name)), ("t4_b1", "#9c9c9c")):
                lat = v["latency"].get(k)
                if lat:
                    a1.scatter(lat["median_ms"], yy, marker=mk, s=34, color=shade, zorder=3)
                    a1.text(lat["median_ms"], yy + 0.28, f"{lat['median_ms']:.2f}", ha="center", fontsize=6,
                            color=TEXT)
        a0.set_yticks(y, [LABELS.get(n, n) for n, _ in items], fontsize=7)
        a1.set_yticks(y, [""] * len(y))
        a0.set_xlabel("test top-1 (%)")
        a1.set_xlabel("median latency, batch 1 (ms)  - coloured: 1 thread, grey: 4 threads")
        a0.set_title(f"{tag} - accuracy", color=TEXT, fontsize=9)
        a1.set_title(f"{tag} - CPU latency", color=TEXT, fontsize=9)
        for ax in (a0, a1):
            ax.grid(axis="y", visible=False)
            ax.margins(x=0.08)
        _note_smoke(fig, d["config"].get("smoke", False))
    _save(fig, res / "figures" / "variant_overview.png")


def fig_size(res: Path):
    bench = common.load_json(res / "benchmark.json", {}) or {}
    if not bench:
        return
    fig, axes = plt.subplots(1, len(bench), figsize=(6.2 * len(bench), 4.2), squeeze=False)
    for i, (tag, d) in enumerate(bench.items()):
        ax = axes[0][i]
        items = sorted(d["variants"].items(), key=lambda kv: -kv[1]["size_mb"])
        y = range(len(items))
        ax.barh(list(y), [v["size_mb"] for _, v in items], color=[fcolor(n) for n, _ in items], height=0.7,
                edgecolor="white", linewidth=2)
        ax.set_yticks(list(y), [LABELS.get(n, n) for n, _ in items], fontsize=7)
        for yy, (_, v) in zip(y, items):
            ax.text(v["size_mb"], yy, f" {v['size_mb']:.1f}", va="center", fontsize=7, color=TEXT)
        ax.set_xlabel("size on disk (MB)  [ONNX file / PyTorch state_dict]")
        ax.set_title(f"{tag} - model size", color=TEXT, fontsize=9)
        ax.grid(axis="y", visible=False)
        _note_smoke(fig, d["config"].get("smoke", False))
    _save(fig, res / "figures" / "model_size.png")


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
        shades = ["#9cc4f2", "#257de0", "#f9b48f", "#f47230"]
        for j, k in enumerate(keys):
            ax.bar([r + j * width for r in range(len(rows))], [s[j] for _, s in rows], width=width * 0.92,
                   label=k.replace("t", "threads=").replace("_b", ", batch="), color=shades[j % len(shades)])
        ax.axhline(1.0, color=TEXT2, lw=1, ls="--")
        ax.set_xticks([r + 0.4 - width / 2 for r in range(len(rows))], [LABELS.get(n, n) for n, _ in rows],
                      rotation=35, ha="right", fontsize=7)
        ax.set_ylabel("speed-up vs FP32 of the same runtime (x)")
        ax.set_title(f"{tag} - INT8 speed-up on CPU (median latency ratio)", color=TEXT, fontsize=9)
        ax.legend(fontsize=7)
        _note_smoke(fig, d["config"].get("smoke", False))
    _save(fig, res / "figures" / "speedup.png")


def fig_calibration(res: Path):
    files = sorted(res.glob("ablation_calibration_*.json"))
    if not files:
        return
    fig, axes = plt.subplots(1, len(files), figsize=(5.0 * len(files), 3.6), squeeze=False)
    for i, f in enumerate(files):
        d = common.load_json(f)
        ax = axes[0][i]
        for scheme, rows in d["results"].items():
            ax.plot([r["calib_images"] for r in rows], [r["top1"] for r in rows], marker=SCHEME_MARKER.get(scheme, "o"),
                    ms=6, color=SCHEME_COLOR.get(scheme, TEXT2), label=f"PTQ {scheme}")
        ax.axhline(d["fp32_top1"], color=TEXT2, ls="--", lw=1.2, label="FP32")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("calibration images (log2)")
        ax.set_ylabel(f"{d['eval_split']} top-1 (%)")
        ax.set_title(f"{d['arch']} - calibration-set size", color=TEXT, fontsize=9)
        ax.legend(fontsize=7)
        _note_smoke(fig, d.get("smoke", False))
    _save(fig, res / "figures" / "calibration_ablation.png")


def fig_training(res: Path):
    fp = sorted(res.glob("train_fp32_*.json"))
    qa = sorted(res.glob("qat_*_*.json"))
    if not fp and not qa:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for f, col in zip(fp, (C_FP32, C_PTQ, C_QAT)):
        d = common.load_json(f)
        axes[0].plot([r["epoch"] for r in d["log"]], [r["val_acc"] for r in d["log"]], color=col, label=d["arch"])
    axes[0].set_title("FP32 training - validation top-1", color=TEXT, fontsize=9)
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("val top-1 (%)")
    axes[0].legend(fontsize=7)
    for f in qa:  # colour = scheme, line style = architecture (6+ runs; no colour cycling)
        d = common.load_json(f)
        axes[1].plot([r["epoch"] for r in d["log"]], [r["val_acc_int8"] for r in d["log"]],
                     color=SCHEME_COLOR.get(d["scheme"], TEXT2), ls=ARCH_LS.get(d["arch"], "-"),
                     marker=SCHEME_MARKER.get(d["scheme"], "o"), ms=5, label=f"{d['arch']} {d['scheme']} (INT8)")
    axes[1].set_title("QAT fine-tuning - validation top-1 of the converted INT8 model", color=TEXT, fontsize=9)
    axes[1].set_xlabel("QAT epoch")
    axes[1].legend(fontsize=7)
    _note_smoke(fig, any(common.load_json(f).get("smoke") for f in fp + qa))
    _save(fig, res / "figures" / "training_curves.png")


def fig_sensitivity(res: Path, tag: str):
    d = common.load_json(Path(res) / f"sensitivity_{tag}.json")
    if not d:
        return
    schemes = list(d["schemes"])
    layers = d["schemes"][schemes[0]]["layers"]
    x = list(range(len(layers)))
    fig, axes = plt.subplots(3, 1, figsize=(max(8, 0.2 * len(x) + 4), 9), sharex=True)
    width = 0.8 / len(schemes)
    for j, s in enumerate(schemes):
        L = d["schemes"][s]["layers"]
        axes[0].bar([i + j * width for i in x], [r["recovery_pp"] if r["recovery_pp"] is not None else 0 for r in L],
                    width=width * 0.9, color=SCHEME_COLOR.get(s, TEXT2),
                    label=f"{s} (all-INT8 {d['schemes'][s]['acc_int8_all']:.2f}%, FP32 {d['acc_fp32']:.2f}%)")
        axes[1].plot(x, [r["act_sqnr_db"] for r in L], marker="o", ms=4, color=SCHEME_COLOR.get(s, TEXT2), label=s)
    axes[0].axhline(0, color=TEXT2, lw=0.8)
    axes[0].set_ylabel("acc. recovery when layer\nkept FP32 (pp)")
    axes[0].legend(fontsize=7)
    axes[1].set_ylabel("activation SQNR (dB)\n(cumulative)")
    axes[1].legend(fontsize=7)
    axes[2].plot(x, [r["w_sqnr_pertensor_db"] for r in layers], marker="o", ms=4, color=C_PTQ,
                 label="weights per-tensor affine int8")
    axes[2].plot(x, [r["w_sqnr_perchannel_db"] for r in layers], marker="o", ms=4, color=C_FP32,
                 label="weights per-channel symmetric int8")
    dw = [i for i, r in enumerate(layers) if r["kind"] == "depthwise"]
    for i in dw:
        for ax in axes:
            ax.axvspan(i - 0.4, i + 0.4 + width, color="#eeeeee", zorder=0, lw=0)
    axes[2].set_ylabel("weight SQNR (dB)")
    axes[2].legend(fontsize=7, title="grey bands = depthwise conv" if dw else None, title_fontsize=7)
    axes[2].set_xticks(x, [r["layer"] for r in layers], rotation=90, fontsize=6)
    axes[0].set_title(f"{tag} - per-layer quantization sensitivity (val subset n={d['n_eval']})", color=TEXT, fontsize=9)
    _note_smoke(fig, d.get("smoke", False))
    _save(fig, Path(res) / "figures" / f"sensitivity_{tag}.png")


def fig_bitwidth(res: Path, tag: str):
    d = common.load_json(Path(res) / f"bitwidth_{tag}.json")
    if not d:
        return
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)
    bits, grans = d["bits"], list(d["top1"])
    vals = [v for g in grans for row in d["top1"][g] for v in row]
    vmin, vmax = min(vals), max(max(vals), d["fp32_top1"])
    fig, axes = plt.subplots(1, len(grans) + 1, figsize=(4.0 * (len(grans) + 1), 3.8),
                             gridspec_kw={"width_ratios": [1] * len(grans) + [1.15]})
    for ax, g in zip(axes, grans):
        grid = d["top1"][g]
        im = ax.imshow(grid, cmap=cmap, vmin=vmin, vmax=vmax, origin="lower", aspect="equal")
        for i, w in enumerate(bits):
            for j, a in enumerate(bits):
                v = grid[i][j]
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7,
                        color="white" if (v - vmin) / max(1e-9, vmax - vmin) > 0.55 else TEXT)
        ax.set_xticks(range(len(bits)), bits)
        ax.set_yticks(range(len(bits)), bits)
        ax.set_xlabel("activation bits")
        ax.set_ylabel("weight bits")
        ax.grid(False)
        ax.set_title(f"{tag} - weights {g}", color=TEXT, fontsize=9)
    cb = fig.colorbar(im, ax=list(axes[:len(grans)]), shrink=0.8, pad=0.02)
    cb.set_label("val top-1 (%)", color=TEXT)
    ax = axes[-1]
    wo = d["weight_only_top1"][grans[0]]
    ax.plot(bits, [wo[str(b)] for b in bits], marker="o", ms=6, color=C_FP32, label=f"weights only ({grans[0]})")
    ax.plot(bits, [d["act_only_top1"][str(b)] for b in bits], marker="s", ms=6, color=C_PTQ, label="activations only")
    ax.axhline(d["fp32_top1"], color=TEXT2, ls="--", lw=1.2, label="FP32")
    ax.set_xticks(bits)
    ax.set_xlabel("bits of the quantized tensor (the other stays float)")
    ax.set_ylabel("val top-1 (%)")
    ax.set_title("which is more sensitive?", color=TEXT, fontsize=9)
    ax.legend(fontsize=7)
    fig.suptitle(f"{tag} - post-training fake quantization, {d['eval_desc']}"
                 + ("   [SMOKE RUN - numbers not meaningful]" if d.get("smoke") else ""), color=TEXT, fontsize=9)
    path = Path(res) / "figures" / f"bitwidth_{tag}.png"
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {path} (+ .pdf)")


def fig_saturation(res: Path):
    files = sorted(Path(res).glob("saturation_*.json"))
    data = [common.load_json(f) for f in files]
    data = [d for d in data if d and d.get("schemes")]
    if not data:
        return
    fig, axes = plt.subplots(2, len(data), figsize=(max(6.5, 0.16 * max(len(next(iter(d["schemes"].values()))
                                                                            ["layers"]) for d in data) + 3) * len(data),
                                                     6.2), squeeze=False, sharex="col")
    for c, d in enumerate(data):
        schemes = list(d["schemes"])
        layers = [r["layer"] for r in d["schemes"][schemes[0]]["layers"]]
        x = range(len(layers))
        width = 0.8 / len(schemes)
        for j, s in enumerate(schemes):
            L = {r["layer"]: r for r in d["schemes"][s]["layers"]}
            r = d["schemes"][s]
            lab = (f"{s}: top-1 {r['acc_int8_pytorch']:.2f}% PyTorch vs {r['acc_int8_exact_kernels']:.2f}% exact "
                   f"({r['acc_gap_pp']:+.2f} pp)")
            xs = [i + j * width for i in x]
            axes[0][c].bar(xs, [100 * L[n]["frac_gt1lsb"] for n in layers], width=width * 0.9,
                           color=SCHEME_COLOR.get(s, TEXT2), label=lab)
            axes[1][c].bar(xs, [L[n]["max_lsb"] for n in layers], width=width * 0.9, color=SCHEME_COLOR.get(s, TEXT2),
                           label=s)
        axes[0][c].set_yscale("symlog", linthresh=1e-3)
        axes[0][c].set_ylabel("outputs off by > 1 LSB (%)")
        axes[0][c].set_title(f"{d['arch']} - PyTorch INT8 kernel vs exact reference, identical inputs "
                             f"({d['eval_split']})", color=TEXT, fontsize=9)
        axes[0][c].legend(fontsize=7)
        axes[1][c].set_ylabel("max |difference| (LSB)")
        axes[1][c].set_xticks([i + 0.4 - width / 2 for i in x], layers, rotation=90, fontsize=6)
        axes[1][c].legend(fontsize=7)
        _note_smoke(fig, d.get("smoke", False))
    _save(fig, Path(res) / "figures" / "saturation.png")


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
    args = p.parse_args()
    res = Path(args.results_dir or (common.ROOT / ("results_smoke" if args.smoke else "results")))
    (res / "figures").mkdir(parents=True, exist_ok=True)
    for fn in (fig_accuracy_vs_latency, fig_overview, fig_size, fig_speedup, fig_calibration, fig_training,
               fig_saturation):
        try:
            fn(res)
        except Exception as e:  # noqa: BLE001
            common.log_error(res, f"figure_{fn.__name__}", e)
    for f in sorted(res.glob("sensitivity_*.json")):
        try:
            fig_sensitivity(res, f.stem.replace("sensitivity_", ""))
        except Exception as e:  # noqa: BLE001
            common.log_error(res, f"figure_sensitivity_{f.stem}", e)
    for f in sorted(res.glob("bitwidth_*.json")):
        try:
            fig_bitwidth(res, f.stem.replace("bitwidth_", ""))
        except Exception as e:  # noqa: BLE001
            common.log_error(res, f"figure_bitwidth_{f.stem}", e)
    summary_table(res)
    if not args.no_report_copy:
        copy_report_figures(res, Path(args.report_figures_dir), args.force_report_copy)


if __name__ == "__main__":
    main()
