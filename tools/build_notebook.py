"""Build notebooks/E1_quantization_replication.ipynb with nbformat (the notebook is NOT executed here).

    python tools/build_notebook.py
"""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "E1_quantization_replication.ipynb"

cells: list = []


def md(s: str):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s: str):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


md(r"""
# E1 - Quantization & ONNX: replikasi skala kecil Jacob et al. (CVPR 2018)

**Paper:** B. Jacob et al., *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only
Inference*, CVPR 2018 (arXiv:1712.05877).
**Mata kuliah:** IF5152 Computer Vision, ITB. **Mahasiswa:** Dzaky Aurelia Fawwaz (13523065). **Track:** E1.

Notebook ini adalah *front-end* dari pipeline di `src/`. Setiap tahap dijalankan sebagai proses Python terpisah
(perintah yang sama persis dengan README), lalu notebook membaca file hasil di `results/` (JSON/CSV/PNG) dan
menampilkannya sebagai tabel dan gambar.

Pertanyaan yang dijawab:
1. Berapa penurunan akurasi FP32 -> INT8 untuk **PTQ** (post-training quantization) dan **QAT**
   (quantization-aware training) pada ResNet-18 dan MobileNetV2 (CIFAR-10)?
2. Apakah INT8 benar-benar lebih cepat dan lebih kecil di **CPU ONNX Runtime**? Mengapa tidak di GPU tanpa TensorRT?
3. Layer mana yang paling sensitif terhadap kuantisasi, dan mengapa (per-tensor vs per-channel, depthwise conv)?
4. Apakah aritmetika integer murni pada paper (Sec. 2) mereproduksi output kernel INT8 PyTorch?
""")

md(r"""
## 0. Pengaturan

* `RUN_PIPELINE = False`: notebook hanya membaca hasil yang sudah ada di `results/` (cepat).
* `RUN_PIPELINE = True`: notebook menjalankan ulang setiap tahap (full run sekitar 3-3,5 jam di RTX 3060 Laptop +
  Ryzen 9 6900HS; lihat README).
* `SMOKE = True`: versi sangat kecil untuk cek bahwa kode berjalan (hasil ditulis ke `results_smoke/`,
  angkanya tidak bermakna).
""")

code(r"""
import json, subprocess, sys
from pathlib import Path
import pandas as pd
from IPython.display import Image, Markdown, display

ROOT = Path.cwd().resolve()
if not (ROOT / "src").exists():          # notebook dijalankan dari folder notebooks/
    ROOT = ROOT.parent
RUN_PIPELINE = False
SMOKE = False
ARCHS = ["resnet18", "mobilenet_v2"]
SEED = 42
RES = ROOT / ("results_smoke" if SMOKE else "results")
pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 200)

def run(script, *args):
    # Jalankan satu tahap pipeline sebagai proses terpisah (sama seperti perintah di README).
    cmd = [sys.executable, str(ROOT / "src" / script), *map(str, args), "--seed", str(SEED)]
    if SMOKE:
        cmd.append("--smoke")
    print(">>>", " ".join(cmd))
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    lines = [l for l in p.stdout.splitlines() if "Warning" not in l and "warn" not in l]
    print("\n".join(lines[-40:]))
    if p.returncode != 0:
        print(p.stderr[-3000:])
        raise RuntimeError(f"{script} gagal (returncode {p.returncode})")

def load(name, default=None):
    f = RES / name
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else default

def show_fig(name, width=900):
    f = RES / "figures" / name
    display(Image(filename=str(f), width=width)) if f.exists() else print(f"(belum ada) {f}")

print("ROOT =", ROOT, "| hasil dibaca dari", RES)
""")

md("## 1. Lingkungan (hardware & versi) - dicatat otomatis ke `results/env.json`")
code(r"""
env = load("env.json", {})
pd.Series(env, dtype=object).to_frame("nilai")
""")

md(r"""
## 2. Baseline FP32

ResNet-18 dan MobileNetV2 versi *quantizable* dari torchvision (sudah berisi `QuantStub`/`DeQuantStub`, skip-add
`FloatFunctional`, dan `fuse_model()`), diadaptasi ke citra 32x32: ResNet-18 memakai conv1 3x3 stride 1 tanpa
maxpool; MobileNetV2 memakai stride 1 pada conv pertama dan pada stage kedua (c=24). Training: SGD momentum 0,9
nesterov, weight decay 5e-4, cosine LR, batch 128, AMP, 60 epoch. Split tetap 45k/5k (train/val) dengan seed 42;
test 10k hanya untuk angka akhir.
""")
code(r"""
if RUN_PIPELINE:
    for a in ARCHS:
        run("train_fp32.py", "--arch", a)
rows = []
for a in ARCHS:
    d = load(f"train_fp32_{a}.json")
    if d:
        rows.append({k: d[k] for k in ("arch", "params", "epochs", "best_epoch", "best_val_acc", "test_acc_fp32_cpu",
                                       "mean_epoch_time_s", "train_time_s", "device")})
pd.DataFrame(rows)
""")
code('show_fig("training_curves.png")')

md(r"""
## 3. PTQ eager-mode PyTorch (CPU, engine x86)

Fuse Conv+BN(+ReLU) -> observer -> kalibrasi pada batch validasi -> `convert` ke INT8. Tiga skema:
* `perchannel`: default x86 PyTorch (HistogramObserver aktivasi, bobot per-channel simetris);
* `pertensor`: paling dekat dengan paper (satu scale/zero-point per tensor, rentang dari min/max, bobot affine);
* `pertensor_hist`: HistogramObserver + bobot per-tensor (hanya granularitas bobot yang berbeda dari `perchannel`).

Catatan: paper tidak memiliki eksperimen PTQ; PTQ di sini adalah baseline pembanding untuk QAT.
""")
code(r"""
if RUN_PIPELINE:
    for a in ARCHS:
        run("ptq.py", "--arch", a)
rows = []
for a in ARCHS:
    d = load(f"ptq_{a}.json")
    if not d: continue
    rows.append({"arch": a, "scheme": "FP32", "test_top1": d["fp32"]["test_top1"], "drop_pp": 0.0,
                 "state_dict_mb": d["fp32"]["state_dict_mb"]})
    for s, r in d["schemes"].items():
        rows.append({"arch": a, "scheme": s, "test_top1": r["test_top1"], "drop_pp": r["drop_vs_fp32"],
                     "state_dict_mb": r["state_dict_mb"], "calib_time_s": r["calib_time_s"]})
pd.DataFrame(rows)
""")
md("### Ablasi ukuran set kalibrasi")
code('show_fig("calibration_ablation.png", 800)')

md(r"""
## 4. QAT (quantization-aware training)

Mulai dari checkpoint FP32, fusi QAT (BN tetap disimulasikan), FakeQuantize pada bobot dan aktivasi, fine-tuning
10 epoch (lr 1e-3 cosine). Statistik BN dibekukan setelah epoch 4 dan rentang kuantisasi (observer) setelah epoch 6,
mengikuti praktik paper (Sec. 3.2) dan tutorial PyTorch. Model dipilih dari akurasi INT8 di validasi.
""")
code(r"""
if RUN_PIPELINE:
    for a in ARCHS:
        for s in ("perchannel", "pertensor"):
            run("qat.py", "--arch", a, "--scheme", s)
rows = []
for a in ARCHS:
    for s in ("perchannel", "pertensor"):
        d = load(f"qat_{a}_{s}.json")
        if d:
            rows.append({k: d[k] for k in ("arch", "scheme", "fp32_test_top1", "test_top1_int8", "drop_vs_fp32",
                                           "test_top1_fakequant", "test_top1_qat_weights_float", "best_epoch",
                                           "train_time_s")})
pd.DataFrame(rows)
""")

md(r"""
## 5. Ekspor ONNX dan verifikasi

Varian: FP32; PTQ ONNX Runtime `quantize_static` (QDQ, aktivasi U8, bobot S8, per-channel / per-tensor, plus
varian `reduce_range` untuk diagnosis saturasi AVX2); model INT8 PyTorch (PTQ dan QAT) yang diekspor ke QDQ;
graf fake-quant QAT; serta *fallback* `quantize_static` pada bobot float hasil QAT. Kolom `executes_int8`
berasal dari graf yang benar-benar dieksekusi ORT setelah optimasi (ada `QLinearConv`, tidak ada `Conv` float).
""")
code(r"""
if RUN_PIPELINE:
    for a in ARCHS:
        run("export_onnx.py", "--arch", a)
ver = load("onnx_verification.json", {})
rows = []
for a, d in ver.items():
    for v, r in d["variants"].items():
        rows.append({"arch": a, "variant": v, "status": r.get("status"), "onnx_top1": r.get("onnx_top1"),
                     "reference": r.get("reference"), "max_abs_diff": r.get("max_abs_diff"),
                     "top1_agreement": r.get("top1_agreement"), "executes_int8": r.get("executes_int8"),
                     "int8_nodes": r.get("int8_kernel_nodes"), "float_conv": r.get("float_conv_nodes"),
                     "size_mb": r.get("size_mb"), "error": (r.get("error") or "")[:90]})
pd.DataFrame(rows)
""")

md(r"""
## 6. Benchmark CPU (ONNX Runtime & PyTorch) + konteks GPU

Median latensi batch 1 (warm-up 20, 200 run), throughput batch 32, untuk 1 dan 4 intra-op thread.
Konteks GPU: FP32 vs FP16 PyTorch di CUDA, dan percobaan memindahkan model INT8 PyTorch ke CUDA
(kernel terkuantisasi PyTorch hanya untuk CPU; percobaan dijalankan di proses anak dan exit code-nya dicatat).
""")
code(r"""
if RUN_PIPELINE:
    for a in ARCHS:
        run("benchmark.py", "--arch", a)
    subprocess.run([sys.executable, str(ROOT / "src" / "make_figures.py"), "--results-dir", str(RES)], cwd=ROOT)
f = RES / "summary_table.csv"
pd.read_csv(f) if f.exists() else print("jalankan make_figures.py dulu")
""")
code(r"""
show_fig("accuracy_vs_latency.png", 1000)
show_fig("variant_overview.png", 1000)
show_fig("speedup.png", 1000)
show_fig("model_size.png", 1000)
""")
code(r"""
bench = load("benchmark.json", {})
for a, d in bench.items():
    g = d.get("gpu_context", {})
    display(Markdown(f"**{a}** - GPU: {g.get('device')}; ORT providers: {g.get('onnxruntime_providers')}"))
    rows = {k: {"b1_median_ms": v["b1"]["median_ms"], "b32_img_s": v.get("b32", {}).get("throughput_img_s")}
            for k, v in g.items() if k.startswith("pytorch_cuda_")}
    display(pd.DataFrame(rows).T)
    pr = g.get("cuda_int8_probe")
    if pr:
        print("INT8-on-CUDA probe:", {k: pr[k] for k in ("returncode", "returncode_hex", "crashed", "succeeded")})
""")

md(r"""
## 7. Diagnosis layer yang sensitif terhadap kuantisasi

(a) SQNR aktivasi per layer (FP32 vs INT8, kumulatif), (b) ablasi satu-per-satu: seluruh jaringan INT8 kecuali
layer *i* yang tetap FP32, diukur pada subset validasi yang terpisah dari gambar kalibrasi, (c) statistik bobot
setelah BN folding: rasio rentang per-tensor terhadap rentang per-channel dan SQNR bobot per-tensor vs per-channel.
""")
code(r"""
if RUN_PIPELINE:
    for a in ARCHS:
        run("sensitivity.py", "--arch", a)
for a in ARCHS:
    d = load(f"sensitivity_{a}.json")
    if not d: continue
    display(Markdown(f"### {a}: FP32 {d['acc_fp32']:.2f}% pada {d['n_eval']} gambar validasi"))
    for s, r in d["schemes"].items():
        display(Markdown(f"**{s}**: semua INT8 = {r['acc_int8_all']:.2f}% (turun {r['drop_pp']:.2f} pp)"))
        display(pd.DataFrame(r["top5_sensitive"]))
        display(pd.DataFrame(r["mean_by_kind"]).T)
    show_fig(f"sensitivity_{a}.png", 1000)
""")

md(r"""
## 8. Aritmetika integer murni (paper Sec. 2)

Satu layer Conv(+ReLU), satu depthwise conv (MobileNetV2), dan layer Linear terakhir dihitung ulang dengan NumPy
memakai akumulasi int32, bias int32 (scale S1*S2), pengali M = S1*S2/S3 = 2^-n * M0 (fixed-point Q31) dengan
`SaturatingRoundingDoublingHighMul` + `RoundingDivideByPOT`, lalu dibandingkan bit-per-bit dengan output PyTorch.
""")
code(r"""
if RUN_PIPELINE:
    for a in ARCHS:
        run("intarith_check.py", "--arch", a)
ia = load("intarith_check.json", {})
rows = []
for a, d in ia.items():
    if a == "headline":
        continue
    for s, layers in d["schemes"].items():
        for n, r in layers.items():
            rows.append({"arch": a, "scheme": s, "layer": n, "type": r["type"], "eq7_ok": r["eq7_expanded_equals_direct"],
                         "int_only_exact_%": 100 * r["intonly_vs_pytorch_exact_frac"], "max_lsb": r["intonly_vs_pytorch_max_lsb"],
                         "float_requant_exact_%": 100 * r["floatreq_vs_pytorch_exact_frac"], "M": r["M_example"],
                         "M0": r["M0_example"], "n": r["n_shift_example"]})
pd.DataFrame(rows)
""")

md("## 9. Log error (bukti friction point)")
code(r"""
for f in sorted((RES / "errors").glob("*.txt")):
    txt = f.read_text(encoding="utf-8").splitlines()
    first = next((l for l in txt if "Error" in l or "returncode" in l), txt[min(4, len(txt) - 1)] if txt else "")
    print(f"{f.name}: {first[:200]}")
""")

md(r"""
## 10. Ringkasan

Isi ringkasan ini dari tabel di atas setelah full run (angka jangan diketik ulang dari ingatan; ambil dari
`results/summary_table.csv`, `results/ptq_*.json`, `results/qat_*.json`, `results/sensitivity_*.json`).
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python", "version": "3.12"}}
OUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, OUT)
print(f"wrote {OUT} ({len(cells)} cells)")
