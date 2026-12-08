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
4. Apakah aritmetika integer murni pada paper (Sec. 2) mereproduksi output kernel INT8 PyTorch, termasuk
   penjumlahan residual?
5. Apakah rentang persis paper (aktivasi 8-bit penuh, bobot [-127, 127]) memicu saturasi pada kernel CPU AVX2?
6. Apakah bobot lebih sensitif terhadap pengurangan bit depth daripada aktivasi (Table 4.7/4.8)?
""")

md(r"""
## 0. Pengaturan

* `RUN_PIPELINE = False`: notebook hanya membaca hasil yang sudah ada di `results/` (cepat, tidak butuh
  checkpoint maupun GPU; semua tabel dan gambar dibangun dari file JSON/CSV/NPY yang tersimpan).
* `RUN_PIPELINE = True`: notebook menjalankan ulang setiap tahap (full run sekitar 5-6 jam di RTX 3060 Laptop +
  Ryzen 9 6900HS; lihat README). Untuk full run, `python src/run_all.py` di terminal lebih disarankan
  (ada `--resume`, sanity check, dan log per tahap).
* `SMOKE = True` (atau variabel lingkungan `E1_SMOKE=1`): versi sangat kecil untuk cek bahwa kode berjalan
  (hasil ditulis ke `results_smoke/`, angkanya tidak bermakna). `E1_RESULTS_DIR` dapat menunjuk folder hasil lain,
  misalnya hasil yang diunduh dari arsip artefak.
""")

code(r"""
import json, subprocess, sys
from pathlib import Path
import pandas as pd
from IPython.display import Image, Markdown, display

ROOT = Path.cwd().resolve()
if not (ROOT / "src").exists():          # notebook dijalankan dari folder notebooks/
    ROOT = ROOT.parent
import os
RUN_PIPELINE = False
SMOKE = False
SMOKE = SMOKE or os.environ.get("E1_SMOKE", "0") == "1"   # override tanpa mengedit notebook
ARCHS = ["resnet18", "mobilenet_v2"]
QAT_SCHEMES = ["perchannel", "pertensor", "paper"]
SEED = 42
RES = Path(os.environ.get("E1_RESULTS_DIR", ROOT / ("results_smoke" if SMOKE else "results")))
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

Fuse Conv+BN(+ReLU) -> observer -> kalibrasi pada batch validasi -> `convert` ke INT8. Empat skema:
* `perchannel`: default x86 PyTorch (HistogramObserver aktivasi, bobot per-channel simetris);
* `pertensor`: satu scale/zero-point per tensor, rentang dari min/max, bobot affine, aktivasi 7-bit
  (`reduce_range=True`, default PyTorch di x86);
* `pertensor_hist`: HistogramObserver + bobot per-tensor (hanya granularitas bobot yang berbeda dari `perchannel`);
* `paper`: persis rentang paper: per-tensor affine, aktivasi uint8 penuh [0, 255] (tanpa `reduce_range`) dan bobot
  dibatasi ke [-127, 127] (Sec. 3.1 / Appendix B). Di CPU AVX2 tanpa VNNI, kernel fbgemm u8 x s8 dapat mengalami
  saturasi int16 (255 x 127 x 2 = 64770 > 32767); bagian 9 mengukur dampaknya.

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
        for s in QAT_SCHEMES:
            run("qat.py", "--arch", a, "--scheme", s)
rows = []
for a in ARCHS:
    for s in QAT_SCHEMES:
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
    if a.startswith("headline"):
        continue
    for s, layers in d["schemes"].items():
        for n, r in layers.items():
            rows.append({"arch": a, "scheme": s, "layer": n, "type": r["type"], "eq7_ok": r["eq7_expanded_equals_direct"],
                         "int_only_exact_%": 100 * r["intonly_vs_pytorch_exact_frac"], "max_lsb": r["intonly_vs_pytorch_max_lsb"],
                         "float_requant_exact_%": 100 * r["floatreq_vs_pytorch_exact_frac"], "M": r["M_example"],
                         "M0": r["M0_example"], "n": r["n_shift_example"]})
pd.DataFrame(rows)
""")

md(r"""
### 8b. Penjumlahan residual integer murni (ResNet-18 `add_relu`, MobileNetV2 `add`)

Kedua input dibawa ke skala bersama 2 max(S_a, S_b) dengan pengali fixed-point (input digeser kiri 20 bit seperti
referensi gemmlowp/TFLite), dijumlahkan dalam int32, lalu di-requantize ke skala/zero-point output dan di-clamp
(batas bawah Z_out bila ada ReLU yang difusikan). Input diambil dari model INT8 sungguhan. Kernel PyTorch sendiri
melakukan penjumlahan dalam float32, jadi referensi float32 juga ditampilkan.
""")
code(r"""
rows = []
for a, d in ia.items():
    if a.startswith("headline"):
        continue
    for s, ra in (d.get("residual_add") or {}).items():
        for n, r in ra.get("adds", {}).items():
            rows.append({"arch": a, "scheme": s, "add": n, "relu": r["fused_relu"], "M_a": r["M_a"], "M_b": r["M_b"],
                         "M_out": r["M_out"], "int_only_exact_%": 100 * r["intonly_vs_pytorch_exact_frac"],
                         "max_lsb": r["intonly_vs_pytorch_max_lsb"],
                         "float32_ref_exact_%": 100 * r["floatref_vs_pytorch_exact_frac"]})
display(pd.DataFrame(rows))
print("headline_add:", ia.get("headline_add"))
""")

md(r"""
## 9. Saturasi kernel INT8 (skema `paper` vs `pertensor`)

Untuk setiap Conv/Linear, output kernel PyTorch dibandingkan dengan referensi eksak (akumulasi tanpa saturasi,
requantization float yang sama dengan fbgemm) pada input yang identik. Selisih lebih dari 1 LSB tidak bisa berasal
dari pembulatan, jadi menjadi bukti kesalahan aritmetika di dalam kernel (saturasi int16 pada `vpmaddubsw`).
Akurasi end-to-end juga dihitung ulang dengan semua Conv/Linear diganti referensi eksak.
""")
code(r"""
if RUN_PIPELINE:
    for a in ARCHS:
        run("saturation_check.py", "--arch", a)
rows = []
for a in ARCHS:
    d = load(f"saturation_{a}.json")
    if not d: continue
    for s, r in d["schemes"].items():
        sm = r["summary"]
        rows.append({"arch": a, "scheme": s, "n_eval": d["n_eval"], "fp32": d["fp32_top1"],
                     "int8_pytorch": r["acc_int8_pytorch"], "int8_exact": r["acc_int8_exact_kernels"],
                     "gap_pp": r["acc_gap_pp"], "outputs_gt1lsb_%": 100 * sm["frac_outputs_gt1lsb"],
                     "layers_gt1lsb": f"{sm['n_layers_with_gt1lsb']}/{sm['n_layers']}", "max_lsb": sm["max_lsb"],
                     "worst_layer": sm["worst_layer"], "pair_overflow_est_%": 100 * (sm["pair_overflow_frac"] or 0)})
display(pd.DataFrame(rows))
show_fig("saturation.png", 1000)
""")

md(r"""
## 10. Sweep bit depth bobot x aktivasi (fake quantization PTQ)

Menguji klaim paper (Table 4.7/4.8): bobot lebih sensitif terhadap pengurangan bit daripada aktivasi, serta baris
7-bit vs 8-bit pada Table 4.3. Kalibrasi pada val[0:512], skor pada subset validasi yang terpisah (sama seperti
ablasi kalibrasi). Catatan: paper memakai QAT, sedangkan sweep ini PTQ, jadi yang dibandingkan hanya urutannya.
""")
code(r"""
if RUN_PIPELINE:
    for a in ARCHS:
        run("bitwidth_sweep.py", "--arch", a)
for a in ARCHS:
    d = load(f"bitwidth_{a}.json")
    if not d: continue
    display(Markdown(f"**{a}**: FP32 {d['fp32_top1']:.2f}% pada {d['eval_desc']}"))
    for g, grid in d["top1"].items():
        display(pd.DataFrame(grid, index=[f"W{b}" for b in d["bits"]], columns=[f"A{b}" for b in d["bits"]]).round(2))
    display(pd.DataFrame({"weights_only": d["weight_only_top1"][d["granularities"][0]],
                          "activations_only": d["act_only_top1"]}).T.round(2))
    print({k: v for k, v in d["headline"].items()})
    show_fig(f"bitwidth_{a}.png", 1000)
""")

md(r"""
## 11. Analisis ulang dari output tersimpan (tanpa menjalankan model)

Semua varian menyimpan logit uji (`results/logits/<arch>_<varian>.npy`, float16), prediksi per gambar
(`results/preds/`), parameter kuantisasi per layer (`results/qparams/<arch>_<varian>.json/.npz`), latensi per iterasi
(`results/latency_raw/`), serta `results/manifest.json` (sha256 setiap file) dan `results/sanity.json`.
Contoh di bawah menghitung ulang akurasi dan kesepakatan antar-varian langsung dari logit.
""")
code(r"""
import numpy as np
for a in ARCHS:
    lab_f = RES / "logits" / f"{a}_labels.npy"
    if not lab_f.exists(): continue
    y = np.load(lab_f)
    L = {f.stem[len(a) + 1:]: np.load(f).astype(np.float32) for f in sorted((RES / "logits").glob(f"{a}_*.npy"))
         if f.name != lab_f.name and "satcheck" not in f.stem and not f.stem.startswith(a + "_relu6")}
    L = {k: v for k, v in L.items() if len(v) == len(y)}
    ref = L.get("torch_fp32")
    rows = [{"variant": k, "top1_%": 100 * (v.argmax(1) == y).mean(),
             "agree_vs_fp32_%": 100 * (v.argmax(1) == ref.argmax(1)).mean() if ref is not None else None,
             "mean_|logit-fp32|": float(np.abs(v - ref).mean()) if ref is not None else None} for k, v in L.items()]
    display(Markdown(f"**{a}** ({len(y)} gambar uji)"))
    display(pd.DataFrame(rows).round(3))
qp = sorted((RES / "qparams").glob("*.json"))
print(len(qp), "file qparams, contoh:", [f.name for f in qp[:4]])
if qp:
    d = json.loads(qp[0].read_text(encoding="utf-8"))
    display(pd.DataFrame(d.get("layers", d.get("tensors", {}))).T.head(8))
san = load("sanity.json", {})
print("sanity summary:", san.get("summary"))
display(pd.DataFrame([r for r in san.get("checks", []) if r["status"] in ("WARN", "FAIL")]))
man = load("manifest.json", {})
print("manifest:", man.get("n_files"), "file;", man.get("totals"), "| git", man.get("git_commit"))
""")

md("## 12. Log error (bukti friction point)")
code(r"""
for f in sorted((RES / "errors").glob("*.txt")):
    txt = f.read_text(encoding="utf-8").splitlines()
    first = next((l for l in txt if "Error" in l or "returncode" in l), txt[min(4, len(txt) - 1)] if txt else "")
    print(f"{f.name}: {first[:200]}")
""")

md(r"""
## 13. Ringkasan

Isi ringkasan ini dari tabel di atas setelah full run (angka jangan diketik ulang dari ingatan; ambil dari
`results/summary_table.csv`, `results/ptq_*.json`, `results/qat_*.json`, `results/sensitivity_*.json`,
`results/saturation_*.json`, `results/bitwidth_*.json`, `results/stats.json`).
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python", "version": "3.12"}}
OUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, OUT)
print(f"wrote {OUT} ({len(cells)} cells)")
