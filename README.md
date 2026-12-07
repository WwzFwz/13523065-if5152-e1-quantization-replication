# E1 - Quantization & ONNX: small-scale replication of Jacob et al. (CVPR 2018)

**Track:** E1 "Quantization & ONNX" - IF5152 Computer Vision (ITB), final project.
**Mahasiswa:** Dzaky Aurelia Fawwaz (13523065).
**Paper:** B. Jacob, S. Kligys, B. Chen, M. Zhu, M. Tang, A. Howard, H. Adam, D. Kalenichenko,
*Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*, CVPR 2018
([arXiv:1712.05877](https://arxiv.org/abs/1712.05877)).

Ringkasan: ResNet-18 dan MobileNetV2 (versi *quantizable* torchvision, diadaptasi ke CIFAR-10 32x32) dilatih
FP32, lalu dikuantisasi ke INT8 dengan **PTQ** (post-training static quantization, PyTorch eager dan ONNX Runtime
`quantize_static`) dan **QAT** (quantization-aware training, PyTorch eager). Semua varian diekspor ke ONNX
(opset 17), diverifikasi terhadap PyTorch, dan di-benchmark di **CPU ONNX Runtime** (latensi, throughput, ukuran,
akurasi). Ablasi wajib (FP32 vs PTQ vs QAT, akurasi dan latensi CPU ORT) dilengkapi diagnosis layer yang sensitif
terhadap kuantisasi (SQNR, ablasi satu-layer-FP32, statistik rentang bobot per-channel) dan replikasi aritmetika
integer murni paper (Sec. 2) dengan NumPy.

> Status: kode sudah diuji end-to-end dengan `--smoke` (lihat `results_smoke/`). Angka di `results_smoke/`
> **tidak bermakna** (model dilatih 1 epoch pada 4 096 citra). Angka laporan berasal dari full run di `results/`.

---

## 1. Lingkungan yang dipakai (diverifikasi otomatis ke `results/env.json`)

| Komponen | Nilai |
|---|---|
| OS | Windows 11 (10.0.26300), PowerShell |
| CPU | AMD Ryzen 9 6900HS (Zen 3, 8 core / 16 thread, **AVX2, tanpa AVX-512/VNNI**) |
| GPU | NVIDIA GeForce RTX 3060 Laptop GPU (CUDA 12.4, cuDNN 9.1) - hanya untuk training FP32/QAT |
| Python | 3.12.4 |
| PyTorch / torchvision | 2.6.0+cu124 / 0.21.0+cu124 |
| Quantized engine PyTorch | `x86` (fbgemm/onednn); `qnnpack` dipilih otomatis di ARM |
| ONNX / ONNX Runtime | 1.22.0 / 1.27.0 (paket CPU: hanya `CPUExecutionProvider`, tidak ada CUDA/TensorRT EP) |
| numpy / pandas / matplotlib | 2.0.2 / 3.0.1 / 3.10.8 |

Catatan: `onnxscript` tidak terpasang, sehingga ekspor memakai exporter TorchScript (`torch.onnx.export(..., dynamo=False)`).
Tidak ada paket tambahan yang dipasang (tidak perlu `PYTHONPATH` khusus).

Instalasi di mesin lain:
```powershell
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu124
```

## 2. Reproduksi (PowerShell, dari folder proyek)

Semua skrip memakai `--seed 42` (default), split CIFAR-10 tetap 45k/5k/10k (train/val/test), dan mengunduh CIFAR-10
otomatis ke `./data` bila belum ada. Validasi dipakai untuk kalibrasi dan pemilihan model; test 10k hanya untuk angka akhir.

### 2.1 Smoke test (cek bahwa semua tahap berjalan; terukur 12,0 menit untuk kedua arsitektur)
```powershell
python src/run_all.py --smoke
```
Hasil ke `results_smoke/` dan `checkpoints_smoke/`.

### 2.2 Full run (satu perintah, kedua arsitektur)
```powershell
python src/run_all.py
python tools/fill_numbers.py          # isi report/numbers_filled.tex dari results/*.json
```
`run_all.py` menjalankan tahap-tahap di bawah ini untuk `resnet18` lalu `mobilenet_v2`, menyimpan log lengkap ke
`results/logs/` dan durasi tiap tahap ke `results/run_all_timing.json`, lalu membuat gambar dan `results/summary_table.csv`.

### 2.3 Perintah per tahap (setara dengan full run)
```powershell
foreach ($a in "resnet18", "mobilenet_v2") {
  python src/train_fp32.py     --arch $a --epochs 60                 # FP32 baseline (GPU, AMP)
  python src/ptq.py            --arch $a --calib-batches 16          # PTQ 3 skema + ablasi kalibrasi 1/4/16/64 batch
  python src/qat.py            --arch $a --scheme perchannel --epochs 10
  python src/qat.py            --arch $a --scheme pertensor  --epochs 10
  python src/export_onnx.py    --arch $a                             # ONNX + ORT quantize_static + verifikasi
  python src/benchmark.py      --arch $a --threads 1 4               # latensi/throughput/ukuran (+ konteks GPU)
  python src/sensitivity.py    --arch $a --schemes pertensor perchannel --subset 2000
  python src/intarith_check.py --arch $a                             # aritmetika integer murni (paper Sec. 2)
}
python src/make_figures.py                                           # + PDF copies to report/figures/ (non-smoke only)
python src/stats.py                                                  # Clopper-Pearson CIs + McNemar -> results/stats.json
python tools/build_notebook.py                                       # (re)generate notebooks/E1_quantization_replication.ipynb
```
Opsi umum semua skrip: `--seed`, `--device`, `--smoke`, `--num-workers` (default 2; 4 lebih cepat bila CPU longgar),
`--data-dir`, `--results-dir`, `--ckpt-dir`, `--train-subset/--val-subset/--test-subset`. Lihat `python src/<skrip>.py -h`.

### 2.3b Notebook dengan output tersimpan (wajib untuk pengumpulan)
Setelah full run selesai, eksekusi notebook dalam mode baca-hasil (`RUN_PIPELINE = False`, bawaan) agar semua tabel dan
gambar tersimpan di dalam `.ipynb` (beberapa detik, tidak melatih ulang):
```powershell
python -m nbconvert --to notebook --execute --inplace notebooks/E1_quantization_replication.ipynb
```

### 2.3c Bobot model (tidak di-commit)
`checkpoints/*.pth` dan `*.onnx` di-`.gitignore` (batas 100 MB GitHub). Setelah full run, unggah folder `checkpoints/`
ke Google Drive atau Hugging Face lalu isi tautannya di sini: **TODO: tautan bobot**.

### 2.4 Perkiraan durasi full run (RTX 3060 Laptop + Ryzen 9 6900HS)
Perkiraan dari pengukuran throughput (training GPU-only: ResNet-18 ~2 650 citra/s, MobileNetV2 ~2 780 citra/s dengan AMP;
DataLoader 2 worker ~7 300 citra/s) dan dari run diagnostik 3 epoch (QAT ResNet-18 ~60 s/epoch). Durasi sebenarnya
tercatat di `results/run_all_timing.json`.

| Tahap | ResNet-18 | MobileNetV2 |
|---|---|---|
| train_fp32 (60 epoch) | ~25-30 min | ~25-30 min |
| ptq (3 skema + ablasi) | ~4-6 min | ~4-6 min |
| qat (10 epoch) x 2 skema | ~25-30 min | ~30-40 min |
| export_onnx + verifikasi | ~5-8 min | ~5-8 min |
| benchmark (1 & 4 thread) | ~12-15 min | ~8-12 min |
| sensitivity (2 skema) | ~3 min | ~6-8 min |
| intarith_check | <1 min | <1 min |
| **Total** | | **~3-3,5 jam** |

Benchmark latensi sebaiknya dijalankan saat laptop terhubung ke charger, mode daya "Best performance", tanpa beban lain.

## 3. Pemetaan klaim paper -> skrip -> file hasil

| Klaim / bagian paper | Skrip | Output |
|---|---|---|
| Skema affine `r = S(q - Z)`, uint8, satu scale/zero-point per tensor (Sec. 2.1) | `models.py` (`pertensor`), `ptq.py` | `results/ptq_<arch>.json` |
| Inference integer-only: akumulasi int32, bias int32 (scale S1S2), M = 2^-n M0 fixed-point, fused ReLU sebagai clamp (Sec. 2.2-2.4, eq. 5-9) | `intarith_check.py` | `results/intarith_check.json` |
| Simulated quantization saat training, BN folding, pembekuan BN/rentang (Sec. 3, 3.2) | `qat.py` | `results/qat_<arch>_<scheme>.json/.csv` |
| QAT memperkecil gap akurasi vs float, terutama model efisien (MobileNet) (Sec. 4) | `ptq.py`, `qat.py`, `make_figures.py` | `summary_table.csv`, `figures/accuracy_vs_latency.png` |
| INT8 lebih cepat dan ~4x lebih kecil di CPU (Sec. 4, latensi di ARM) | `export_onnx.py`, `benchmark.py` | `benchmark.json/.csv`, `figures/speedup.png`, `figures/model_size.png` |
| ReLU6 vs ReLU (rentang aktivasi terbatas) | `--act relu6` (opsional, MobileNetV2) | sama, dengan tag `mobilenet_v2_relu6` |
| Layer sensitif: depthwise conv di bawah per-tensor (motivasi per-channel pada praktik modern) | `sensitivity.py` | `sensitivity_<arch>.json/.csv`, `weight_stats_<arch>.csv`, `figures/sensitivity_<arch>.png` |
| Friction: backend x86 (fbgemm) vs ARM (qnnpack); `reduce_range` di AVX2 tanpa VNNI | `common.set_quant_engine`, `export_onnx.py` (`ptq_ort_perchannel_rr`) | `env.json`, `onnx_verification.json` |
| Ringkasan semua varian (akurasi + latensi, tanpa label bertumpuk) | `make_figures.py` | `figures/variant_overview.png`, `summary_table.csv` |
| Friction: INT8 tidak lebih cepat di GPU tanpa TensorRT | `benchmark.py` (FP32 vs FP16 CUDA, probe INT8-CUDA) | `benchmark.json: <arch>/gpu_context`, `errors/<arch>_cuda_int8_probe.txt` |
| Ekspor QAT ke ONNX (QuantizeLinear/DequantizeLinear) | `export_onnx.py` | `onnx_verification.json`, `errors/<arch>_qat_fq_raw_*_export.txt` |

Catatan penting: paper **tidak** memiliki eksperimen PTQ; PTQ di sini adalah baseline pembanding. Skema paper adalah
uint8 asimetris dengan satu scale per tensor; skema `pertensor` adalah yang paling dekat (bobot qint8 affine per-tensor,
karena kernel x86 PyTorch membutuhkan bobot int8), sedangkan `perchannel` adalah default PyTorch modern.

## 4. Varian yang diukur

| Nama | Isi |
|---|---|
| `fp32` / `torch_fp32` | model FP32 di ONNX Runtime / PyTorch eager CPU |
| `ptq_ort_perchannel`, `ptq_ort_pertensor` | ORT `quantize_static`, format QDQ, aktivasi QUInt8 (asimetris), bobot QInt8 (simetris, default ORT), kalibrasi MinMax 512 citra val |
| `ptq_ort_perchannel_rr` | sama + `reduce_range=True` (diagnosis saturasi U8S8 `vpmaddubsw` di AVX2) |
| `ptq_torch_<s>` / `torch_ptq_<s>` | PTQ eager PyTorch (fbgemm), diekspor ke ONNX QDQ / dijalankan native |
| `qat_torch_<s>` / `torch_qat_<s>` | QAT PyTorch setelah `convert()`, diekspor ke ONNX QDQ / native |
| `qat_fakequant_<s>` | graf fake-quant QAT (Q/DQ + Conv float): menunjukkan bahwa Q/DQ di graf belum tentu = eksekusi INT8 |
| `qat_ort_static_<s>` | *fallback/kontrol*: ORT `quantize_static` pada bobot float hasil QAT (rentang QAT dibuang) |

Ekspor naif model QAT hasil `prepare_qat` selalu dicoba dan gagal (`aten::fused_moving_avg_obs_fake_quant` tidak
didukung exporter); pesan error persisnya disimpan di `results/errors/`.

## 5. Struktur repositori

```
README.md  requirements.txt  .gitignore
src/        common.py data.py models.py onnx_utils.py train_fp32.py ptq.py qat.py export_onnx.py
            benchmark.py sensitivity.py intarith_check.py make_figures.py run_all.py
tools/      build_notebook.py (membuat notebook), fill_numbers.py (mengisi angka laporan)
notebooks/  E1_quantization_replication.ipynb (front-end: menjalankan src/ via subprocess dan menampilkan hasil)
docs/       RESULTS_SCHEMA.md (semua file/kunci hasil), AI_AUDIT_LOG.md (audit penggunaan AI)
results/        hasil full run: *.json, *.csv, figures/, errors/, logs/   (dibuat oleh full run)
results_smoke/  hasil smoke run (format sama, angka tidak bermakna)
data/, checkpoints/, checkpoints_smoke/   (di-.gitignore: dataset, *.pth, *.onnx)
```
Penjelasan lengkap setiap file hasil dan kunci JSON-nya: `docs/RESULTS_SCHEMA.md`.

## 6. Catatan kejujuran pengukuran

* Latensi diukur dengan `time.perf_counter()` di sekitar satu panggilan `sess.run` / `model(x)`, warm-up 20, 200 run
  (batch 1) dan 50 run (batch 32); dilaporkan median dan p90. Thread dikunci (`intra_op_num_threads`,
  `torch.set_num_threads`). Laptop memakai turbo boost dinamis, jadi variasi antar-run beberapa persen normal.
* Akurasi ONNX dihitung di seluruh test set 10k; akurasi PyTorch INT8 juga di test set (CPU).
* Training GPU memakai cuDNN deterministik dan `torch.use_deterministic_algorithms(warn_only=True)`; reproduksi
  bit-exact hanya dijamin pada GPU/driver yang sama.
* PyTorch INT8 kernel hanya untuk CPU: memindahkan model terkuantisasi ke CUDA membuat proses *crash*
  (access violation `0xC0000005`), sehingga percobaan itu dijalankan di proses anak.
