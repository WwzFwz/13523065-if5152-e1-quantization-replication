# E1 - Quantization & ONNX: small-scale replication of Jacob et al. (CVPR 2018)

**Track:** E1 "Quantization & ONNX" - IF5152 Computer Vision (ITB), final project.  
**Mahasiswa:** Dzaky Aurelia Fawwaz (13523065).  
**Repositori:** https://github.com/WwzFwz/13523065-if5152-e1-quantization-replication  
**Laporan:** [`13523065_IF5152_Laporan_Kuantisasi_E1.pdf`](13523065_IF5152_Laporan_Kuantisasi_E1.pdf) (sumber LaTeX di `report/main.tex`);
versi Inggris [`13523065_IF5152_Report_Quantization_E1_EN.pdf`](13523065_IF5152_Report_Quantization_E1_EN.pdf)
(`report/main_en.tex`, README Inggris: [`README_EN.md`](README_EN.md))  
**Paper:** B. Jacob, S. Kligys, B. Chen, M. Zhu, M. Tang, A. Howard, H. Adam, D. Kalenichenko,
*Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*, CVPR 2018
([arXiv:1712.05877](https://arxiv.org/abs/1712.05877)).

Ringkasan: ResNet-18 dan MobileNetV2 (versi *quantizable* torchvision, diadaptasi ke CIFAR-10 32x32) dilatih
FP32, lalu dikuantisasi ke INT8 dengan **PTQ** (post-training static quantization, PyTorch eager dan ONNX Runtime
`quantize_static`) dan **QAT** (quantization-aware training, PyTorch eager). Semua varian diekspor ke ONNX
(opset 17), diverifikasi terhadap PyTorch, dan di-benchmark di **CPU ONNX Runtime** (latensi, throughput, ukuran,
akurasi). Ablasi wajib (FP32 vs PTQ vs QAT, akurasi dan latensi CPU ORT) dilengkapi diagnosis layer yang sensitif
terhadap kuantisasi (SQNR, ablasi satu-layer-FP32, statistik rentang bobot per-channel), replikasi aritmetika
integer murni paper (Sec. 2: conv, linear, dan penjumlahan residual) dengan NumPy, skema `paper` dengan rentang
persis paper (aktivasi uint8 penuh, bobot [-127, 127]) beserta pengukuran saturasi kernel INT8 di CPU AVX2, dan
sweep bit depth bobot x aktivasi (4-8 bit) untuk menguji Table 4.7/4.8 paper.

> Status: full run selesai pada 8 Desember 2026. Semua angka laporan berasal dari `results/`. Folder
> `results_smoke/` hanya berisi uji cepat (1 epoch, 4 096 citra) untuk mengecek bahwa kode berjalan, dan angkanya
> **tidak bermakna**.

## Mulai cepat

Semua perintah dijalankan di PowerShell dari folder root repositori ini.

```powershell
# 0. Pasang dependensi (versi terkunci)
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu124

# A. Cek cepat dari hasil tersimpan (beberapa menit, tanpa GPU, tanpa melatih model)
python src/make_figures.py --results-dir results
python src/stats.py --results-dir results
python tools/fill_numbers.py --results-dir results
python -m nbconvert --to notebook --execute --inplace notebooks/E1_quantization_replication.ipynb

# B. Reproduksi penuh dari nol (sekitar 2,7 jam di RTX 3060 Laptop + Ryzen 9 6900HS)
python src/run_all.py --stages train_fp32 --stop-on-fail
python src/run_all.py --resume --stop-on-fail
python tools/fill_numbers.py

# C. Uji cepat bahwa semua tahap berjalan (beberapa menit; hasil ke results_smoke/)
python src/run_all.py --smoke
```

CIFAR-10 diunduh otomatis ke `data/`, dan semua seed bernilai 42. Bobot model terlatih dan file ONNX tidak disimpan di
repositori, tetapi tersedia di arsip artefak ([Google Drive](https://drive.google.com/file/d/1s_ECOix-xo4xwPOIp2_a8qMtOYOJDy2S/view?usp=sharing),
lihat bagian 2.3c). Ekstrak arsip itu di root repositori bila ingin menjalankan ulang benchmark atau ekspor tanpa
melatih ulang. Rincian setiap tahap ada di bagian 2, dan isi setiap folder dan file ada di bagian 5.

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

### 2.1 Smoke test (cek bahwa semua tahap berjalan; durasi terukur ada di `results_smoke/run_all_timing.json`)
```powershell
python src/run_all.py --smoke
python src/run_all.py --smoke --resume     # semua tahap harus ditandai SKIPPED (uji --resume)
# uji alur bertahap: FP32 dilatih ulang, lalu --resume menjalankan ulang semua tahap hilir arsitektur itu saja
python src/run_all.py --smoke --archs resnet18 --stages train_fp32 --stop-on-fail
python src/run_all.py --smoke --resume --stop-on-fail
```
Hasil ke `results_smoke/` dan `checkpoints_smoke/`. Durasi smoke tidak representatif untuk full run (subset kecil).

### 2.2 Full run: alur bertahap yang disarankan
```powershell
# (1) FP32 saja (~1 jam), lalu periksa results/sanity.json dan results/train_fp32_<arch>.json
python src/run_all.py --stages train_fp32 --stop-on-fail
# (2) sisanya; tahap FP32 dilewati karena hasil dan konfigurasinya cocok
python src/run_all.py --resume --stop-on-fail
# (3) angka laporan (ke report/numbers_filled.tex) dan arsip artefak
python tools/fill_numbers.py
python tools/pack_artifacts.py
```
`run_all.py` menjalankan tahap-tahap di bawah ini untuk `resnet18` lalu `mobilenet_v2`, menyimpan log lengkap ke
`results/logs/` dan durasi tiap tahap ke `results/run_all_timing.json`, lalu membuat gambar, `results/summary_table.csv`,
`results/stats.json`, `results/sanity.json`, dan `results/manifest.json`.

* **Sanity check** (`src/sanity_check.py`) berjalan otomatis setelah setiap tahap dan mencetak baris
  `!!! SANITY WARN/FAIL ...` (tidak pernah lolos diam-diam): FP32 test top-1 masuk akal (ResNet-18 >= 90 %,
  MobileNetV2 >= 88 %), loss turun dan tidak NaN, penurunan INT8 > 5 pp ("investigate") atau > 20 pp ("likely bug",
  kecuali diagnosis saturasi yang sudah diketahui dan diberi label), kesepakatan ONNX vs PyTorch >= 99 % (FAIL < 95 %),
  ukuran ONNX INT8 sekitar 1/4 FP32, statistik latensi konsisten, intarith >= 99 % identik, sweep bit 8/8 dekat PTQ,
  semua file/kunci hasil ada, dan semua placeholder laporan bisa diisi (dry run `fill_numbers` ke file sementara).
  Bisa juga dijalankan sendiri: `python src/sanity_check.py --results-dir results`.
* `--stop-on-fail` menghentikan seluruh run setelah tahap yang crash atau gagal cek keras (NaN, file hilang,
  kesepakatan < 95 %). `--stages` memilih sebagian tahap (nama: `train`/`train_fp32`, `ptq`, `qat`, `export`, `bench`,
  `sens`, `intarith`, `sat`, `bitwidth`).
* `--resume` melewati tahap bila JSON hasilnya sudah ada **dan** provenance di dalamnya cocok (argumen tahap yang sama
  dan hash kode yang sama: skrip tahap + modul `src/` yang di-import). Tahap juga dijalankan ulang bila tahap hulunya
  dijalankan ulang pada pemanggilan ini atau punya hasil tersimpan yang lebih baru (misalnya FP32 dilatih ulang
  dengan `--stages train_fp32`). Training FP32/QAT yang terputus dilanjutkan dari `checkpoints/<arch>_*_last.pth` (model,
  optimizer, scheduler, scaler, epoch, RNG, generator DataLoader). Hasil resume setara secara statistik, tetapi tidak
  bit-identik dengan run tanpa putus bila `--num-workers > 0` (worker augmentasi dibuat ulang); dengan
  `--num-workers 0` hasilnya identik (diuji). `--resume-ignore-code` hanya membandingkan argumen. Checkpoint
  `*_last.pth` QAT tidak pernah dilanjutkan bila tahap hulunya berubah: `run_all` tidak meneruskan `--resume` dalam
  kasus itu, dan `qat.py` sendiri menolak `*_last.pth` yang sha256 checkpoint FP32-nya berbeda (pesan `WARN`, mulai
  dari epoch 1).

### 2.3 Perintah per tahap (setara dengan full run)
```powershell
foreach ($a in "resnet18", "mobilenet_v2") {
  python src/train_fp32.py       --arch $a --epochs 60               # FP32 baseline (GPU, AMP); --resume tersedia
  python src/ptq.py              --arch $a --calib-batches 16        # PTQ 4 skema + ablasi kalibrasi 1/4/16/64 batch
  python src/qat.py              --arch $a --scheme perchannel --epochs 10
  python src/qat.py              --arch $a --scheme pertensor  --epochs 10
  python src/qat.py              --arch $a --scheme paper      --epochs 10
  python src/export_onnx.py      --arch $a                           # ONNX + ORT quantize_static + verifikasi
  python src/benchmark.py        --arch $a --threads 1 4             # latensi/throughput/ukuran (+ konteks GPU)
  python src/sensitivity.py      --arch $a --subset 2000             # skema pertensor, perchannel, paper
  python src/intarith_check.py   --arch $a                           # integer murni: conv, linear, residual add
  python src/saturation_check.py --arch $a --n-images 2000           # saturasi kernel: paper vs pertensor
  python src/bitwidth_sweep.py   --arch $a                           # W x A = {4..8} x {4..8} bit, fake-quant PTQ
  python src/sanity_check.py     --arch $a                           # cek kewajaran semua hasil arsitektur ini
}
python src/make_figures.py                                           # + PDF copies to report/figures/ (non-smoke only)
python src/stats.py                                                  # Clopper-Pearson CIs + McNemar -> results/stats.json
python src/manifest.py                                               # sha256 semua checkpoint/ONNX/hasil -> results/manifest.json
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

### 2.3c Bobot model dan arsip artefak (tidak di-commit)
`checkpoints/*.pth`, `*.onnx`, dan `dist/` di-`.gitignore` (batas 100 MB GitHub). Setelah full run:
```powershell
python tools/pack_artifacts.py                 # dist/E1_artifacts_<YYYYMMDD>.zip = checkpoints/ + results/ (+ manifest)
python tools/pack_artifacts.py --results-only  # arsip kecil: hanya results/ (cukup untuk laporan dan notebook)
```
Skrip mencetak sha256 arsip (juga ditulis ke `dist/<zip>.sha256`). Unggah zip secara manual ke Google Drive atau
Hugging Face (skrip tidak mengunggah apa pun), lalu isi tabel ini:

| Arsip | Ukuran | sha256 | Tautan |
|---|---|---|---|
| `E1_artifacts_20261208.zip` | 554,0 MB | `145ff351572e76eaeceda80af818a67b2b69b9c9cc1f3a863b5e51fd07f32291` | [Google Drive](https://drive.google.com/file/d/1s_ECOix-xo4xwPOIp2_a8qMtOYOJDy2S/view?usp=sharing) |

Checkpoint resumable `*_last.pth` (berisi state optimizer) tidak ikut kecuali `--include-last`. Setelah diunduh,
ekstrak di folder proyek (path di dalam zip relatif terhadap root proyek) dan cek dengan `results/manifest.json`.

### 2.3d Analisis ulang dari output tersimpan (tanpa menjalankan model)
Setiap angka dan gambar bisa dibuat ulang dari `results/` saja, tanpa checkpoint dan tanpa GPU:
```powershell
python src/make_figures.py --results-dir results      # semua gambar + summary_table.csv
python src/stats.py --results-dir results             # CI + McNemar dari results/preds/
python src/sanity_check.py --results-dir results --results-only   # cek kewajaran; checkpoint yang tidak ada -> SKIP
python tools/fill_numbers.py --results-dir results    # angka laporan
$env:E1_RESULTS_DIR = "results"; python -m nbconvert --to notebook --execute notebooks/E1_quantization_replication.ipynb --output-dir $env:TEMP
```
(Diverifikasi pada `results_smoke/` dengan `checkpoints_smoke/` sengaja di-rename: semua gambar, `stats.py`, `fill_numbers.py` dan notebook (35 sel, 0 error) jalan; `sanity_check.py --results-only` 0 FAIL.) Bahan mentah yang tersimpan:
logit uji float16 setiap varian (`results/logits/<arch>_<varian>.npy`, label di `<arch>_labels.npy`), prediksi per
gambar (`results/preds/`), parameter kuantisasi per layer setiap model INT8 (`results/qparams/<arch>_<varian>.json`
ringkas + `.npz` array lengkap: scale, zero-point, rentang observer, dtype, qscheme), latensi per iterasi
(`results/latency_raw/`), CSV per layer (sensitivitas, saturasi, sweep bit), dan provenance (perintah, argumen, hash
kode, commit git) di setiap JSON hasil. Contoh analisis ada di bagian 11 notebook.

### 2.4 Perkiraan durasi full run (RTX 3060 Laptop + Ryzen 9 6900HS)
Perkiraan dari pengukuran throughput (training GPU-only: ResNet-18 ~2 650 citra/s, MobileNetV2 ~2 780 citra/s dengan AMP;
DataLoader 2 worker ~7 300 citra/s), dari run diagnostik 3 epoch (QAT ResNet-18 ~60 s/epoch), dan dari rasio durasi
tahap pada smoke run. Durasi sebenarnya tercatat di `results/run_all_timing.json`.

| Tahap | ResNet-18 | MobileNetV2 |
|---|---|---|
| train_fp32 (60 epoch) | ~25-30 min | ~25-30 min |
| ptq (4 skema + ablasi 3 skema) | ~5-8 min | ~5-8 min |
| qat (10 epoch) x 3 skema | ~40-45 min | ~45-60 min |
| export_onnx + verifikasi | ~6-10 min | ~6-10 min |
| benchmark (1 & 4 thread) | ~15-20 min | ~10-15 min |
| sensitivity (3 skema) | ~4-5 min | ~9-12 min |
| intarith_check | ~1 min | ~1 min |
| saturation_check (2 skema, 2 000 citra) | ~4-6 min | ~3-5 min |
| bitwidth_sweep (65 konfigurasi, GPU) | ~2-4 min | ~2-4 min |
| sanity check + gambar + stats + manifest | ~3 min total | |
| **Total (perkiraan awal)** | | **~4,5-5,5 jam** |

**Terukur pada full run 8 Desember 2026** (`results/run_all_timing.json`): ResNet-18 78,3 menit, MobileNetV2
84,6 menit, total sekitar 2,7 jam.

Benchmark latensi sebaiknya dijalankan tanpa beban lain di mesin.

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
| Skema persis paper: aktivasi uint8 penuh, bobot [-127, 127] (Sec. 3.1, Appendix B) | `models.py` (`paper`), `ptq.py`, `qat.py` | `ptq_<arch>.json: schemes/paper`, `qat_<arch>_paper.json` |
| Batasan instruksi SIMD (Appendix B) di CPU modern: saturasi int16 `vpmaddubsw` tanpa `reduce_range` | `saturation_check.py` | `saturation_<arch>.json/.csv`, `figures/saturation.png` |
| Penjumlahan integer murni (residual add) dengan pengali fixed-point | `intarith_check.py` | `intarith_check.json: <arch>/residual_add`, `headline_add` |
| Bobot lebih sensitif terhadap bit depth daripada aktivasi; 7 vs 8 bit (Table 4.3, 4.7, 4.8) | `bitwidth_sweep.py` | `bitwidth_<arch>.json/.csv`, `figures/bitwidth_<arch>.png` |
| Friction: INT8 tidak lebih cepat di GPU tanpa TensorRT | `benchmark.py` (FP32 vs FP16 CUDA, probe INT8-CUDA) | `benchmark.json: <arch>/gpu_context`, `errors/<arch>_cuda_int8_probe.txt` |
| Ekspor QAT ke ONNX (QuantizeLinear/DequantizeLinear) | `export_onnx.py` | `onnx_verification.json`, `errors/<arch>_qat_fq_raw_*_export.txt` |

Catatan penting: paper **tidak** memiliki eksperimen PTQ; PTQ di sini adalah baseline pembanding. Skema paper adalah
uint8 asimetris dengan satu scale per tensor dan bobot dibatasi ke [-127, 127]; skema `paper` mereproduksinya
(bobot qint8 affine per-tensor [-127, 127], setara uint8 [1, 255]; aktivasi quint8 [0, 255] tanpa `reduce_range`).
Skema `pertensor` sama tetapi memakai `reduce_range` (aktivasi 7-bit) seperti default PyTorch di x86, sehingga
perbandingan `pertensor` vs `paper` mengisolasi efek saturasi kernel. `perchannel` adalah default PyTorch modern.

## 4. Varian yang diukur

| Nama | Isi |
|---|---|
| `fp32` / `torch_fp32` | model FP32 di ONNX Runtime / PyTorch eager CPU |
| `ptq_ort_perchannel`, `ptq_ort_pertensor` | ORT `quantize_static`, format QDQ, aktivasi QUInt8 (asimetris), bobot QInt8 (simetris, default ORT), kalibrasi MinMax 512 citra val |
| `ptq_ort_perchannel_rr` | sama + `reduce_range=True` (diagnosis saturasi U8S8 `vpmaddubsw` di AVX2) |
| `ptq_torch_<s>` / `torch_ptq_<s>` | PTQ eager PyTorch (fbgemm), diekspor ke ONNX QDQ / dijalankan native; `<s>` = `perchannel`, `pertensor`, `paper` (ONNX/benchmark), plus `pertensor_hist` (hanya `ptq_<arch>.json`) |
| `qat_torch_<s>` / `torch_qat_<s>` | QAT PyTorch setelah `convert()`, diekspor ke ONNX QDQ / native; `<s>` = `perchannel`, `pertensor`, `paper` |
| `qat_fakequant_<s>` | graf fake-quant QAT (Q/DQ + Conv float): menunjukkan bahwa Q/DQ di graf belum tentu = eksekusi INT8 (hanya `perchannel`, `pertensor`) |
| `qat_ort_static_<s>` | *fallback/kontrol*: ORT `quantize_static` pada bobot float hasil QAT (rentang QAT dibuang; hanya `perchannel`, `pertensor`) |
| `satcheck_<s>_exact` (hanya `saturation_<arch>.json`, `logits/`) | model PTQ `<s>` dengan semua Conv/Linear diganti referensi eksak tanpa saturasi (2 000 citra uji pertama) |

Skema kuantisasi (`models.py`):

| Skema | Aktivasi | Bobot | Dipakai di |
|---|---|---|---|
| `perchannel` | HistogramObserver, quint8, `reduce_range` (7-bit) | per-channel simetris qint8 | PTQ, QAT, ONNX, benchmark |
| `pertensor` | MinMax, quint8, `reduce_range` (7-bit) | per-tensor affine qint8 [-128, 127] | PTQ, QAT, ONNX, benchmark |
| `pertensor_hist` | HistogramObserver, quint8, `reduce_range` | per-tensor affine qint8 | PTQ saja |
| `paper` | MinMax, quint8 penuh [0, 255] | per-tensor affine qint8 [-127, 127] | PTQ, QAT, ONNX, benchmark, saturasi |

Ekspor naif model QAT hasil `prepare_qat` selalu dicoba dan gagal (`aten::fused_moving_avg_obs_fake_quant` tidak
didukung exporter); pesan error persisnya disimpan di `results/errors/`.

## 5. Struktur repositori

```
.
├── 13523065_IF5152_Laporan_Kuantisasi_E1.pdf   laporan akhir (salinan report/main.pdf)
├── README.md            dokumen ini: lingkungan, cara menjalankan, struktur
├── requirements.txt     versi paket yang dipakai
├── .gitignore           mengecualikan data/, checkpoints, *.onnx, *.zip, dist/, file build LaTeX
├── src/                 pipeline eksperimen (satu skrip per tahap)
├── tools/               utilitas: isi angka laporan, bangun notebook, kemas artefak
├── notebooks/           notebook dengan output tersimpan
├── results/             semua hasil full run (JSON, CSV, gambar, log, data mentah)
├── results_smoke/       hasil uji cepat --smoke (format sama, angka tidak bermakna)
├── docs/                catatan makalah, target angka makalah, skema hasil, audit AI
└── report/              sumber LaTeX laporan, gambar, pra-registrasi, review
```

Folder `data/`, `checkpoints/`, `checkpoints_smoke/`, dan `dist/` dibuat saat dijalankan dan tidak di-commit.

### 5.1 `src/`: pipeline eksperimen

| File | Isi |
|---|---|
| `run_all.py` | Menjalankan semua tahap di bawah untuk kedua arsitektur, termasuk `--stages`, `--resume`, `--smoke`, dan `--stop-on-fail`. Log disimpan ke `results/logs/`, durasi ke `results/run_all_timing.json`. |
| `common.py` | Fungsi bersama: path, seed, argumen CLI, baca/tulis JSON, pencatatan lingkungan dan provenance (argumen, hash kode, commit). |
| `data.py` | CIFAR-10: unduh otomatis, split tetap 45k/5k train/val dengan seed 42, test 10k, DataLoader, dan tensor evaluasi. |
| `models.py` | ResNet-18 dan MobileNetV2 *quantizable* torchvision yang diadaptasi ke 32×32, fusi Conv-BN-ReLU, dan konfigurasi skema kuantisasi `perchannel`, `pertensor`, `pertensor_hist`, `paper`. |
| `train_fp32.py` | Tahap 1: melatih baseline FP32 (GPU, AMP, 60 epoch), bisa dilanjutkan dengan `--resume`. |
| `ptq.py` | Tahap 2: PTQ statis PyTorch untuk semua skema, plus ablasi jumlah batch kalibrasi (1/4/16/64). |
| `qat.py` | Tahap 3: QAT dari checkpoint FP32 (10 epoch, BN dibekukan setelah epoch 4, observer setelah epoch 6). |
| `export_onnx.py` | Tahap 4: ekspor semua varian ke ONNX (opset 17), PTQ ORT `quantize_static`, verifikasi terhadap PyTorch (selisih logit, kecocokan top-1, histogram operator). |
| `onnx_utils.py` | Fungsi bantu ONNX/ORT: membuat sesi, menghitung operator, evaluasi akurasi. |
| `benchmark.py` | Tahap 5: latensi (median, p90, bootstrap CI), throughput, ukuran, dan akurasi semua varian di CPU, ditambah konteks GPU. |
| `sensitivity.py` | Tahap 6: lapisan yang sensitif terhadap kuantisasi (SQNR, satu lapisan dikembalikan ke FP32, rentang bobot per kanal). |
| `intarith_check.py` | Tahap 7: aritmetika integer murni makalah (Pers. 1–11) dalam NumPy untuk conv, linear, dan penjumlahan residual, dibandingkan bit demi bit dengan kernel INT8 PyTorch. |
| `saturation_check.py` | Tahap 8: apakah kernel INT8 CPU mengalami saturasi int16? Output PyTorch dibandingkan dengan referensi eksak tanpa saturasi. |
| `bitwidth_sweep.py` | Tahap 9: sweep lebar bit bobot × aktivasi (4–8 bit) dengan fake-quant, untuk Tabel 4.7/4.8 makalah. |
| `qparams.py` | Menyimpan scale, zero-point, dan rentang setiap model INT8 ke `results/qparams/`. |
| `make_figures.py` | Membuat semua gambar dan `summary_table.csv` hanya dari `results/`, lalu menyalin PDF ke `report/figures/`. |
| `stats.py` | Uji statistik dari prediksi per citra: Clopper-Pearson CI dan uji McNemar, ke `results/stats.json`. |
| `sanity_check.py` | Cek kewajaran setiap tahap (akurasi, NaN, kecocokan ONNX, ukuran, file hilang), ke `results/sanity.json`. |
| `manifest.py` | sha256 dan ukuran semua checkpoint, ONNX, dan file hasil, ke `results/manifest.json`. |
| `count_macs.py` | Jumlah MAC per citra (model CIFAR vs ImageNet) untuk estimasi biaya, ke `results/macs.json`. Tidak dijalankan oleh `run_all.py`. |

### 5.2 `tools/`

| File | Isi |
|---|---|
| `fill_numbers.py` | Membaca `report/placeholders.json` dan `results/*.json`, lalu menulis `report/numbers_filled.tex` sehingga semua angka laporan berasal langsung dari hasil. `--lang en` menulis `report/numbers_filled_en.tex` (titik desimal) untuk laporan Inggris. |
| `make_figures_en.py` | Menjalankan fungsi gambar laporan dari `src/make_figures.py` dengan label Inggris ke `report/figures_en/` (tanpa mengubah `src/`). |
| `build_notebook.py` | Membuat ulang `notebooks/E1_quantization_replication.ipynb` (tidak mengeksekusinya). |
| `pack_artifacts.py` | Mengemas `checkpoints/` dan `results/` ke `dist/E1_artifacts_<tanggal>.zip`, beserta sha256-nya. |

### 5.3 `notebooks/`

`E1_quantization_replication.ipynb` adalah notebook dengan output tersimpan. Secara bawaan (`RUN_PIPELINE = False`) notebook
hanya membaca `results/` dan menampilkan tabel, gambar, dan analisis. Dengan `RUN_PIPELINE = True`, notebook menjalankan
pipeline `src/` dari awal.

### 5.4 `results/`: hasil full run

| File / folder | Isi |
|---|---|
| `env.json` | Lingkungan: OS, CPU, GPU, versi paket, engine kuantisasi. |
| `train_fp32_<arch>.json/.csv` | Hasil dan kurva latih FP32 per epoch. |
| `ptq_<arch>.json` | Akurasi PTQ semua skema. |
| `ablation_calibration_<arch>.json` | Ablasi jumlah batch kalibrasi (dinilai di set validasi). |
| `qat_<arch>_<skema>.json/.csv` | Hasil dan kurva QAT per skema. |
| `onnx_verification.json` | Verifikasi ekspor ONNX: selisih logit, kecocokan top-1, histogram operator, dan apakah kernel INT8 benar-benar jalan. |
| `benchmark.json/.csv` | Latensi, throughput, ukuran, dan akurasi semua varian di ORT dan PyTorch CPU. |
| `summary_table.csv` | Tabel ringkasan semua varian (sumber tabel ablasi laporan). |
| `sensitivity_<arch>.json`, `sensitivity_<arch>_<skema>.csv`, `weight_stats_<arch>.csv` | Analisis lapisan sensitif dan statistik bobot per lapisan. |
| `intarith_check.json` | Uji aritmetika integer murni per lapisan dan penjumlahan residual. |
| `saturation_<arch>.json/.csv` | Cek saturasi per lapisan dan akurasi dengan kernel eksak. |
| `bitwidth_<arch>.json/.csv` | Akurasi sweep lebar bit bobot × aktivasi. |
| `stats.json` | Interval kepercayaan dan uji McNemar antarvarian. |
| `macs.json` | Jumlah MAC per citra. |
| `sanity.json` | Hasil cek kewajaran (PASS/WARN/FAIL beserta penjelasannya). |
| `manifest.json` | sha256 semua file dan provenance setiap tahap. |
| `run_all_timing.json` | Durasi terukur setiap tahap. |
| `figures/` | Semua gambar (PNG dan PDF). |
| `logs/` | Log lengkap setiap tahap. |
| `errors/` | Pesan galat yang sengaja dicatat (misalnya ekspor QAT langsung yang gagal, probe INT8 di CUDA). |
| `preds/` | Prediksi per citra uji setiap varian (bahan uji McNemar). |
| `logits/` | Logit uji float16 setiap varian. |
| `qparams/` | Parameter kuantisasi per lapisan setiap model INT8 (`.json` ringkas, `.npz` lengkap). |
| `latency_raw/` | Waktu setiap iterasi benchmark (bahan median, p90, dan bootstrap). |

Penjelasan lengkap setiap kunci JSON ada di `docs/RESULTS_SCHEMA.md`.

### 5.5 `docs/`

| File | Isi |
|---|---|
| `PAPER_NOTES_E1.md` | Catatan membaca makalah: klaim, setup, dan detail yang tidak dilaporkan. |
| `paper_targets.json` | Semua angka Tabel 4.1–4.8 makalah (dicocokkan dengan PDF arXiv v1). |
| `RESULTS_SCHEMA.md` | Skema setiap file hasil dan kuncinya. |
| `AI_AUDIT_LOG.md` | Audit penggunaan AI: apa yang dibantu, bug yang ditemukan, dan cara memeriksanya. |

### 5.6 `report/`

| File / folder | Isi |
|---|---|
| `main.tex`, `main.pdf` | Sumber LaTeX dan hasil compile laporan. |
| `main_en.tex`, `main_en.pdf`, `numbers_filled_en.tex`, `references_en.bib`, `figures_en/` | Versi bahasa Inggris laporan beserta makro angka, daftar pustaka, dan gambarnya. |
| `numbers.tex`, `numbers_filled.tex` | Makro angka: versi placeholder dan versi terisi dari `tools/fill_numbers.py`. |
| `placeholders.json`, `PLACEHOLDERS.md` | Peta setiap makro angka ke file dan kunci sumbernya. |
| `references.bib` | Daftar pustaka. |
| `figures/` | Gambar PDF yang dipakai laporan (disalin oleh `make_figures.py`). |
| `PREREG_2026-12-07.md` | Pra-registrasi hipotesis H1–H4 dan kriterianya sebelum full run, beserta perubahannya yang bertanggal. |
| `reviews/` | Review isi, logika, bahasa, dan final, beserta log integrasinya. |

Compile laporan dari folder `report/`: `pdflatex main.tex`, `bibtex main`, lalu `pdflatex main.tex` dua kali.

## 6. Catatan kejujuran pengukuran

* Latensi diukur dengan `time.perf_counter()` di sekitar satu panggilan `sess.run` / `model(x)`, warm-up 20, 200 run
  (batch 1) dan 50 run (batch 32); dilaporkan median dan p90. Thread dikunci (`intra_op_num_threads`,
  `torch.set_num_threads`). Laptop memakai turbo boost dinamis, jadi variasi antar-run beberapa persen normal.
* Akurasi ONNX dihitung di seluruh test set 10k; akurasi PyTorch INT8 juga di test set (CPU).
* Training GPU memakai cuDNN deterministik dan `torch.use_deterministic_algorithms(warn_only=True)`; reproduksi
  bit-exact hanya dijamin pada GPU/driver yang sama.
* PyTorch INT8 kernel hanya untuk CPU: memindahkan model terkuantisasi ke CUDA membuat proses *crash*
  (access violation `0xC0000005`), sehingga percobaan itu dijalankan di proses anak.
