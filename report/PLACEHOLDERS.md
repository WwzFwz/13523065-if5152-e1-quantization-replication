# Placeholder dan asumsi laporan (report/main.tex)

Diperbarui oleh agen penulis laporan, 7 Des 2026 (setelah integrasi tiga review; lihat `reviews/INTEGRATION_LOG.md`).
Semua angka eksperimen di `main.tex` adalah makro dari `numbers.tex`. Di PDF, placeholder tampil merah sebagai nama
makro (mode pendek); untuk melihat `file: kunci`, ganti `\TBDshorttrue` dengan `\TBDshortfalse` di preamble.
Daftar yang bisa dibaca mesin: `placeholders.json` (struktur `known[]` + `placeholders[]`, dibaca
`tools/fill_numbers.py`). Paragraf yang isinya bergantung pada hasil ditandai `% REVISI-SETELAH-RUN` (10 lokasi) dan
harus ditulis ulang setelah angka masuk; vonis H1–H4 mengikuti kriteria di `PREREG_2026-12-07.md`.

## Cara mengisi
1. `python src/run_all.py` (sekitar 3–3,5 jam menurut README), lalu `python tools/fill_numbers.py`.
   Hasilnya `report/numbers_filled.tex`, yang otomatis dipakai `main.tex` bila ada (jika tidak, `numbers.tex`).
2. Salin `results/figures/*.png` ke `report/figures/`. Nama yang dipakai: `accuracy_vs_latency` (Gbr. 2),
   `sensitivity_resnet18`, `sensitivity_mobilenet_v2`, `calibration_ablation`, `training_curves`, `model_size` (lampiran).
3. Compile: `pdflatex`, `bibtex`, `pdflatex` dua kali. Cek bahwa badan (s.d. Bagian VIII) tetap ≤ 6 halaman.
4. Tulis ulang paragraf `% REVISI-SETELAH-RUN` dan isi `\TBD{vonis}` di Bagian VIII serta "Vonis" di abstrak.

## Konvensi
- `Dlt` = Δ = INT8 − FP32 pada runtime yang sama (pp, negatif = turun). `drop_vs_fp32`/`drop_pp` di kode bertanda
  terbalik (FP32 − INT8); makro yang memakainya sudah dibalik di ekspresi `placeholders.json`.
- `SpA` = median latensi FP32 / median latensi varian (b1, 1 thread). `SpT` = rasio throughput (b32, 4 thread).
  `SpCons` = median FP32 / p90 INT8 (pengganti IK bootstrap). Referensi FP32 = runtime yang sama (`fp32` untuk ORT,
  `torch_fp32` untuk PyTorch).
- Ekspresi kunci: path JSON `a/b[0]/c`, aritmetika kiri-ke-kanan dengan literal, rasio dua path di file yang sama, atau
  aritmetika atas makro lain. Catatan di akhir `" (…)"`/`" […]"` dibuang `fill_numbers` (jangan memakai kurung bersarang).

## Asumsi tentang kode (dicek terhadap `docs/RESULTS_SCHEMA.md` dan `results_smoke/`, 7 Des 2026)
1. Semua kunci dicocokkan dengan `results_smoke/`: `fill_numbers.py --results-dir results_smoke` mengisi 365 dari 373
   makro. Delapan sisanya (`*CalSixteen*`, `*CalSixtyfour*`) gagal hanya karena run smoke memakai 2 ukuran kalibrasi.
2. Model QAT utama di ONNX = `qat_torch_<scheme>` (model QAT yang sudah dikonversi ke INT8 lalu diekspor sebagai QDQ).
   `qat_fakequant_*` dipakai untuk verifikasi (`\*VerFQfconv`), `qat_ort_static_*` hanya kontrol dan tidak masuk tabel.
3. Angka utama abstrak/kesimpulan memakai QAT **per-tensor** (QAT-pt, paling dekat dengan makalah).
4. Ablasi kalibrasi dievaluasi pada val[2048:5000] (default kode `--ablation-eval val`, 2.952 citra, terpisah dari
   semua citra kalibrasi). Sensitivitas: 2.000 citra val[256:2256], kalibrasi 8×32.
5. Uji integer: ResNet-18 `layer1.0.conv1`, `fc`; MobileNetV2 `features.1.conv.0.0`, `features.2.conv.1.0`,
   `classifier.1` (keduanya depthwise), masing-masing per-tensor dan per-channel (Tabel `tab:intall`, makro `iaRowA–J`).
6. Nilai konfigurasi (`cfg*`) dan lingkungan (`env*`) sudah ditulis hitam di `numbers.tex`; cocokkan dengan
   `results/env.json` dan blok `hparams`. `\envVRAM` (6 GB) adalah spesifikasi umum RTX 3060 Laptop, bukan kunci JSON.
7. MobileNetV2 utama memakai ReLU. Varian ReLU6 tidak dapat diekspor setelah konversi (`quantized::relu6`).
8. Bagian VII (Audit AI) diisi dari `docs/AI_AUDIT_LOG.md` butir 1, 3, 6 dan `reviews/REVIEW_CONTENT.md` K1.
   Satu placeholder teks tersisa: siapa/kapan pencocokan manual `paper_targets.json`.
9. **Permintaan ke agen kode (belum ada di keluaran):** simpan prediksi per citra (untuk McNemar) dan waktu per iterasi
   (untuk IK bootstrap latensi); catat power plan Windows di `env.json`.

## Daftar makro
Total placeholder: 373 makro (+25 nilai yang sudah diisi).

| Makro | File (`results/`) | Kunci | Satuan | Keterangan |
|---|---|---|---|---|
| `\envCPU` | env.json: cpu_name | (sudah diisi) | | `AMD Ryzen 9 6900HS` |
| `\envCores` | env.json: logical_cores | (sudah diisi) | | `16` |
| `\envPhysCores` | env.json: torch_num_threads_default | (sudah diisi) | | `8` |
| `\envCPUcap` | env.json: torch_cpu_capability | (sudah diisi) | | `AVX2` |
| `\envGPU` | env.json: gpu_name | (sudah diisi) | | `RTX 3060 Laptop` |
| `\envVRAM` | spesifikasi GPU (belum dicatat env.json; cek torch.cuda.get_device_properties(0).total_memory) | (sudah diisi) | | `6` |
| `\envTorch` | env.json: torch | (sudah diisi) | | `2.6.0+cu124` |
| `\envCUDA` | env.json: cuda_version | (sudah diisi) | | `12.4` |
| `\envTV` | env.json: torchvision | (sudah diisi) | | `0.21.0+cu124` |
| `\envORT` | env.json: onnxruntime | (sudah diisi) | | `1.27.0` |
| `\envONNX` | env.json: onnx | (sudah diisi) | | `1.22.0` |
| `\envPy` | env.json: python | (sudah diisi) | | `3.12.4` |
| `\envQEngine` | env.json: quantized_engine_used | (sudah diisi) | | `x86` |
| `\cfgEpochs` | train_fp32.py --epochs (default) | (sudah diisi) | | `30` |
| `\cfgLR` | train_fp32.py --lr | (sudah diisi) | | `0{,}1` |
| `\cfgQATepochs` | qat.py --epochs | (sudah diisi) | | `5` |
| `\cfgQATlr` | qat.py --lr | (sudah diisi) | | `$10^{-3}$` |
| `\cfgFreezeBN` | qat.py --freeze-bn-epoch | (sudah diisi) | | `2` |
| `\cfgFreezeObs` | qat.py --freeze-observer-epoch | (sudah diisi) | | `3` |
| `\cfgCalib` | ptq.py/export_onnx.py --calib-batches | (sudah diisi) | | `16` |
| `\cfgCalibBS` | ptq.py --calib-batch-size | (sudah diisi) | | `32` |
| `\cfgWarm` | benchmark.py --warmup | (sudah diisi) | | `20` |
| `\cfgIters` | benchmark.py --iters | (sudah diisi) | | `200` |
| `\cfgItersB` | benchmark.py --iters-batch | (sudah diisi) | | `50` |
| `\cfgOpset` | export_onnx.py --opset | (sudah diisi) | | `17` |
| `\rnParams` | `train_fp32_resnet18.json` | `params / 1e6` | juta | resnet18 jumlah parameter |
| `\rnValTop` | `train_fp32_resnet18.json` | `best_val_acc` | % | resnet18 akurasi val terbaik FP32 |
| `\rnTrainMin` | `train_fp32_resnet18.json` | `train_time_s / 60` | menit | resnet18 waktu pelatihan FP32 total |
| `\rnStepMs` | `train_fp32_resnet18.json` | `mean_step_time_ms` | ms | resnet18 waktu rata-rata per langkah pelatihan (batch 128) |
| `\rnPeakMem` | `train_fp32_resnet18.json` | `max_memory_allocated_gb` | GB | resnet18 torch.cuda.max_memory_allocated selama pelatihan FP32 |
| `\rnQATPeakMem` | `qat_resnet18_pertensor.json` | `max_memory_allocated_gb` | GB | resnet18 max_memory_allocated selama QAT-pt |
| `\rnQATminPC` | `qat_resnet18_perchannel.json` | `train_time_s / 60` | menit | resnet18 waktu QAT perchannel |
| `\rnQATbestPC` | `qat_resnet18_perchannel.json` | `best_epoch` |  | resnet18 epoch QAT terbaik perchannel (val INT8) |
| `\rnQATfqPC` | `qat_resnet18_perchannel.json` | `test_top1_fakequant` | % | resnet18 akurasi uji graf kuantisasi tersimulasi perchannel (PyTorch) |
| `\rnQATminPT` | `qat_resnet18_pertensor.json` | `train_time_s / 60` | menit | resnet18 waktu QAT pertensor |
| `\rnQATbestPT` | `qat_resnet18_pertensor.json` | `best_epoch` |  | resnet18 epoch QAT terbaik pertensor (val INT8) |
| `\rnQATfqPT` | `qat_resnet18_pertensor.json` | `test_top1_fakequant` | % | resnet18 akurasi uji graf kuantisasi tersimulasi pertensor (PyTorch) |
| `\mbParams` | `train_fp32_mobilenet_v2.json` | `params / 1e6` | juta | mobilenet_v2 jumlah parameter |
| `\mbValTop` | `train_fp32_mobilenet_v2.json` | `best_val_acc` | % | mobilenet_v2 akurasi val terbaik FP32 |
| `\mbTrainMin` | `train_fp32_mobilenet_v2.json` | `train_time_s / 60` | menit | mobilenet_v2 waktu pelatihan FP32 total |
| `\mbStepMs` | `train_fp32_mobilenet_v2.json` | `mean_step_time_ms` | ms | mobilenet_v2 waktu rata-rata per langkah pelatihan (batch 128) |
| `\mbPeakMem` | `train_fp32_mobilenet_v2.json` | `max_memory_allocated_gb` | GB | mobilenet_v2 torch.cuda.max_memory_allocated selama pelatihan FP32 |
| `\mbQATPeakMem` | `qat_mobilenet_v2_pertensor.json` | `max_memory_allocated_gb` | GB | mobilenet_v2 max_memory_allocated selama QAT-pt |
| `\mbQATminPC` | `qat_mobilenet_v2_perchannel.json` | `train_time_s / 60` | menit | mobilenet_v2 waktu QAT perchannel |
| `\mbQATbestPC` | `qat_mobilenet_v2_perchannel.json` | `best_epoch` |  | mobilenet_v2 epoch QAT terbaik perchannel (val INT8) |
| `\mbQATfqPC` | `qat_mobilenet_v2_perchannel.json` | `test_top1_fakequant` | % | mobilenet_v2 akurasi uji graf kuantisasi tersimulasi perchannel (PyTorch) |
| `\mbQATminPT` | `qat_mobilenet_v2_pertensor.json` | `train_time_s / 60` | menit | mobilenet_v2 waktu QAT pertensor |
| `\mbQATbestPT` | `qat_mobilenet_v2_pertensor.json` | `best_epoch` |  | mobilenet_v2 epoch QAT terbaik pertensor (val INT8) |
| `\mbQATfqPT` | `qat_mobilenet_v2_pertensor.json` | `test_top1_fakequant` | % | mobilenet_v2 akurasi uji graf kuantisasi tersimulasi pertensor (PyTorch) |
| `\rnExtrapH` | `train_fp32_resnet18.json` | `rnStepMs * 351 * 93 * 100 / 3600000` | jam | ekstrapolasi jam GPU: 100 epoch ResNet-18 ImageNet 224 = langkah CIFAR x 351 langkah/epoch x 93 (rasio MAC x citra) x 100 / 3,6e6 |
| `\rnTFPTop` | `ptq_resnet18.json` | `fp32/test_top1` | % | resnet18 TFP akurasi uji top-1 |
| `\rnTFPLatA` | `benchmark.json` | `resnet18/variants/torch_fp32/latency/t1_b1/median_ms` | ms | resnet18 torch_fp32 b1 1 thread median |
| `\rnTFPLatAp` | `benchmark.json` | `resnet18/variants/torch_fp32/latency/t1_b1/p90_ms` | ms | resnet18 torch_fp32 b1 1 thread p90 |
| `\rnTFPLatB` | `benchmark.json` | `resnet18/variants/torch_fp32/latency/t4_b1/median_ms` | ms | resnet18 torch_fp32 b1 4 thread median |
| `\rnTFPThr` | `benchmark.json` | `resnet18/variants/torch_fp32/latency/t4_b32/throughput_img_s` | citra/s | resnet18 torch_fp32 b32 4 thread throughput |
| `\rnTFPSize` | `benchmark.json` | `resnet18/variants/torch_fp32/size_mb` | MB | resnet18 torch_fp32 ukuran (ONNX: berkas; PyTorch: state_dict) |
| `\rnTPCTop` | `ptq_resnet18.json` | `schemes/perchannel/test_top1` | % | resnet18 TPC akurasi uji top-1 |
| `\rnTPCDlt` | `ptq_resnet18.json` | `rnTPCTop - rnTFPTop` | pp | resnet18 TPC Delta = INT8 - FP32 runtime sama (negatif = turun; jangan memakai drop_vs_fp32 = FP32 - INT8) |
| `\rnTPCLatA` | `benchmark.json` | `resnet18/variants/torch_ptq_perchannel/latency/t1_b1/median_ms` | ms | resnet18 torch_ptq_perchannel b1 1 thread median |
| `\rnTPCLatAp` | `benchmark.json` | `resnet18/variants/torch_ptq_perchannel/latency/t1_b1/p90_ms` | ms | resnet18 torch_ptq_perchannel b1 1 thread p90 |
| `\rnTPCLatB` | `benchmark.json` | `resnet18/variants/torch_ptq_perchannel/latency/t4_b1/median_ms` | ms | resnet18 torch_ptq_perchannel b1 4 thread median |
| `\rnTPCThr` | `benchmark.json` | `resnet18/variants/torch_ptq_perchannel/latency/t4_b32/throughput_img_s` | citra/s | resnet18 torch_ptq_perchannel b32 4 thread throughput |
| `\rnTPCSize` | `benchmark.json` | `resnet18/variants/torch_ptq_perchannel/size_mb` | MB | resnet18 torch_ptq_perchannel ukuran (ONNX: berkas; PyTorch: state_dict) |
| `\rnTPCSpA` | `benchmark.json` | `resnet18/variants/torch_fp32/latency/t1_b1/median_ms / resnet18/variants/torch_ptq_perchannel/latency/t1_b1/median_ms` | x | resnet18 speedup torch_ptq_perchannel vs torch_fp32, b1 1 thread |
| `\rnTPCSpT` | `benchmark.json` | `resnet18/variants/torch_ptq_perchannel/latency/t4_b32/throughput_img_s / resnet18/variants/torch_fp32/latency/t4_b32/throughput_img_s` | x | resnet18 rasio throughput torch_ptq_perchannel vs torch_fp32, b32 4 thread |
| `\rnTPTTop` | `ptq_resnet18.json` | `schemes/pertensor/test_top1` | % | resnet18 TPT akurasi uji top-1 |
| `\rnTPTDlt` | `ptq_resnet18.json` | `rnTPTTop - rnTFPTop` | pp | resnet18 TPT Delta = INT8 - FP32 runtime sama (negatif = turun; jangan memakai drop_vs_fp32 = FP32 - INT8) |
| `\rnTPTLatA` | `benchmark.json` | `resnet18/variants/torch_ptq_pertensor/latency/t1_b1/median_ms` | ms | resnet18 torch_ptq_pertensor b1 1 thread median |
| `\rnTPTLatAp` | `benchmark.json` | `resnet18/variants/torch_ptq_pertensor/latency/t1_b1/p90_ms` | ms | resnet18 torch_ptq_pertensor b1 1 thread p90 |
| `\rnTPTLatB` | `benchmark.json` | `resnet18/variants/torch_ptq_pertensor/latency/t4_b1/median_ms` | ms | resnet18 torch_ptq_pertensor b1 4 thread median |
| `\rnTPTThr` | `benchmark.json` | `resnet18/variants/torch_ptq_pertensor/latency/t4_b32/throughput_img_s` | citra/s | resnet18 torch_ptq_pertensor b32 4 thread throughput |
| `\rnTPTSize` | `benchmark.json` | `resnet18/variants/torch_ptq_pertensor/size_mb` | MB | resnet18 torch_ptq_pertensor ukuran (ONNX: berkas; PyTorch: state_dict) |
| `\rnTPTSpA` | `benchmark.json` | `resnet18/variants/torch_fp32/latency/t1_b1/median_ms / resnet18/variants/torch_ptq_pertensor/latency/t1_b1/median_ms` | x | resnet18 speedup torch_ptq_pertensor vs torch_fp32, b1 1 thread |
| `\rnTPTSpT` | `benchmark.json` | `resnet18/variants/torch_ptq_pertensor/latency/t4_b32/throughput_img_s / resnet18/variants/torch_fp32/latency/t4_b32/throughput_img_s` | x | resnet18 rasio throughput torch_ptq_pertensor vs torch_fp32, b32 4 thread |
| `\rnTPTHTop` | `ptq_resnet18.json` | `schemes/pertensor_hist/test_top1` | % | resnet18 TPTH akurasi uji top-1 |
| `\rnTPTHDlt` | `ptq_resnet18.json` | `rnTPTHTop - rnTFPTop` | pp | resnet18 TPTH Delta = INT8 - FP32 runtime sama (negatif = turun; jangan memakai drop_vs_fp32 = FP32 - INT8) |
| `\rnTQPCTop` | `qat_resnet18_perchannel.json` | `test_top1_int8` | % | resnet18 TQPC akurasi uji top-1 |
| `\rnTQPCDlt` | `qat_resnet18_perchannel.json` | `rnTQPCTop - rnTFPTop` | pp | resnet18 TQPC Delta = INT8 - FP32 runtime sama (negatif = turun; jangan memakai drop_vs_fp32 = FP32 - INT8) |
| `\rnTQPCLatA` | `benchmark.json` | `resnet18/variants/torch_qat_perchannel/latency/t1_b1/median_ms` | ms | resnet18 torch_qat_perchannel b1 1 thread median |
| `\rnTQPCLatAp` | `benchmark.json` | `resnet18/variants/torch_qat_perchannel/latency/t1_b1/p90_ms` | ms | resnet18 torch_qat_perchannel b1 1 thread p90 |
| `\rnTQPCLatB` | `benchmark.json` | `resnet18/variants/torch_qat_perchannel/latency/t4_b1/median_ms` | ms | resnet18 torch_qat_perchannel b1 4 thread median |
| `\rnTQPCThr` | `benchmark.json` | `resnet18/variants/torch_qat_perchannel/latency/t4_b32/throughput_img_s` | citra/s | resnet18 torch_qat_perchannel b32 4 thread throughput |
| `\rnTQPCSize` | `benchmark.json` | `resnet18/variants/torch_qat_perchannel/size_mb` | MB | resnet18 torch_qat_perchannel ukuran (ONNX: berkas; PyTorch: state_dict) |
| `\rnTQPCSpA` | `benchmark.json` | `resnet18/variants/torch_fp32/latency/t1_b1/median_ms / resnet18/variants/torch_qat_perchannel/latency/t1_b1/median_ms` | x | resnet18 speedup torch_qat_perchannel vs torch_fp32, b1 1 thread |
| `\rnTQPCSpT` | `benchmark.json` | `resnet18/variants/torch_qat_perchannel/latency/t4_b32/throughput_img_s / resnet18/variants/torch_fp32/latency/t4_b32/throughput_img_s` | x | resnet18 rasio throughput torch_qat_perchannel vs torch_fp32, b32 4 thread |
| `\rnTQPTTop` | `qat_resnet18_pertensor.json` | `test_top1_int8` | % | resnet18 TQPT akurasi uji top-1 |
| `\rnTQPTDlt` | `qat_resnet18_pertensor.json` | `rnTQPTTop - rnTFPTop` | pp | resnet18 TQPT Delta = INT8 - FP32 runtime sama (negatif = turun; jangan memakai drop_vs_fp32 = FP32 - INT8) |
| `\rnTQPTLatA` | `benchmark.json` | `resnet18/variants/torch_qat_pertensor/latency/t1_b1/median_ms` | ms | resnet18 torch_qat_pertensor b1 1 thread median |
| `\rnTQPTLatAp` | `benchmark.json` | `resnet18/variants/torch_qat_pertensor/latency/t1_b1/p90_ms` | ms | resnet18 torch_qat_pertensor b1 1 thread p90 |
| `\rnTQPTLatB` | `benchmark.json` | `resnet18/variants/torch_qat_pertensor/latency/t4_b1/median_ms` | ms | resnet18 torch_qat_pertensor b1 4 thread median |
| `\rnTQPTThr` | `benchmark.json` | `resnet18/variants/torch_qat_pertensor/latency/t4_b32/throughput_img_s` | citra/s | resnet18 torch_qat_pertensor b32 4 thread throughput |
| `\rnTQPTSize` | `benchmark.json` | `resnet18/variants/torch_qat_pertensor/size_mb` | MB | resnet18 torch_qat_pertensor ukuran (ONNX: berkas; PyTorch: state_dict) |
| `\rnTQPTSpA` | `benchmark.json` | `resnet18/variants/torch_fp32/latency/t1_b1/median_ms / resnet18/variants/torch_qat_pertensor/latency/t1_b1/median_ms` | x | resnet18 speedup torch_qat_pertensor vs torch_fp32, b1 1 thread |
| `\rnTQPTSpT` | `benchmark.json` | `resnet18/variants/torch_qat_pertensor/latency/t4_b32/throughput_img_s / resnet18/variants/torch_fp32/latency/t4_b32/throughput_img_s` | x | resnet18 rasio throughput torch_qat_pertensor vs torch_fp32, b32 4 thread |
| `\rnOFPTop` | `onnx_verification.json` | `resnet18/variants/fp32/onnx_top1` | % | resnet18 OFP akurasi uji top-1 |
| `\rnOFPLatA` | `benchmark.json` | `resnet18/variants/fp32/latency/t1_b1/median_ms` | ms | resnet18 fp32 b1 1 thread median |
| `\rnOFPLatAp` | `benchmark.json` | `resnet18/variants/fp32/latency/t1_b1/p90_ms` | ms | resnet18 fp32 b1 1 thread p90 |
| `\rnOFPLatB` | `benchmark.json` | `resnet18/variants/fp32/latency/t4_b1/median_ms` | ms | resnet18 fp32 b1 4 thread median |
| `\rnOFPThr` | `benchmark.json` | `resnet18/variants/fp32/latency/t4_b32/throughput_img_s` | citra/s | resnet18 fp32 b32 4 thread throughput |
| `\rnOFPSize` | `benchmark.json` | `resnet18/variants/fp32/size_mb` | MB | resnet18 fp32 ukuran (ONNX: berkas; PyTorch: state_dict) |
| `\rnOPCTop` | `onnx_verification.json` | `resnet18/variants/ptq_ort_perchannel/onnx_top1` | % | resnet18 OPC akurasi uji top-1 |
| `\rnOPCDlt` | `onnx_verification.json` | `rnOPCTop - rnOFPTop` | pp | resnet18 OPC Delta = INT8 - FP32 runtime sama (negatif = turun; jangan memakai drop_vs_fp32 = FP32 - INT8) |
| `\rnOPCLatA` | `benchmark.json` | `resnet18/variants/ptq_ort_perchannel/latency/t1_b1/median_ms` | ms | resnet18 ptq_ort_perchannel b1 1 thread median |
| `\rnOPCLatAp` | `benchmark.json` | `resnet18/variants/ptq_ort_perchannel/latency/t1_b1/p90_ms` | ms | resnet18 ptq_ort_perchannel b1 1 thread p90 |
| `\rnOPCLatB` | `benchmark.json` | `resnet18/variants/ptq_ort_perchannel/latency/t4_b1/median_ms` | ms | resnet18 ptq_ort_perchannel b1 4 thread median |
| `\rnOPCThr` | `benchmark.json` | `resnet18/variants/ptq_ort_perchannel/latency/t4_b32/throughput_img_s` | citra/s | resnet18 ptq_ort_perchannel b32 4 thread throughput |
| `\rnOPCSize` | `benchmark.json` | `resnet18/variants/ptq_ort_perchannel/size_mb` | MB | resnet18 ptq_ort_perchannel ukuran (ONNX: berkas; PyTorch: state_dict) |
| `\rnOPCSpA` | `benchmark.json` | `resnet18/variants/fp32/latency/t1_b1/median_ms / resnet18/variants/ptq_ort_perchannel/latency/t1_b1/median_ms` | x | resnet18 speedup ptq_ort_perchannel vs fp32, b1 1 thread |
| `\rnOPCSpT` | `benchmark.json` | `resnet18/variants/ptq_ort_perchannel/latency/t4_b32/throughput_img_s / resnet18/variants/fp32/latency/t4_b32/throughput_img_s` | x | resnet18 rasio throughput ptq_ort_perchannel vs fp32, b32 4 thread |
| `\rnOPCRRTop` | `onnx_verification.json` | `resnet18/variants/ptq_ort_perchannel_rr/onnx_top1` | % | resnet18 OPCRR akurasi uji top-1 |
| `\rnOPCRRDlt` | `onnx_verification.json` | `rnOPCRRTop - rnOFPTop` | pp | resnet18 OPCRR Delta = INT8 - FP32 runtime sama (negatif = turun; jangan memakai drop_vs_fp32 = FP32 - INT8) |
| `\rnOPCRRLatA` | `benchmark.json` | `resnet18/variants/ptq_ort_perchannel_rr/latency/t1_b1/median_ms` | ms | resnet18 ptq_ort_perchannel_rr b1 1 thread median |
| `\rnOPCRRLatAp` | `benchmark.json` | `resnet18/variants/ptq_ort_perchannel_rr/latency/t1_b1/p90_ms` | ms | resnet18 ptq_ort_perchannel_rr b1 1 thread p90 |
| `\rnOPCRRLatB` | `benchmark.json` | `resnet18/variants/ptq_ort_perchannel_rr/latency/t4_b1/median_ms` | ms | resnet18 ptq_ort_perchannel_rr b1 4 thread median |
| `\rnOPCRRThr` | `benchmark.json` | `resnet18/variants/ptq_ort_perchannel_rr/latency/t4_b32/throughput_img_s` | citra/s | resnet18 ptq_ort_perchannel_rr b32 4 thread throughput |
| `\rnOPCRRSize` | `benchmark.json` | `resnet18/variants/ptq_ort_perchannel_rr/size_mb` | MB | resnet18 ptq_ort_perchannel_rr ukuran (ONNX: berkas; PyTorch: state_dict) |
| `\rnOPCRRSpA` | `benchmark.json` | `resnet18/variants/fp32/latency/t1_b1/median_ms / resnet18/variants/ptq_ort_perchannel_rr/latency/t1_b1/median_ms` | x | resnet18 speedup ptq_ort_perchannel_rr vs fp32, b1 1 thread |
| `\rnOPCRRSpT` | `benchmark.json` | `resnet18/variants/ptq_ort_perchannel_rr/latency/t4_b32/throughput_img_s / resnet18/variants/fp32/latency/t4_b32/throughput_img_s` | x | resnet18 rasio throughput ptq_ort_perchannel_rr vs fp32, b32 4 thread |
| `\rnOPTTop` | `onnx_verification.json` | `resnet18/variants/ptq_ort_pertensor/onnx_top1` | % | resnet18 OPT akurasi uji top-1 |
| `\rnOPTDlt` | `onnx_verification.json` | `rnOPTTop - rnOFPTop` | pp | resnet18 OPT Delta = INT8 - FP32 runtime sama (negatif = turun; jangan memakai drop_vs_fp32 = FP32 - INT8) |
| `\rnOPTLatA` | `benchmark.json` | `resnet18/variants/ptq_ort_pertensor/latency/t1_b1/median_ms` | ms | resnet18 ptq_ort_pertensor b1 1 thread median |
| `\rnOPTLatAp` | `benchmark.json` | `resnet18/variants/ptq_ort_pertensor/latency/t1_b1/p90_ms` | ms | resnet18 ptq_ort_pertensor b1 1 thread p90 |
| `\rnOPTLatB` | `benchmark.json` | `resnet18/variants/ptq_ort_pertensor/latency/t4_b1/median_ms` | ms | resnet18 ptq_ort_pertensor b1 4 thread median |
| `\rnOPTThr` | `benchmark.json` | `resnet18/variants/ptq_ort_pertensor/latency/t4_b32/throughput_img_s` | citra/s | resnet18 ptq_ort_pertensor b32 4 thread throughput |
| `\rnOPTSize` | `benchmark.json` | `resnet18/variants/ptq_ort_pertensor/size_mb` | MB | resnet18 ptq_ort_pertensor ukuran (ONNX: berkas; PyTorch: state_dict) |
| `\rnOPTSpA` | `benchmark.json` | `resnet18/variants/fp32/latency/t1_b1/median_ms / resnet18/variants/ptq_ort_pertensor/latency/t1_b1/median_ms` | x | resnet18 speedup ptq_ort_pertensor vs fp32, b1 1 thread |
| `\rnOPTSpT` | `benchmark.json` | `resnet18/variants/ptq_ort_pertensor/latency/t4_b32/throughput_img_s / resnet18/variants/fp32/latency/t4_b32/throughput_img_s` | x | resnet18 rasio throughput ptq_ort_pertensor vs fp32, b32 4 thread |
| `\rnOQPCTop` | `onnx_verification.json` | `resnet18/variants/qat_torch_perchannel/onnx_top1` | % | resnet18 OQPC akurasi uji top-1 |
| `\rnOQPCDlt` | `onnx_verification.json` | `rnOQPCTop - rnOFPTop` | pp | resnet18 OQPC Delta = INT8 - FP32 runtime sama (negatif = turun; jangan memakai drop_vs_fp32 = FP32 - INT8) |
| `\rnOQPCLatA` | `benchmark.json` | `resnet18/variants/qat_torch_perchannel/latency/t1_b1/median_ms` | ms | resnet18 qat_torch_perchannel b1 1 thread median |
| `\rnOQPCLatAp` | `benchmark.json` | `resnet18/variants/qat_torch_perchannel/latency/t1_b1/p90_ms` | ms | resnet18 qat_torch_perchannel b1 1 thread p90 |
| `\rnOQPCLatB` | `benchmark.json` | `resnet18/variants/qat_torch_perchannel/latency/t4_b1/median_ms` | ms | resnet18 qat_torch_perchannel b1 4 thread median |
| `\rnOQPCThr` | `benchmark.json` | `resnet18/variants/qat_torch_perchannel/latency/t4_b32/throughput_img_s` | citra/s | resnet18 qat_torch_perchannel b32 4 thread throughput |
| `\rnOQPCSize` | `benchmark.json` | `resnet18/variants/qat_torch_perchannel/size_mb` | MB | resnet18 qat_torch_perchannel ukuran (ONNX: berkas; PyTorch: state_dict) |
| `\rnOQPCSpA` | `benchmark.json` | `resnet18/variants/fp32/latency/t1_b1/median_ms / resnet18/variants/qat_torch_perchannel/latency/t1_b1/median_ms` | x | resnet18 speedup qat_torch_perchannel vs fp32, b1 1 thread |
| `\rnOQPCSpT` | `benchmark.json` | `resnet18/variants/qat_torch_perchannel/latency/t4_b32/throughput_img_s / resnet18/variants/fp32/latency/t4_b32/throughput_img_s` | x | resnet18 rasio throughput qat_torch_perchannel vs fp32, b32 4 thread |
| `\rnOQPTTop` | `onnx_verification.json` | `resnet18/variants/qat_torch_pertensor/onnx_top1` | % | resnet18 OQPT akurasi uji top-1 |
| `\rnOQPTDlt` | `onnx_verification.json` | `rnOQPTTop - rnOFPTop` | pp | resnet18 OQPT Delta = INT8 - FP32 runtime sama (negatif = turun; jangan memakai drop_vs_fp32 = FP32 - INT8) |
| `\rnOQPTLatA` | `benchmark.json` | `resnet18/variants/qat_torch_pertensor/latency/t1_b1/median_ms` | ms | resnet18 qat_torch_pertensor b1 1 thread median |
| `\rnOQPTLatAp` | `benchmark.json` | `resnet18/variants/qat_torch_pertensor/latency/t1_b1/p90_ms` | ms | resnet18 qat_torch_pertensor b1 1 thread p90 |
| `\rnOQPTLatB` | `benchmark.json` | `resnet18/variants/qat_torch_pertensor/latency/t4_b1/median_ms` | ms | resnet18 qat_torch_pertensor b1 4 thread median |
| `\rnOQPTThr` | `benchmark.json` | `resnet18/variants/qat_torch_pertensor/latency/t4_b32/throughput_img_s` | citra/s | resnet18 qat_torch_pertensor b32 4 thread throughput |
| `\rnOQPTSize` | `benchmark.json` | `resnet18/variants/qat_torch_pertensor/size_mb` | MB | resnet18 qat_torch_pertensor ukuran (ONNX: berkas; PyTorch: state_dict) |
| `\rnOQPTSpA` | `benchmark.json` | `resnet18/variants/fp32/latency/t1_b1/median_ms / resnet18/variants/qat_torch_pertensor/latency/t1_b1/median_ms` | x | resnet18 speedup qat_torch_pertensor vs fp32, b1 1 thread |
| `\rnOQPTSpT` | `benchmark.json` | `resnet18/variants/qat_torch_pertensor/latency/t4_b32/throughput_img_s / resnet18/variants/fp32/latency/t4_b32/throughput_img_s` | x | resnet18 rasio throughput qat_torch_pertensor vs fp32, b32 4 thread |
| `\mbTFPTop` | `ptq_mobilenet_v2.json` | `fp32/test_top1` | % | mobilenet_v2 TFP akurasi uji top-1 |
| `\mbTFPLatA` | `benchmark.json` | `mobilenet_v2/variants/torch_fp32/latency/t1_b1/median_ms` | ms | mobilenet_v2 torch_fp32 b1 1 thread median |
| `\mbTFPLatAp` | `benchmark.json` | `mobilenet_v2/variants/torch_fp32/latency/t1_b1/p90_ms` | ms | mobilenet_v2 torch_fp32 b1 1 thread p90 |
| `\mbTFPLatB` | `benchmark.json` | `mobilenet_v2/variants/torch_fp32/latency/t4_b1/median_ms` | ms | mobilenet_v2 torch_fp32 b1 4 thread median |
| `\mbTFPThr` | `benchmark.json` | `mobilenet_v2/variants/torch_fp32/latency/t4_b32/throughput_img_s` | citra/s | mobilenet_v2 torch_fp32 b32 4 thread throughput |
| `\mbTFPSize` | `benchmark.json` | `mobilenet_v2/variants/torch_fp32/size_mb` | MB | mobilenet_v2 torch_fp32 ukuran (ONNX: berkas; PyTorch: state_dict) |
| `\mbTPCTop` | `ptq_mobilenet_v2.json` | `schemes/perchannel/test_top1` | % | mobilenet_v2 TPC akurasi uji top-1 |
| `\mbTPCDlt` | `ptq_mobilenet_v2.json` | `mbTPCTop - mbTFPTop` | pp | mobilenet_v2 TPC Delta = INT8 - FP32 runtime sama (negatif = turun; jangan memakai drop_vs_fp32 = FP32 - INT8) |
| `\mbTPCLatA` | `benchmark.json` | `mobilenet_v2/variants/torch_ptq_perchannel/latency/t1_b1/median_ms` | ms | mobilenet_v2 torch_ptq_perchannel b1 1 thread median |
| `\mbTPCLatAp` | `benchmark.json` | `mobilenet_v2/variants/torch_ptq_perchannel/latency/t1_b1/p90_ms` | ms | mobilenet_v2 torch_ptq_perchannel b1 1 thread p90 |
| `\mbTPCLatB` | `benchmark.json` | `mobilenet_v2/variants/torch_ptq_perchannel/latency/t4_b1/median_ms` | ms | mobilenet_v2 torch_ptq_perchannel b1 4 thread median |
| `\mbTPCThr` | `benchmark.json` | `mobilenet_v2/variants/torch_ptq_perchannel/latency/t4_b32/throughput_img_s` | citra/s | mobilenet_v2 torch_ptq_perchannel b32 4 thread throughput |
| `\mbTPCSize` | `benchmark.json` | `mobilenet_v2/variants/torch_ptq_perchannel/size_mb` | MB | mobilenet_v2 torch_ptq_perchannel ukuran (ONNX: berkas; PyTorch: state_dict) |
| `\mbTPCSpA` | `benchmark.json` | `mobilenet_v2/variants/torch_fp32/latency/t1_b1/median_ms / mobilenet_v2/variants/torch_ptq_perchannel/latency/t1_b1/median_ms` | x | mobilenet_v2 speedup torch_ptq_perchannel vs torch_fp32, b1 1 thread |
| `\mbTPCSpT` | `benchmark.json` | `mobilenet_v2/variants/torch_ptq_perchannel/latency/t4_b32/throughput_img_s / mobilenet_v2/variants/torch_fp32/latency/t4_b32/throughput_img_s` | x | mobilenet_v2 rasio throughput torch_ptq_perchannel vs torch_fp32, b32 4 thread |
| `\mbTPTTop` | `ptq_mobilenet_v2.json` | `schemes/pertensor/test_top1` | % | mobilenet_v2 TPT akurasi uji top-1 |
| `\mbTPTDlt` | `ptq_mobilenet_v2.json` | `mbTPTTop - mbTFPTop` | pp | mobilenet_v2 TPT Delta = INT8 - FP32 runtime sama (negatif = turun; jangan memakai drop_vs_fp32 = FP32 - INT8) |
| `\mbTPTLatA` | `benchmark.json` | `mobilenet_v2/variants/torch_ptq_pertensor/latency/t1_b1/median_ms` | ms | mobilenet_v2 torch_ptq_pertensor b1 1 thread median |
| `\mbTPTLatAp` | `benchmark.json` | `mobilenet_v2/variants/torch_ptq_pertensor/latency/t1_b1/p90_ms` | ms | mobilenet_v2 torch_ptq_pertensor b1 1 thread p90 |
| `\mbTPTLatB` | `benchmark.json` | `mobilenet_v2/variants/torch_ptq_pertensor/latency/t4_b1/median_ms` | ms | mobilenet_v2 torch_ptq_pertensor b1 4 thread median |
| `\mbTPTThr` | `benchmark.json` | `mobilenet_v2/variants/torch_ptq_pertensor/latency/t4_b32/throughput_img_s` | citra/s | mobilenet_v2 torch_ptq_pertensor b32 4 thread throughput |
| `\mbTPTSize` | `benchmark.json` | `mobilenet_v2/variants/torch_ptq_pertensor/size_mb` | MB | mobilenet_v2 torch_ptq_pertensor ukuran (ONNX: berkas; PyTorch: state_dict) |
| `\mbTPTSpA` | `benchmark.json` | `mobilenet_v2/variants/torch_fp32/latency/t1_b1/median_ms / mobilenet_v2/variants/torch_ptq_pertensor/latency/t1_b1/median_ms` | x | mobilenet_v2 speedup torch_ptq_pertensor vs torch_fp32, b1 1 thread |
| `\mbTPTSpT` | `benchmark.json` | `mobilenet_v2/variants/torch_ptq_pertensor/latency/t4_b32/throughput_img_s / mobilenet_v2/variants/torch_fp32/latency/t4_b32/throughput_img_s` | x | mobilenet_v2 rasio throughput torch_ptq_pertensor vs torch_fp32, b32 4 thread |
| `\mbTPTHTop` | `ptq_mobilenet_v2.json` | `schemes/pertensor_hist/test_top1` | % | mobilenet_v2 TPTH akurasi uji top-1 |
| `\mbTPTHDlt` | `ptq_mobilenet_v2.json` | `mbTPTHTop - mbTFPTop` | pp | mobilenet_v2 TPTH Delta = INT8 - FP32 runtime sama (negatif = turun; jangan memakai drop_vs_fp32 = FP32 - INT8) |
| `\mbTQPCTop` | `qat_mobilenet_v2_perchannel.json` | `test_top1_int8` | % | mobilenet_v2 TQPC akurasi uji top-1 |
| `\mbTQPCDlt` | `qat_mobilenet_v2_perchannel.json` | `mbTQPCTop - mbTFPTop` | pp | mobilenet_v2 TQPC Delta = INT8 - FP32 runtime sama (negatif = turun; jangan memakai drop_vs_fp32 = FP32 - INT8) |
| `\mbTQPCLatA` | `benchmark.json` | `mobilenet_v2/variants/torch_qat_perchannel/latency/t1_b1/median_ms` | ms | mobilenet_v2 torch_qat_perchannel b1 1 thread median |
| `\mbTQPCLatAp` | `benchmark.json` | `mobilenet_v2/variants/torch_qat_perchannel/latency/t1_b1/p90_ms` | ms | mobilenet_v2 torch_qat_perchannel b1 1 thread p90 |
| `\mbTQPCLatB` | `benchmark.json` | `mobilenet_v2/variants/torch_qat_perchannel/latency/t4_b1/median_ms` | ms | mobilenet_v2 torch_qat_perchannel b1 4 thread median |
| `\mbTQPCThr` | `benchmark.json` | `mobilenet_v2/variants/torch_qat_perchannel/latency/t4_b32/throughput_img_s` | citra/s | mobilenet_v2 torch_qat_perchannel b32 4 thread throughput |
| `\mbTQPCSize` | `benchmark.json` | `mobilenet_v2/variants/torch_qat_perchannel/size_mb` | MB | mobilenet_v2 torch_qat_perchannel ukuran (ONNX: berkas; PyTorch: state_dict) |
| `\mbTQPCSpA` | `benchmark.json` | `mobilenet_v2/variants/torch_fp32/latency/t1_b1/median_ms / mobilenet_v2/variants/torch_qat_perchannel/latency/t1_b1/median_ms` | x | mobilenet_v2 speedup torch_qat_perchannel vs torch_fp32, b1 1 thread |
| `\mbTQPCSpT` | `benchmark.json` | `mobilenet_v2/variants/torch_qat_perchannel/latency/t4_b32/throughput_img_s / mobilenet_v2/variants/torch_fp32/latency/t4_b32/throughput_img_s` | x | mobilenet_v2 rasio throughput torch_qat_perchannel vs torch_fp32, b32 4 thread |
| `\mbTQPTTop` | `qat_mobilenet_v2_pertensor.json` | `test_top1_int8` | % | mobilenet_v2 TQPT akurasi uji top-1 |
| `\mbTQPTDlt` | `qat_mobilenet_v2_pertensor.json` | `mbTQPTTop - mbTFPTop` | pp | mobilenet_v2 TQPT Delta = INT8 - FP32 runtime sama (negatif = turun; jangan memakai drop_vs_fp32 = FP32 - INT8) |
| `\mbTQPTLatA` | `benchmark.json` | `mobilenet_v2/variants/torch_qat_pertensor/latency/t1_b1/median_ms` | ms | mobilenet_v2 torch_qat_pertensor b1 1 thread median |
| `\mbTQPTLatAp` | `benchmark.json` | `mobilenet_v2/variants/torch_qat_pertensor/latency/t1_b1/p90_ms` | ms | mobilenet_v2 torch_qat_pertensor b1 1 thread p90 |
| `\mbTQPTLatB` | `benchmark.json` | `mobilenet_v2/variants/torch_qat_pertensor/latency/t4_b1/median_ms` | ms | mobilenet_v2 torch_qat_pertensor b1 4 thread median |
| `\mbTQPTThr` | `benchmark.json` | `mobilenet_v2/variants/torch_qat_pertensor/latency/t4_b32/throughput_img_s` | citra/s | mobilenet_v2 torch_qat_pertensor b32 4 thread throughput |
| `\mbTQPTSize` | `benchmark.json` | `mobilenet_v2/variants/torch_qat_pertensor/size_mb` | MB | mobilenet_v2 torch_qat_pertensor ukuran (ONNX: berkas; PyTorch: state_dict) |
| `\mbTQPTSpA` | `benchmark.json` | `mobilenet_v2/variants/torch_fp32/latency/t1_b1/median_ms / mobilenet_v2/variants/torch_qat_pertensor/latency/t1_b1/median_ms` | x | mobilenet_v2 speedup torch_qat_pertensor vs torch_fp32, b1 1 thread |
| `\mbTQPTSpT` | `benchmark.json` | `mobilenet_v2/variants/torch_qat_pertensor/latency/t4_b32/throughput_img_s / mobilenet_v2/variants/torch_fp32/latency/t4_b32/throughput_img_s` | x | mobilenet_v2 rasio throughput torch_qat_pertensor vs torch_fp32, b32 4 thread |
| `\mbOFPTop` | `onnx_verification.json` | `mobilenet_v2/variants/fp32/onnx_top1` | % | mobilenet_v2 OFP akurasi uji top-1 |
| `\mbOFPLatA` | `benchmark.json` | `mobilenet_v2/variants/fp32/latency/t1_b1/median_ms` | ms | mobilenet_v2 fp32 b1 1 thread median |
| `\mbOFPLatAp` | `benchmark.json` | `mobilenet_v2/variants/fp32/latency/t1_b1/p90_ms` | ms | mobilenet_v2 fp32 b1 1 thread p90 |
| `\mbOFPLatB` | `benchmark.json` | `mobilenet_v2/variants/fp32/latency/t4_b1/median_ms` | ms | mobilenet_v2 fp32 b1 4 thread median |
| `\mbOFPThr` | `benchmark.json` | `mobilenet_v2/variants/fp32/latency/t4_b32/throughput_img_s` | citra/s | mobilenet_v2 fp32 b32 4 thread throughput |
| `\mbOFPSize` | `benchmark.json` | `mobilenet_v2/variants/fp32/size_mb` | MB | mobilenet_v2 fp32 ukuran (ONNX: berkas; PyTorch: state_dict) |
| `\mbOPCTop` | `onnx_verification.json` | `mobilenet_v2/variants/ptq_ort_perchannel/onnx_top1` | % | mobilenet_v2 OPC akurasi uji top-1 |
| `\mbOPCDlt` | `onnx_verification.json` | `mbOPCTop - mbOFPTop` | pp | mobilenet_v2 OPC Delta = INT8 - FP32 runtime sama (negatif = turun; jangan memakai drop_vs_fp32 = FP32 - INT8) |
| `\mbOPCLatA` | `benchmark.json` | `mobilenet_v2/variants/ptq_ort_perchannel/latency/t1_b1/median_ms` | ms | mobilenet_v2 ptq_ort_perchannel b1 1 thread median |
| `\mbOPCLatAp` | `benchmark.json` | `mobilenet_v2/variants/ptq_ort_perchannel/latency/t1_b1/p90_ms` | ms | mobilenet_v2 ptq_ort_perchannel b1 1 thread p90 |
| `\mbOPCLatB` | `benchmark.json` | `mobilenet_v2/variants/ptq_ort_perchannel/latency/t4_b1/median_ms` | ms | mobilenet_v2 ptq_ort_perchannel b1 4 thread median |
| `\mbOPCThr` | `benchmark.json` | `mobilenet_v2/variants/ptq_ort_perchannel/latency/t4_b32/throughput_img_s` | citra/s | mobilenet_v2 ptq_ort_perchannel b32 4 thread throughput |
| `\mbOPCSize` | `benchmark.json` | `mobilenet_v2/variants/ptq_ort_perchannel/size_mb` | MB | mobilenet_v2 ptq_ort_perchannel ukuran (ONNX: berkas; PyTorch: state_dict) |
| `\mbOPCSpA` | `benchmark.json` | `mobilenet_v2/variants/fp32/latency/t1_b1/median_ms / mobilenet_v2/variants/ptq_ort_perchannel/latency/t1_b1/median_ms` | x | mobilenet_v2 speedup ptq_ort_perchannel vs fp32, b1 1 thread |
| `\mbOPCSpT` | `benchmark.json` | `mobilenet_v2/variants/ptq_ort_perchannel/latency/t4_b32/throughput_img_s / mobilenet_v2/variants/fp32/latency/t4_b32/throughput_img_s` | x | mobilenet_v2 rasio throughput ptq_ort_perchannel vs fp32, b32 4 thread |
| `\mbOPCRRTop` | `onnx_verification.json` | `mobilenet_v2/variants/ptq_ort_perchannel_rr/onnx_top1` | % | mobilenet_v2 OPCRR akurasi uji top-1 |
| `\mbOPCRRDlt` | `onnx_verification.json` | `mbOPCRRTop - mbOFPTop` | pp | mobilenet_v2 OPCRR Delta = INT8 - FP32 runtime sama (negatif = turun; jangan memakai drop_vs_fp32 = FP32 - INT8) |
| `\mbOPCRRLatA` | `benchmark.json` | `mobilenet_v2/variants/ptq_ort_perchannel_rr/latency/t1_b1/median_ms` | ms | mobilenet_v2 ptq_ort_perchannel_rr b1 1 thread median |
| `\mbOPCRRLatAp` | `benchmark.json` | `mobilenet_v2/variants/ptq_ort_perchannel_rr/latency/t1_b1/p90_ms` | ms | mobilenet_v2 ptq_ort_perchannel_rr b1 1 thread p90 |
| `\mbOPCRRLatB` | `benchmark.json` | `mobilenet_v2/variants/ptq_ort_perchannel_rr/latency/t4_b1/median_ms` | ms | mobilenet_v2 ptq_ort_perchannel_rr b1 4 thread median |
| `\mbOPCRRThr` | `benchmark.json` | `mobilenet_v2/variants/ptq_ort_perchannel_rr/latency/t4_b32/throughput_img_s` | citra/s | mobilenet_v2 ptq_ort_perchannel_rr b32 4 thread throughput |
| `\mbOPCRRSize` | `benchmark.json` | `mobilenet_v2/variants/ptq_ort_perchannel_rr/size_mb` | MB | mobilenet_v2 ptq_ort_perchannel_rr ukuran (ONNX: berkas; PyTorch: state_dict) |
| `\mbOPCRRSpA` | `benchmark.json` | `mobilenet_v2/variants/fp32/latency/t1_b1/median_ms / mobilenet_v2/variants/ptq_ort_perchannel_rr/latency/t1_b1/median_ms` | x | mobilenet_v2 speedup ptq_ort_perchannel_rr vs fp32, b1 1 thread |
| `\mbOPCRRSpT` | `benchmark.json` | `mobilenet_v2/variants/ptq_ort_perchannel_rr/latency/t4_b32/throughput_img_s / mobilenet_v2/variants/fp32/latency/t4_b32/throughput_img_s` | x | mobilenet_v2 rasio throughput ptq_ort_perchannel_rr vs fp32, b32 4 thread |
| `\mbOPTTop` | `onnx_verification.json` | `mobilenet_v2/variants/ptq_ort_pertensor/onnx_top1` | % | mobilenet_v2 OPT akurasi uji top-1 |
| `\mbOPTDlt` | `onnx_verification.json` | `mbOPTTop - mbOFPTop` | pp | mobilenet_v2 OPT Delta = INT8 - FP32 runtime sama (negatif = turun; jangan memakai drop_vs_fp32 = FP32 - INT8) |
| `\mbOPTLatA` | `benchmark.json` | `mobilenet_v2/variants/ptq_ort_pertensor/latency/t1_b1/median_ms` | ms | mobilenet_v2 ptq_ort_pertensor b1 1 thread median |
| `\mbOPTLatAp` | `benchmark.json` | `mobilenet_v2/variants/ptq_ort_pertensor/latency/t1_b1/p90_ms` | ms | mobilenet_v2 ptq_ort_pertensor b1 1 thread p90 |
| `\mbOPTLatB` | `benchmark.json` | `mobilenet_v2/variants/ptq_ort_pertensor/latency/t4_b1/median_ms` | ms | mobilenet_v2 ptq_ort_pertensor b1 4 thread median |
| `\mbOPTThr` | `benchmark.json` | `mobilenet_v2/variants/ptq_ort_pertensor/latency/t4_b32/throughput_img_s` | citra/s | mobilenet_v2 ptq_ort_pertensor b32 4 thread throughput |
| `\mbOPTSize` | `benchmark.json` | `mobilenet_v2/variants/ptq_ort_pertensor/size_mb` | MB | mobilenet_v2 ptq_ort_pertensor ukuran (ONNX: berkas; PyTorch: state_dict) |
| `\mbOPTSpA` | `benchmark.json` | `mobilenet_v2/variants/fp32/latency/t1_b1/median_ms / mobilenet_v2/variants/ptq_ort_pertensor/latency/t1_b1/median_ms` | x | mobilenet_v2 speedup ptq_ort_pertensor vs fp32, b1 1 thread |
| `\mbOPTSpT` | `benchmark.json` | `mobilenet_v2/variants/ptq_ort_pertensor/latency/t4_b32/throughput_img_s / mobilenet_v2/variants/fp32/latency/t4_b32/throughput_img_s` | x | mobilenet_v2 rasio throughput ptq_ort_pertensor vs fp32, b32 4 thread |
| `\mbOQPCTop` | `onnx_verification.json` | `mobilenet_v2/variants/qat_torch_perchannel/onnx_top1` | % | mobilenet_v2 OQPC akurasi uji top-1 |
| `\mbOQPCDlt` | `onnx_verification.json` | `mbOQPCTop - mbOFPTop` | pp | mobilenet_v2 OQPC Delta = INT8 - FP32 runtime sama (negatif = turun; jangan memakai drop_vs_fp32 = FP32 - INT8) |
| `\mbOQPCLatA` | `benchmark.json` | `mobilenet_v2/variants/qat_torch_perchannel/latency/t1_b1/median_ms` | ms | mobilenet_v2 qat_torch_perchannel b1 1 thread median |
| `\mbOQPCLatAp` | `benchmark.json` | `mobilenet_v2/variants/qat_torch_perchannel/latency/t1_b1/p90_ms` | ms | mobilenet_v2 qat_torch_perchannel b1 1 thread p90 |
| `\mbOQPCLatB` | `benchmark.json` | `mobilenet_v2/variants/qat_torch_perchannel/latency/t4_b1/median_ms` | ms | mobilenet_v2 qat_torch_perchannel b1 4 thread median |
| `\mbOQPCThr` | `benchmark.json` | `mobilenet_v2/variants/qat_torch_perchannel/latency/t4_b32/throughput_img_s` | citra/s | mobilenet_v2 qat_torch_perchannel b32 4 thread throughput |
| `\mbOQPCSize` | `benchmark.json` | `mobilenet_v2/variants/qat_torch_perchannel/size_mb` | MB | mobilenet_v2 qat_torch_perchannel ukuran (ONNX: berkas; PyTorch: state_dict) |
| `\mbOQPCSpA` | `benchmark.json` | `mobilenet_v2/variants/fp32/latency/t1_b1/median_ms / mobilenet_v2/variants/qat_torch_perchannel/latency/t1_b1/median_ms` | x | mobilenet_v2 speedup qat_torch_perchannel vs fp32, b1 1 thread |
| `\mbOQPCSpT` | `benchmark.json` | `mobilenet_v2/variants/qat_torch_perchannel/latency/t4_b32/throughput_img_s / mobilenet_v2/variants/fp32/latency/t4_b32/throughput_img_s` | x | mobilenet_v2 rasio throughput qat_torch_perchannel vs fp32, b32 4 thread |
| `\mbOQPTTop` | `onnx_verification.json` | `mobilenet_v2/variants/qat_torch_pertensor/onnx_top1` | % | mobilenet_v2 OQPT akurasi uji top-1 |
| `\mbOQPTDlt` | `onnx_verification.json` | `mbOQPTTop - mbOFPTop` | pp | mobilenet_v2 OQPT Delta = INT8 - FP32 runtime sama (negatif = turun; jangan memakai drop_vs_fp32 = FP32 - INT8) |
| `\mbOQPTLatA` | `benchmark.json` | `mobilenet_v2/variants/qat_torch_pertensor/latency/t1_b1/median_ms` | ms | mobilenet_v2 qat_torch_pertensor b1 1 thread median |
| `\mbOQPTLatAp` | `benchmark.json` | `mobilenet_v2/variants/qat_torch_pertensor/latency/t1_b1/p90_ms` | ms | mobilenet_v2 qat_torch_pertensor b1 1 thread p90 |
| `\mbOQPTLatB` | `benchmark.json` | `mobilenet_v2/variants/qat_torch_pertensor/latency/t4_b1/median_ms` | ms | mobilenet_v2 qat_torch_pertensor b1 4 thread median |
| `\mbOQPTThr` | `benchmark.json` | `mobilenet_v2/variants/qat_torch_pertensor/latency/t4_b32/throughput_img_s` | citra/s | mobilenet_v2 qat_torch_pertensor b32 4 thread throughput |
| `\mbOQPTSize` | `benchmark.json` | `mobilenet_v2/variants/qat_torch_pertensor/size_mb` | MB | mobilenet_v2 qat_torch_pertensor ukuran (ONNX: berkas; PyTorch: state_dict) |
| `\mbOQPTSpA` | `benchmark.json` | `mobilenet_v2/variants/fp32/latency/t1_b1/median_ms / mobilenet_v2/variants/qat_torch_pertensor/latency/t1_b1/median_ms` | x | mobilenet_v2 speedup qat_torch_pertensor vs fp32, b1 1 thread |
| `\mbOQPTSpT` | `benchmark.json` | `mobilenet_v2/variants/qat_torch_pertensor/latency/t4_b32/throughput_img_s / mobilenet_v2/variants/fp32/latency/t4_b32/throughput_img_s` | x | mobilenet_v2 rasio throughput qat_torch_pertensor vs fp32, b32 4 thread |
| `\rnOFPErr` | `onnx_verification.json` | `100 - rnOFPTop` | pp | resnet18 laju galat FP32 ORT E = 100 - Acc |
| `\rnOQPTRelErr` | `onnx_verification.json` | `rnOFPTop - rnOQPTTop / rnOFPErr * 100` | % | resnet18 H1(ii): kenaikan galat relatif QAT-pt = (E_INT8 - E_FP32)/E_FP32 |
| `\rnTPTDrop` | `ptq_resnet18.json` | `rnTFPTop - rnTPTTop` | pp | resnet18 penurunan PTQ-pt PyTorch (positif = turun) |
| `\rnGapPT` | `ptq_resnet18.json` | `rnTQPTTop - rnTPTTop` | pp | resnet18 H2a: G = Delta_QAT-pt - Delta_PTQ-pt (PyTorch) |
| `\rnGapFrac` | `ptq_resnet18.json` | `rnGapPT / rnTPTDrop * 100` | % | resnet18 H2a: G sebagai persen penurunan PTQ-pt |
| `\rnTPTHDrop` | `ptq_resnet18.json` | `rnTFPTop - rnTPTHTop` | pp | resnet18 penurunan PTQ-pt-hist PyTorch (positif = turun) |
| `\rnGranRec` | `ptq_resnet18.json` | `rnTPCTop - rnTPTHTop` | pp | resnet18 H2b(i): Delta_PTQ-pc - Delta_PTQ-pt-hist |
| `\rnGranFrac` | `ptq_resnet18.json` | `rnGranRec / rnTPTHDrop * 100` | % | resnet18 H2b(i): pemulihan granularitas sebagai persen |
| `\rnOQPTSpCons` | `benchmark.json` | `rnOFPLatA / rnOQPTLatAp` | x | resnet18 H3: Sp konservatif = median FP32 / p90 QAT-pt (b1 1T) |
| `\rnFqGapPT` | `qat_resnet18_pertensor.json` | `rnTQPTTop - rnQATfqPT` | pp | resnet18 H4(ii): akurasi INT8 - graf tersimulasi (QAT-pt, PyTorch) |
| `\mbOFPErr` | `onnx_verification.json` | `100 - mbOFPTop` | pp | mobilenet_v2 laju galat FP32 ORT E = 100 - Acc |
| `\mbOQPTRelErr` | `onnx_verification.json` | `mbOFPTop - mbOQPTTop / mbOFPErr * 100` | % | mobilenet_v2 H1(ii): kenaikan galat relatif QAT-pt = (E_INT8 - E_FP32)/E_FP32 |
| `\mbTPTDrop` | `ptq_mobilenet_v2.json` | `mbTFPTop - mbTPTTop` | pp | mobilenet_v2 penurunan PTQ-pt PyTorch (positif = turun) |
| `\mbGapPT` | `ptq_mobilenet_v2.json` | `mbTQPTTop - mbTPTTop` | pp | mobilenet_v2 H2a: G = Delta_QAT-pt - Delta_PTQ-pt (PyTorch) |
| `\mbGapFrac` | `ptq_mobilenet_v2.json` | `mbGapPT / mbTPTDrop * 100` | % | mobilenet_v2 H2a: G sebagai persen penurunan PTQ-pt |
| `\mbTPTHDrop` | `ptq_mobilenet_v2.json` | `mbTFPTop - mbTPTHTop` | pp | mobilenet_v2 penurunan PTQ-pt-hist PyTorch (positif = turun) |
| `\mbGranRec` | `ptq_mobilenet_v2.json` | `mbTPCTop - mbTPTHTop` | pp | mobilenet_v2 H2b(i): Delta_PTQ-pc - Delta_PTQ-pt-hist |
| `\mbGranFrac` | `ptq_mobilenet_v2.json` | `mbGranRec / mbTPTHDrop * 100` | % | mobilenet_v2 H2b(i): pemulihan granularitas sebagai persen |
| `\mbOQPTSpCons` | `benchmark.json` | `mbOFPLatA / mbOQPTLatAp` | x | mobilenet_v2 H3: Sp konservatif = median FP32 / p90 QAT-pt (b1 1T) |
| `\mbFqGapPT` | `qat_mobilenet_v2_pertensor.json` | `mbTQPTTop - mbQATfqPT` | pp | mobilenet_v2 H4(ii): akurasi INT8 - graf tersimulasi (QAT-pt, PyTorch) |
| `\rnVerFPDiff` | `onnx_verification.json` | `resnet18/variants/fp32/max_abs_diff` |  | resnet18 FP32 ONNX maks |selisih logit| vs PyTorch |
| `\rnVerFPAgree` | `onnx_verification.json` | `resnet18/variants/fp32/top1_agreement` | % | resnet18 FP32 ONNX kecocokan top-1 vs PyTorch |
| `\rnVerQPTAgree` | `onnx_verification.json` | `resnet18/variants/qat_torch_pertensor/top1_agreement` | % | resnet18 QAT-pt ONNX kecocokan top-1 vs QAT-pt PyTorch |
| `\rnVerQPTfconv` | `onnx_verification.json` | `resnet18/variants/qat_torch_pertensor/float_conv_nodes` |  | resnet18 QAT-pt ONNX: jumlah Conv float (syarat H3 = 0) |
| `\rnVerFQfconv` | `onnx_verification.json` | `resnet18/variants/qat_fakequant_pertensor/float_conv_nodes` |  | resnet18 graf QAT tersimulasi: jumlah Conv float |
| `\rnVerPCnodes` | `onnx_verification.json` | `resnet18/variants/ptq_ort_perchannel/int8_kernel_nodes` |  | resnet18 PTQ-pc ORT: simpul kernel INT8 setelah optimasi |
| `\rnVerPCfconv` | `onnx_verification.json` | `resnet18/variants/ptq_ort_perchannel/float_conv_nodes` |  | resnet18 PTQ-pc ORT: Conv float tersisa |
| `\rnVerTorchPCAgree` | `onnx_verification.json` | `resnet18/variants/ptq_torch_perchannel/top1_agreement` | % | resnet18 PTQ-pc PyTorch diekspor ke QDQ: kecocokan top-1 vs model PyTorch asal (uji galat ekspor) |
| `\rnVerOrtTorchAgree` | `onnx_verification.json` | `resnet18/variants/ptq_ort_perchannel/agreement_vs_torch_ptq_same_scheme` | % | resnet18 kecocokan top-1 PTQ-pc ORT vs PTQ-pc PyTorch |
| `\mbVerFPDiff` | `onnx_verification.json` | `mobilenet_v2/variants/fp32/max_abs_diff` |  | mobilenet_v2 FP32 ONNX maks |selisih logit| vs PyTorch |
| `\mbVerFPAgree` | `onnx_verification.json` | `mobilenet_v2/variants/fp32/top1_agreement` | % | mobilenet_v2 FP32 ONNX kecocokan top-1 vs PyTorch |
| `\mbVerQPTAgree` | `onnx_verification.json` | `mobilenet_v2/variants/qat_torch_pertensor/top1_agreement` | % | mobilenet_v2 QAT-pt ONNX kecocokan top-1 vs QAT-pt PyTorch |
| `\mbVerQPTfconv` | `onnx_verification.json` | `mobilenet_v2/variants/qat_torch_pertensor/float_conv_nodes` |  | mobilenet_v2 QAT-pt ONNX: jumlah Conv float (syarat H3 = 0) |
| `\mbVerFQfconv` | `onnx_verification.json` | `mobilenet_v2/variants/qat_fakequant_pertensor/float_conv_nodes` |  | mobilenet_v2 graf QAT tersimulasi: jumlah Conv float |
| `\mbVerPCnodes` | `onnx_verification.json` | `mobilenet_v2/variants/ptq_ort_perchannel/int8_kernel_nodes` |  | mobilenet_v2 PTQ-pc ORT: simpul kernel INT8 setelah optimasi |
| `\mbVerPCfconv` | `onnx_verification.json` | `mobilenet_v2/variants/ptq_ort_perchannel/float_conv_nodes` |  | mobilenet_v2 PTQ-pc ORT: Conv float tersisa |
| `\mbVerTorchPCAgree` | `onnx_verification.json` | `mobilenet_v2/variants/ptq_torch_perchannel/top1_agreement` | % | mobilenet_v2 PTQ-pc PyTorch diekspor ke QDQ: kecocokan top-1 vs model PyTorch asal (uji galat ekspor) |
| `\mbVerOrtTorchAgree` | `onnx_verification.json` | `mobilenet_v2/variants/ptq_ort_perchannel/agreement_vs_torch_ptq_same_scheme` | % | mobilenet_v2 kecocokan top-1 PTQ-pc ORT vs PTQ-pc PyTorch |
| `\qatRawErr` | `onnx_verification.json` | `resnet18/variants/qat_fq_raw_perchannel/error` | teks | galat ekspor naif graf QAT (diharapkan gagal) |
| `\rnCalFP` | `ablation_calibration_resnet18.json` | `fp32_top1` | % | resnet18 FP32 pada subset evaluasi ablasi kalibrasi |
| `\rnCalN` | `ablation_calibration_resnet18.json` | `n_eval` |  | resnet18 jumlah citra evaluasi ablasi (cek eval_split = val) |
| `\rnCalOnePc` | `ablation_calibration_resnet18.json` | `results/perchannel[0]/top1  (calib_batches=1)` | % | resnet18 PTQ perchannel kalibrasi 1 batch x 32 citra, akurasi val di luar citra kalibrasi |
| `\rnCalOnePt` | `ablation_calibration_resnet18.json` | `results/pertensor[0]/top1  (calib_batches=1)` | % | resnet18 PTQ pertensor kalibrasi 1 batch x 32 citra, akurasi val di luar citra kalibrasi |
| `\rnCalFourPc` | `ablation_calibration_resnet18.json` | `results/perchannel[1]/top1  (calib_batches=4)` | % | resnet18 PTQ perchannel kalibrasi 4 batch x 32 citra, akurasi val di luar citra kalibrasi |
| `\rnCalFourPt` | `ablation_calibration_resnet18.json` | `results/pertensor[1]/top1  (calib_batches=4)` | % | resnet18 PTQ pertensor kalibrasi 4 batch x 32 citra, akurasi val di luar citra kalibrasi |
| `\rnCalSixteenPc` | `ablation_calibration_resnet18.json` | `results/perchannel[2]/top1  (calib_batches=16)` | % | resnet18 PTQ perchannel kalibrasi 16 batch x 32 citra, akurasi val di luar citra kalibrasi |
| `\rnCalSixteenPt` | `ablation_calibration_resnet18.json` | `results/pertensor[2]/top1  (calib_batches=16)` | % | resnet18 PTQ pertensor kalibrasi 16 batch x 32 citra, akurasi val di luar citra kalibrasi |
| `\rnCalSixtyfourPc` | `ablation_calibration_resnet18.json` | `results/perchannel[3]/top1  (calib_batches=64)` | % | resnet18 PTQ perchannel kalibrasi 64 batch x 32 citra, akurasi val di luar citra kalibrasi |
| `\rnCalSixtyfourPt` | `ablation_calibration_resnet18.json` | `results/pertensor[3]/top1  (calib_batches=64)` | % | resnet18 PTQ pertensor kalibrasi 64 batch x 32 citra, akurasi val di luar citra kalibrasi |
| `\mbCalFP` | `ablation_calibration_mobilenet_v2.json` | `fp32_top1` | % | mobilenet_v2 FP32 pada subset evaluasi ablasi kalibrasi |
| `\mbCalN` | `ablation_calibration_mobilenet_v2.json` | `n_eval` |  | mobilenet_v2 jumlah citra evaluasi ablasi (cek eval_split = val) |
| `\mbCalOnePc` | `ablation_calibration_mobilenet_v2.json` | `results/perchannel[0]/top1  (calib_batches=1)` | % | mobilenet_v2 PTQ perchannel kalibrasi 1 batch x 32 citra, akurasi val di luar citra kalibrasi |
| `\mbCalOnePt` | `ablation_calibration_mobilenet_v2.json` | `results/pertensor[0]/top1  (calib_batches=1)` | % | mobilenet_v2 PTQ pertensor kalibrasi 1 batch x 32 citra, akurasi val di luar citra kalibrasi |
| `\mbCalFourPc` | `ablation_calibration_mobilenet_v2.json` | `results/perchannel[1]/top1  (calib_batches=4)` | % | mobilenet_v2 PTQ perchannel kalibrasi 4 batch x 32 citra, akurasi val di luar citra kalibrasi |
| `\mbCalFourPt` | `ablation_calibration_mobilenet_v2.json` | `results/pertensor[1]/top1  (calib_batches=4)` | % | mobilenet_v2 PTQ pertensor kalibrasi 4 batch x 32 citra, akurasi val di luar citra kalibrasi |
| `\mbCalSixteenPc` | `ablation_calibration_mobilenet_v2.json` | `results/perchannel[2]/top1  (calib_batches=16)` | % | mobilenet_v2 PTQ perchannel kalibrasi 16 batch x 32 citra, akurasi val di luar citra kalibrasi |
| `\mbCalSixteenPt` | `ablation_calibration_mobilenet_v2.json` | `results/pertensor[2]/top1  (calib_batches=16)` | % | mobilenet_v2 PTQ pertensor kalibrasi 16 batch x 32 citra, akurasi val di luar citra kalibrasi |
| `\mbCalSixtyfourPc` | `ablation_calibration_mobilenet_v2.json` | `results/perchannel[3]/top1  (calib_batches=64)` | % | mobilenet_v2 PTQ perchannel kalibrasi 64 batch x 32 citra, akurasi val di luar citra kalibrasi |
| `\mbCalSixtyfourPt` | `ablation_calibration_mobilenet_v2.json` | `results/pertensor[3]/top1  (calib_batches=64)` | % | mobilenet_v2 PTQ pertensor kalibrasi 64 batch x 32 citra, akurasi val di luar citra kalibrasi |
| `\rnSensDlt` | `sensitivity_resnet18.json` | `schemes/pertensor/drop_pp * -1` | pp | resnet18 Delta PTQ-pt pada subset val 2.000 = INT8 - FP32 (negatif = turun; drop_pp di kode bertanda terbalik) |
| `\rnSensAName` | `sensitivity_resnet18.json` | `schemes/pertensor/top5_sensitive[0]/layer` | teks | resnet18 lapisan dengan pemulihan terbesar ke-1 |
| `\rnSensAKind` | `sensitivity_resnet18.json` | `schemes/pertensor/top5_sensitive[0]/kind` | teks | resnet18 jenis lapisan ke-1 (conv/pointwise/depthwise/linear) |
| `\rnSensAAsq` | `sensitivity_resnet18.json` | `schemes/pertensor/top5_sensitive[0]/act_sqnr_db` | dB | resnet18 SQNR aktivasi kumulatif lapisan ke-1 |
| `\rnSensAWsq` | `sensitivity_resnet18.json` | `schemes/pertensor/top5_sensitive[0]/w_sqnr_pertensor_db` | dB | resnet18 SQNR bobot per-tensor lapisan ke-1 |
| `\rnSensALev` | `sensitivity_resnet18.json` | `schemes/pertensor/top5_sensitive[0]/levels_median_ch_pertensor` |  | resnet18 level kanal median lapisan ke-1 (H2b-ii) |
| `\rnSensARec` | `sensitivity_resnet18.json` | `schemes/pertensor/top5_sensitive[0]/recovery_pp` | pp | resnet18 pemulihan akurasi val bila lapisan ke-1 FP32 |
| `\rnSensBName` | `sensitivity_resnet18.json` | `schemes/pertensor/top5_sensitive[1]/layer` | teks | resnet18 lapisan dengan pemulihan terbesar ke-2 |
| `\rnSensBKind` | `sensitivity_resnet18.json` | `schemes/pertensor/top5_sensitive[1]/kind` | teks | resnet18 jenis lapisan ke-2 (conv/pointwise/depthwise/linear) |
| `\rnSensBAsq` | `sensitivity_resnet18.json` | `schemes/pertensor/top5_sensitive[1]/act_sqnr_db` | dB | resnet18 SQNR aktivasi kumulatif lapisan ke-2 |
| `\rnSensBWsq` | `sensitivity_resnet18.json` | `schemes/pertensor/top5_sensitive[1]/w_sqnr_pertensor_db` | dB | resnet18 SQNR bobot per-tensor lapisan ke-2 |
| `\rnSensBLev` | `sensitivity_resnet18.json` | `schemes/pertensor/top5_sensitive[1]/levels_median_ch_pertensor` |  | resnet18 level kanal median lapisan ke-2 (H2b-ii) |
| `\rnSensBRec` | `sensitivity_resnet18.json` | `schemes/pertensor/top5_sensitive[1]/recovery_pp` | pp | resnet18 pemulihan akurasi val bila lapisan ke-2 FP32 |
| `\rnSensCName` | `sensitivity_resnet18.json` | `schemes/pertensor/top5_sensitive[2]/layer` | teks | resnet18 lapisan dengan pemulihan terbesar ke-3 |
| `\rnSensCKind` | `sensitivity_resnet18.json` | `schemes/pertensor/top5_sensitive[2]/kind` | teks | resnet18 jenis lapisan ke-3 (conv/pointwise/depthwise/linear) |
| `\rnSensCAsq` | `sensitivity_resnet18.json` | `schemes/pertensor/top5_sensitive[2]/act_sqnr_db` | dB | resnet18 SQNR aktivasi kumulatif lapisan ke-3 |
| `\rnSensCWsq` | `sensitivity_resnet18.json` | `schemes/pertensor/top5_sensitive[2]/w_sqnr_pertensor_db` | dB | resnet18 SQNR bobot per-tensor lapisan ke-3 |
| `\rnSensCLev` | `sensitivity_resnet18.json` | `schemes/pertensor/top5_sensitive[2]/levels_median_ch_pertensor` |  | resnet18 level kanal median lapisan ke-3 (H2b-ii) |
| `\rnSensCRec` | `sensitivity_resnet18.json` | `schemes/pertensor/top5_sensitive[2]/recovery_pp` | pp | resnet18 pemulihan akurasi val bila lapisan ke-3 FP32 |
| `\rnSpearman` | `sensitivity_resnet18.json` | `schemes/pertensor/spearman_wsqnr_recovery` |  | resnet18 korelasi Spearman SQNR bobot per-tensor vs pemulihan |
| `\rnLevConv` | `sensitivity_resnet18.json` | `schemes/pertensor/mean_by_kind/conv/levels_median_ch_pertensor` |  | resnet18 rata-rata level kanal median, konvolusi biasa |
| `\rnLevPw` | `sensitivity_resnet18.json` | `schemes/pertensor/mean_by_kind/pointwise/levels_median_ch_pertensor` |  | resnet18 rata-rata level kanal median, pointwise |
| `\rnWsqConvPT` | `sensitivity_resnet18.json` | `schemes/pertensor/mean_by_kind/conv/w_sqnr_pertensor_db` | dB | resnet18 SQNR bobot per-tensor, konvolusi biasa |
| `\rnWsqConvPC` | `sensitivity_resnet18.json` | `schemes/pertensor/mean_by_kind/conv/w_sqnr_perchannel_db` | dB | resnet18 SQNR bobot per-channel, konvolusi biasa |
| `\mbSensDlt` | `sensitivity_mobilenet_v2.json` | `schemes/pertensor/drop_pp * -1` | pp | mobilenet_v2 Delta PTQ-pt pada subset val 2.000 = INT8 - FP32 (negatif = turun; drop_pp di kode bertanda terbalik) |
| `\mbSensAName` | `sensitivity_mobilenet_v2.json` | `schemes/pertensor/top5_sensitive[0]/layer` | teks | mobilenet_v2 lapisan dengan pemulihan terbesar ke-1 |
| `\mbSensAKind` | `sensitivity_mobilenet_v2.json` | `schemes/pertensor/top5_sensitive[0]/kind` | teks | mobilenet_v2 jenis lapisan ke-1 (conv/pointwise/depthwise/linear) |
| `\mbSensAAsq` | `sensitivity_mobilenet_v2.json` | `schemes/pertensor/top5_sensitive[0]/act_sqnr_db` | dB | mobilenet_v2 SQNR aktivasi kumulatif lapisan ke-1 |
| `\mbSensAWsq` | `sensitivity_mobilenet_v2.json` | `schemes/pertensor/top5_sensitive[0]/w_sqnr_pertensor_db` | dB | mobilenet_v2 SQNR bobot per-tensor lapisan ke-1 |
| `\mbSensALev` | `sensitivity_mobilenet_v2.json` | `schemes/pertensor/top5_sensitive[0]/levels_median_ch_pertensor` |  | mobilenet_v2 level kanal median lapisan ke-1 (H2b-ii) |
| `\mbSensARec` | `sensitivity_mobilenet_v2.json` | `schemes/pertensor/top5_sensitive[0]/recovery_pp` | pp | mobilenet_v2 pemulihan akurasi val bila lapisan ke-1 FP32 |
| `\mbSensBName` | `sensitivity_mobilenet_v2.json` | `schemes/pertensor/top5_sensitive[1]/layer` | teks | mobilenet_v2 lapisan dengan pemulihan terbesar ke-2 |
| `\mbSensBKind` | `sensitivity_mobilenet_v2.json` | `schemes/pertensor/top5_sensitive[1]/kind` | teks | mobilenet_v2 jenis lapisan ke-2 (conv/pointwise/depthwise/linear) |
| `\mbSensBAsq` | `sensitivity_mobilenet_v2.json` | `schemes/pertensor/top5_sensitive[1]/act_sqnr_db` | dB | mobilenet_v2 SQNR aktivasi kumulatif lapisan ke-2 |
| `\mbSensBWsq` | `sensitivity_mobilenet_v2.json` | `schemes/pertensor/top5_sensitive[1]/w_sqnr_pertensor_db` | dB | mobilenet_v2 SQNR bobot per-tensor lapisan ke-2 |
| `\mbSensBLev` | `sensitivity_mobilenet_v2.json` | `schemes/pertensor/top5_sensitive[1]/levels_median_ch_pertensor` |  | mobilenet_v2 level kanal median lapisan ke-2 (H2b-ii) |
| `\mbSensBRec` | `sensitivity_mobilenet_v2.json` | `schemes/pertensor/top5_sensitive[1]/recovery_pp` | pp | mobilenet_v2 pemulihan akurasi val bila lapisan ke-2 FP32 |
| `\mbSensCName` | `sensitivity_mobilenet_v2.json` | `schemes/pertensor/top5_sensitive[2]/layer` | teks | mobilenet_v2 lapisan dengan pemulihan terbesar ke-3 |
| `\mbSensCKind` | `sensitivity_mobilenet_v2.json` | `schemes/pertensor/top5_sensitive[2]/kind` | teks | mobilenet_v2 jenis lapisan ke-3 (conv/pointwise/depthwise/linear) |
| `\mbSensCAsq` | `sensitivity_mobilenet_v2.json` | `schemes/pertensor/top5_sensitive[2]/act_sqnr_db` | dB | mobilenet_v2 SQNR aktivasi kumulatif lapisan ke-3 |
| `\mbSensCWsq` | `sensitivity_mobilenet_v2.json` | `schemes/pertensor/top5_sensitive[2]/w_sqnr_pertensor_db` | dB | mobilenet_v2 SQNR bobot per-tensor lapisan ke-3 |
| `\mbSensCLev` | `sensitivity_mobilenet_v2.json` | `schemes/pertensor/top5_sensitive[2]/levels_median_ch_pertensor` |  | mobilenet_v2 level kanal median lapisan ke-3 (H2b-ii) |
| `\mbSensCRec` | `sensitivity_mobilenet_v2.json` | `schemes/pertensor/top5_sensitive[2]/recovery_pp` | pp | mobilenet_v2 pemulihan akurasi val bila lapisan ke-3 FP32 |
| `\mbSpearman` | `sensitivity_mobilenet_v2.json` | `schemes/pertensor/spearman_wsqnr_recovery` |  | mobilenet_v2 korelasi Spearman SQNR bobot per-tensor vs pemulihan |
| `\mbLevConv` | `sensitivity_mobilenet_v2.json` | `schemes/pertensor/mean_by_kind/conv/levels_median_ch_pertensor` |  | mobilenet_v2 rata-rata level kanal median, konvolusi biasa |
| `\mbLevPw` | `sensitivity_mobilenet_v2.json` | `schemes/pertensor/mean_by_kind/pointwise/levels_median_ch_pertensor` |  | mobilenet_v2 rata-rata level kanal median, pointwise |
| `\mbWsqConvPT` | `sensitivity_mobilenet_v2.json` | `schemes/pertensor/mean_by_kind/conv/w_sqnr_pertensor_db` | dB | mobilenet_v2 SQNR bobot per-tensor, konvolusi biasa |
| `\mbWsqConvPC` | `sensitivity_mobilenet_v2.json` | `schemes/pertensor/mean_by_kind/conv/w_sqnr_perchannel_db` | dB | mobilenet_v2 SQNR bobot per-channel, konvolusi biasa |
| `\mbLevDw` | `sensitivity_mobilenet_v2.json` | `schemes/pertensor/mean_by_kind/depthwise/levels_median_ch_pertensor` |  | MobileNetV2 rata-rata level kanal median, depthwise |
| `\mbDwFrac` | `sensitivity_mobilenet_v2.json` | `schemes/pertensor/mean_by_kind/depthwise/frac_ch_below_8_levels_pertensor * 100` | % | MobileNetV2 rata-rata persen kanal depthwise dengan < 8 level |
| `\mbWsqDwPT` | `sensitivity_mobilenet_v2.json` | `schemes/pertensor/mean_by_kind/depthwise/w_sqnr_pertensor_db` | dB | MobileNetV2 SQNR bobot per-tensor, depthwise |
| `\mbWsqDwPC` | `sensitivity_mobilenet_v2.json` | `schemes/pertensor/mean_by_kind/depthwise/w_sqnr_perchannel_db` | dB | MobileNetV2 SQNR bobot per-channel, depthwise |
| `\iaM` | `intarith_check.json` | `resnet18/schemes/pertensor/layer1.0.conv1/M_example` |  | ResNet-18 PTQ-pt layer1.0.conv1: pengali real M |
| `\iaMzero` | `intarith_check.json` | `resnet18/schemes/pertensor/layer1.0.conv1/M0_example` |  | ResNet-18 PTQ-pt layer1.0.conv1: M0 (Q31, int32) |
| `\iaShift` | `intarith_check.json` | `resnet18/schemes/pertensor/layer1.0.conv1/n_shift_example` |  | ResNet-18 PTQ-pt layer1.0.conv1: geser kanan n |
| `\iaCount` | `intarith_check.json` | `resnet18/schemes/pertensor/layer1.0.conv1/n_outputs` |  | ResNet-18 PTQ-pt layer1.0.conv1: jumlah elemen keluaran |
| `\iaExact` | `intarith_check.json` | `resnet18/schemes/pertensor/layer1.0.conv1/intonly_vs_pytorch_exact_frac * 100` | % | ResNet-18 PTQ-pt layer1.0.conv1: persen keluaran integer identik dengan PyTorch |
| `\iaMaxLSB` | `intarith_check.json` | `resnet18/schemes/pertensor/layer1.0.conv1/intonly_vs_pytorch_max_lsb` | LSB | ResNet-18 PTQ-pt layer1.0.conv1: selisih maksimum |
| `\iaFloatExact` | `intarith_check.json` | `resnet18/schemes/pertensor/layer1.0.conv1/floatreq_vs_pytorch_exact_frac * 100` | % | ResNet-18 PTQ-pt layer1.0.conv1: persen identik bila requantization float |
| `\iaIntFloat` | `intarith_check.json` | `resnet18/schemes/pertensor/layer1.0.conv1/intonly_vs_floatreq_exact_frac * 100` | % | ResNet-18 PTQ-pt layer1.0.conv1: persen jalur integer identik dengan referensi float |
| `\iaAccFrac` | `intarith_check.json` | `resnet18/schemes/pertensor/layer1.0.conv1/acc_abs_max_frac_of_int32` |  | ResNet-18 PTQ-pt layer1.0.conv1: |akumulator| maks / batas int32 |
| `\iaEqSeven` | `intarith_check.json` | `resnet18/schemes/pertensor/layer1.0.conv1/eq7_expanded_equals_direct` |  | ResNet-18 PTQ-pt layer1.0.conv1: ekspansi Pers. (7)-(8) identik dengan bentuk langsung |
| `\iaMrangeLo` | `intarith_check.json` | `resnet18/schemes/perchannel/layer1.0.conv1/M_range[0]` |  | ResNet-18 PTQ-pc layer1.0.conv1: M minimum antarkanal |
| `\iaMrangeHi` | `intarith_check.json` | `resnet18/schemes/perchannel/layer1.0.conv1/M_range[1]` |  | ResNet-18 PTQ-pc layer1.0.conv1: M maksimum antarkanal |
| `\iaRowAEx` | `intarith_check.json` | `resnet18/schemes/pertensor/layer1.0.conv1/intonly_vs_pytorch_exact_frac * 100` | % | resnet18 pertensor layer1.0.conv1: integer vs PyTorch identik |
| `\iaRowALsb` | `intarith_check.json` | `resnet18/schemes/pertensor/layer1.0.conv1/intonly_vs_pytorch_max_lsb` | LSB | resnet18 pertensor layer1.0.conv1: selisih maksimum |
| `\iaRowAFl` | `intarith_check.json` | `resnet18/schemes/pertensor/layer1.0.conv1/floatreq_vs_pytorch_exact_frac * 100` | % | resnet18 pertensor layer1.0.conv1: requant float vs PyTorch identik |
| `\iaRowBEx` | `intarith_check.json` | `resnet18/schemes/pertensor/fc/intonly_vs_pytorch_exact_frac * 100` | % | resnet18 pertensor fc: integer vs PyTorch identik |
| `\iaRowBLsb` | `intarith_check.json` | `resnet18/schemes/pertensor/fc/intonly_vs_pytorch_max_lsb` | LSB | resnet18 pertensor fc: selisih maksimum |
| `\iaRowBFl` | `intarith_check.json` | `resnet18/schemes/pertensor/fc/floatreq_vs_pytorch_exact_frac * 100` | % | resnet18 pertensor fc: requant float vs PyTorch identik |
| `\iaRowCEx` | `intarith_check.json` | `resnet18/schemes/perchannel/layer1.0.conv1/intonly_vs_pytorch_exact_frac * 100` | % | resnet18 perchannel layer1.0.conv1: integer vs PyTorch identik |
| `\iaRowCLsb` | `intarith_check.json` | `resnet18/schemes/perchannel/layer1.0.conv1/intonly_vs_pytorch_max_lsb` | LSB | resnet18 perchannel layer1.0.conv1: selisih maksimum |
| `\iaRowCFl` | `intarith_check.json` | `resnet18/schemes/perchannel/layer1.0.conv1/floatreq_vs_pytorch_exact_frac * 100` | % | resnet18 perchannel layer1.0.conv1: requant float vs PyTorch identik |
| `\iaRowDEx` | `intarith_check.json` | `resnet18/schemes/perchannel/fc/intonly_vs_pytorch_exact_frac * 100` | % | resnet18 perchannel fc: integer vs PyTorch identik |
| `\iaRowDLsb` | `intarith_check.json` | `resnet18/schemes/perchannel/fc/intonly_vs_pytorch_max_lsb` | LSB | resnet18 perchannel fc: selisih maksimum |
| `\iaRowDFl` | `intarith_check.json` | `resnet18/schemes/perchannel/fc/floatreq_vs_pytorch_exact_frac * 100` | % | resnet18 perchannel fc: requant float vs PyTorch identik |
| `\iaRowEEx` | `intarith_check.json` | `mobilenet_v2/schemes/pertensor/features.1.conv.0.0/intonly_vs_pytorch_exact_frac * 100` | % | mobilenet_v2 pertensor features.1.conv.0.0: integer vs PyTorch identik |
| `\iaRowELsb` | `intarith_check.json` | `mobilenet_v2/schemes/pertensor/features.1.conv.0.0/intonly_vs_pytorch_max_lsb` | LSB | mobilenet_v2 pertensor features.1.conv.0.0: selisih maksimum |
| `\iaRowEFl` | `intarith_check.json` | `mobilenet_v2/schemes/pertensor/features.1.conv.0.0/floatreq_vs_pytorch_exact_frac * 100` | % | mobilenet_v2 pertensor features.1.conv.0.0: requant float vs PyTorch identik |
| `\iaRowFEx` | `intarith_check.json` | `mobilenet_v2/schemes/pertensor/features.2.conv.1.0/intonly_vs_pytorch_exact_frac * 100` | % | mobilenet_v2 pertensor features.2.conv.1.0: integer vs PyTorch identik |
| `\iaRowFLsb` | `intarith_check.json` | `mobilenet_v2/schemes/pertensor/features.2.conv.1.0/intonly_vs_pytorch_max_lsb` | LSB | mobilenet_v2 pertensor features.2.conv.1.0: selisih maksimum |
| `\iaRowFFl` | `intarith_check.json` | `mobilenet_v2/schemes/pertensor/features.2.conv.1.0/floatreq_vs_pytorch_exact_frac * 100` | % | mobilenet_v2 pertensor features.2.conv.1.0: requant float vs PyTorch identik |
| `\iaRowGEx` | `intarith_check.json` | `mobilenet_v2/schemes/pertensor/classifier.1/intonly_vs_pytorch_exact_frac * 100` | % | mobilenet_v2 pertensor classifier.1: integer vs PyTorch identik |
| `\iaRowGLsb` | `intarith_check.json` | `mobilenet_v2/schemes/pertensor/classifier.1/intonly_vs_pytorch_max_lsb` | LSB | mobilenet_v2 pertensor classifier.1: selisih maksimum |
| `\iaRowGFl` | `intarith_check.json` | `mobilenet_v2/schemes/pertensor/classifier.1/floatreq_vs_pytorch_exact_frac * 100` | % | mobilenet_v2 pertensor classifier.1: requant float vs PyTorch identik |
| `\iaRowHEx` | `intarith_check.json` | `mobilenet_v2/schemes/perchannel/features.1.conv.0.0/intonly_vs_pytorch_exact_frac * 100` | % | mobilenet_v2 perchannel features.1.conv.0.0: integer vs PyTorch identik |
| `\iaRowHLsb` | `intarith_check.json` | `mobilenet_v2/schemes/perchannel/features.1.conv.0.0/intonly_vs_pytorch_max_lsb` | LSB | mobilenet_v2 perchannel features.1.conv.0.0: selisih maksimum |
| `\iaRowHFl` | `intarith_check.json` | `mobilenet_v2/schemes/perchannel/features.1.conv.0.0/floatreq_vs_pytorch_exact_frac * 100` | % | mobilenet_v2 perchannel features.1.conv.0.0: requant float vs PyTorch identik |
| `\iaRowIEx` | `intarith_check.json` | `mobilenet_v2/schemes/perchannel/features.2.conv.1.0/intonly_vs_pytorch_exact_frac * 100` | % | mobilenet_v2 perchannel features.2.conv.1.0: integer vs PyTorch identik |
| `\iaRowILsb` | `intarith_check.json` | `mobilenet_v2/schemes/perchannel/features.2.conv.1.0/intonly_vs_pytorch_max_lsb` | LSB | mobilenet_v2 perchannel features.2.conv.1.0: selisih maksimum |
| `\iaRowIFl` | `intarith_check.json` | `mobilenet_v2/schemes/perchannel/features.2.conv.1.0/floatreq_vs_pytorch_exact_frac * 100` | % | mobilenet_v2 perchannel features.2.conv.1.0: requant float vs PyTorch identik |
| `\iaRowJEx` | `intarith_check.json` | `mobilenet_v2/schemes/perchannel/classifier.1/intonly_vs_pytorch_exact_frac * 100` | % | mobilenet_v2 perchannel classifier.1: integer vs PyTorch identik |
| `\iaRowJLsb` | `intarith_check.json` | `mobilenet_v2/schemes/perchannel/classifier.1/intonly_vs_pytorch_max_lsb` | LSB | mobilenet_v2 perchannel classifier.1: selisih maksimum |
| `\iaRowJFl` | `intarith_check.json` | `mobilenet_v2/schemes/perchannel/classifier.1/floatreq_vs_pytorch_exact_frac * 100` | % | mobilenet_v2 perchannel classifier.1: requant float vs PyTorch identik |
| `\rnGpuFPthr` | `benchmark.json` | `resnet18/gpu_context/pytorch_cuda_fp32/b32/throughput_img_s` | citra/s | resnet18 GPU FP32 b32 |
| `\rnGpuHalfThr` | `benchmark.json` | `resnet18/gpu_context/pytorch_cuda_fp16/b32/throughput_img_s` | citra/s | resnet18 GPU FP16 b32 |
| `\mbGpuFPthr` | `benchmark.json` | `mobilenet_v2/gpu_context/pytorch_cuda_fp32/b32/throughput_img_s` | citra/s | mobilenet_v2 GPU FP32 b32 |
| `\mbGpuHalfThr` | `benchmark.json` | `mobilenet_v2/gpu_context/pytorch_cuda_fp16/b32/throughput_img_s` | citra/s | mobilenet_v2 GPU FP16 b32 |
| `\gpuIntErr` | `benchmark.json` | `resnet18/gpu_context/cuda_int8_probe/returncode_hex` | teks | kode keluar probe INT8 di CUDA |
