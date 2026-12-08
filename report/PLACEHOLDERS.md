# Placeholder dan asumsi laporan (report/main.tex)

Diperbarui oleh agen penulis laporan, 8 Des 2026 (putaran 6, validasi akhir pada repo 77f5323; lihat `reviews/INTEGRATION_LOG.md`). Semua angka
eksperimen di `main.tex` adalah makro dari `numbers.tex`. Di PDF, placeholder tampil merah sebagai nama makro (mode
pendek); untuk melihat `file: kunci`, ganti `\TBDshorttrue` dengan `\TBDshortfalse` di preamble. Daftar yang bisa
dibaca mesin: `placeholders.json` (struktur `known[]` + `placeholders[]`, dibaca `tools/fill_numbers.py`). Semua paragraf
yang bergantung pada hasil sudah ditulis ulang dengan angka run penuh (tidak ada lagi penanda `% REVISI-SETELAH-RUN`);
vonis H1–H4 mengikuti kriteria dan perubahan di `PREREG_2026-12-07.md`.

## Cara mengisi
1. `python src/run_all.py --stages train_fp32 --stop-on-fail`, periksa `results/sanity.json`, lalu
   `python src/run_all.py --resume --stop-on-fail` (run penuh terukur \runTotalH{} jam, dari `results/run_all_timing.json`), lalu
   `python tools/fill_numbers.py`. Hasilnya `report/numbers_filled.tex`, yang otomatis dipakai `main.tex` bila ada
   (jika tidak, `numbers.tex`). Jangan menyunting `numbers_filled.tex` dengan tangan.
2. `make_figures.py` menyalin PDF gambar laporan ke `report/figures/` (hanya hasil non-smoke): `accuracy_vs_latency`
   (Gbr. 2), lalu di lampiran `bitwidth_resnet18`, `bitwidth_mobilenet_v2`, `saturation`, `sensitivity_resnet18`,
   `sensitivity_mobilenet_v2`, `calibration_ablation`, `training_curves`, `model_size`.
3. Compile: `pdflatex`, `bibtex`, `pdflatex` dua kali. Badan (s.d. Bagian VIII) harus tetap ≤ 6 halaman (referensi dan
   lampiran tidak dihitung). Saat ini badan pas 6 halaman tanpa sisa ruang.
4. Satu-satunya isian merah yang tersisa adalah `\cekManual` di awal `main.tex` (pencocokan manual angka makalah oleh
   mahasiswa).

## Konvensi
- Label skema: `mk` = skema makalah (`paper`: aktivasi uint8 penuh, bobot int8 afin per-tensor [−127, 127]);
  `pt` = `pertensor` (aktivasi 7 bit, bobot [−128, 127]); `pc` = `perchannel`; `PTH` = `pertensor_hist`.
  Prefiks `T` = PyTorch, `O` = ONNX Runtime; `Q` = QAT. Contoh: `\rnOQMKTop` = ResNet-18, ORT, QAT-mk, top-1.
- `Dlt` = Δ = INT8 − FP32 pada runtime yang sama (pp, negatif = turun). `drop_vs_fp32`/`drop_pp` di kode bertanda
  terbalik (FP32 − INT8); makro yang memakainya sudah dibalik di ekspresi `placeholders.json`.
- `SpA` = median latensi FP32 / median latensi varian (b1, 1 thread). `SpT` = rasio throughput (b32, 4 thread).
  `SpLo`/`SpHi` = IK95 bootstrap speedup b1 1T (`speedup_vs_fp32/t1_b1/ci95`). `SpCons` (median/p90) tidak lagi
  dipakai di teks. Referensi FP32 = runtime yang sama (`fp32` untuk ORT, `torch_fp32` untuk PyTorch).
- `Mc*` = p-value McNemar eksak dari `stats.json`. `Sat*Gt` dan `Sat*Ovf` adalah persen (fraksi × 100), tanpa satuan
  agar nilai kecil ditulis dalam notasi ilmiah.
- Ekspresi kunci: path JSON `a/b[0]/c`, aritmetika kiri-ke-kanan dengan literal, rasio dua path di file yang sama, atau
  aritmetika atas makro lain. Catatan di akhir `" (…)"`/`" […]"` dibuang `fill_numbers` (jangan memakai kurung bersarang).

## Asumsi tentang kode (dicek terhadap `docs/RESULTS_SCHEMA.md` dan `results_smoke/`, 8 Des 2026)
1. `fill_numbers.py --results-dir results_smoke` mengisi 601 dari 609 makro. Delapan sisanya (`*CalSixteen*`,
   `*CalSixtyfour*`) gagal hanya karena run smoke memakai 2 ukuran kalibrasi.
2. Model QAT utama di ONNX = `qat_torch_<scheme>` (model QAT yang sudah dikonversi ke INT8 lalu diekspor sebagai QDQ).
   PTQ-mk di ORT = `ptq_torch_paper` (PTQ PyTorch yang diekspor). `qat_fakequant_*` hanya untuk verifikasi
   (`\*VerFQfconv`); `qat_ort_static_*` kontrol, tidak masuk tabel.
3. Angka utama abstrak/kesimpulan (H1, H3) memakai **QAT-mk**; QAT-pt pembanding (perubahan prereg 8 Des 2026).
4. Ablasi kalibrasi: val[2048:5000] (2.952 citra). Sensitivitas: val[256:2256], kalibrasi 8×32. Cek saturasi:
   test[0:2000]. Sweep bit: val[2048:4048], kalibrasi val[0:512].
5. Uji integer: 5 lapisan × 3 skema (`iaRowA–O`); penjumlahan residual dari `headline_add` dan
   `<arch>/residual_add/<scheme>/summary`.
6. Nilai konfigurasi (`cfg*`: FP32 60 epoch, QAT 10 epoch, BN beku setelah epoch 4, observer setelah epoch 6) dan
   lingkungan (`env*`) ditulis hitam di `numbers.tex`, kecuali `envVRAM`, `envPowerPlan`, `envACPower` yang dibaca dari
   `env.json`.
7. MobileNetV2 utama memakai ReLU. Varian ReLU6 tidak dapat diekspor setelah konversi (`quantized::relu6`).
8. Bagian VII (Audit AI) diisi dari `docs/AI_AUDIT_LOG.md` butir 3 dan 22. Satu placeholder teks tersisa: siapa/kapan
   pencocokan manual `paper_targets.json`.

## Daftar makro

Total placeholder: 676 makro (+27 nilai yang sudah diisi).

| Makro | File (`results/`) | Kunci | Satuan | Keterangan |
|---|---|---|---|---|
| `\envCPU` | env.json: cpu_name | (sudah diisi) | | `AMD Ryzen 9 6900HS` |
| `\envCores` | env.json: logical_cores | (sudah diisi) | | `16` |
| `\envPhysCores` | env.json: torch_num_threads_default | (sudah diisi) | | `8` |
| `\envCPUcap` | env.json: torch_cpu_capability | (sudah diisi) | | `AVX2` |
| `\envGPU` | env.json: gpu_name | (sudah diisi) | | `RTX 3060 Laptop` |
| `\envTorch` | env.json: torch | (sudah diisi) | | `2.6.0+cu124` |
| `\envCUDA` | env.json: cuda_version | (sudah diisi) | | `12.4` |
| `\envTV` | env.json: torchvision | (sudah diisi) | | `0.21.0+cu124` |
| `\envORT` | env.json: onnxruntime | (sudah diisi) | | `1.27.0` |
| `\envONNX` | env.json: onnx | (sudah diisi) | | `1.22.0` |
| `\envPy` | env.json: python | (sudah diisi) | | `3.12.4` |
| `\envQEngine` | env.json: quantized_engine_used | (sudah diisi) | | `x86` |
| `\cfgEpochs` | train_fp32.py --epochs (default) | (sudah diisi) | | `60` |
| `\cfgLR` | train_fp32.py --lr | (sudah diisi) | | `0{,}1` |
| `\cfgQATepochs` | qat.py --epochs | (sudah diisi) | | `10` |
| `\cfgQATlr` | qat.py --lr | (sudah diisi) | | `$10^{-3}$` |
| `\cfgFreezeBN` | qat.py --freeze-bn-epoch | (sudah diisi) | | `4` |
| `\cfgFreezeObs` | qat.py --freeze-observer-epoch | (sudah diisi) | | `6` |
| `\cfgCalib` | ptq.py/export_onnx.py --calib-batches | (sudah diisi) | | `16` |
| `\cfgCalibBS` | ptq.py --calib-batch-size | (sudah diisi) | | `32` |
| `\cfgWarm` | benchmark.py --warmup | (sudah diisi) | | `20` |
| `\cfgWarmB` | benchmark.py: max(2, warmup // 4) untuk b32 | (sudah diisi) | | `5` |
| `\cfgBoot` | benchmark.py: N_BOOT | (sudah diisi) | | `2000` |
| `\cfgWD` | train_fp32.py --wd (results: hparams/wd = 0.0005) | (sudah diisi) | | `$5\times10^{-4}$` |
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
| `\rnQATminMK` | `qat_resnet18_paper.json` | `train_time_s / 60` | menit | resnet18 waktu QAT paper |
| `\rnQATbestMK` | `qat_resnet18_paper.json` | `best_epoch` |  | resnet18 epoch QAT terbaik paper (val INT8) |
| `\rnQATfqMK` | `qat_resnet18_paper.json` | `test_top1_fakequant` | % | resnet18 akurasi uji graf kuantisasi tersimulasi paper (PyTorch) |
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
| `\mbQATminMK` | `qat_mobilenet_v2_paper.json` | `train_time_s / 60` | menit | mobilenet_v2 waktu QAT paper |
| `\mbQATbestMK` | `qat_mobilenet_v2_paper.json` | `best_epoch` |  | mobilenet_v2 epoch QAT terbaik paper (val INT8) |
| `\mbQATfqMK` | `qat_mobilenet_v2_paper.json` | `test_top1_fakequant` | % | mobilenet_v2 akurasi uji graf kuantisasi tersimulasi paper (PyTorch) |
| `\rnExtrapH` | `train_fp32_resnet18.json` | `rnStepMs * steps_per_epoch * macRnEpoch * 100 / 3600000` | jam | ekstrapolasi jam GPU: 100 epoch ResNet-18 ImageNet 224 = ms/langkah CIFAR x langkah/epoch x macRnEpoch (rasio MAC per epoch, results/macs.json) x 100 / 3,6e6 |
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
| `\rnTMKTop` | `ptq_resnet18.json` | `schemes/paper/test_top1` | % | resnet18 TMK akurasi uji top-1 |
| `\rnTMKDlt` | `ptq_resnet18.json` | `rnTMKTop - rnTFPTop` | pp | resnet18 TMK Delta = INT8 - FP32 runtime sama (negatif = turun; jangan memakai drop_vs_fp32 = FP32 - INT8) |
| `\rnTMKLatA` | `benchmark.json` | `resnet18/variants/torch_ptq_paper/latency/t1_b1/median_ms` | ms | resnet18 torch_ptq_paper b1 1 thread median |
| `\rnTMKLatAp` | `benchmark.json` | `resnet18/variants/torch_ptq_paper/latency/t1_b1/p90_ms` | ms | resnet18 torch_ptq_paper b1 1 thread p90 |
| `\rnTMKLatB` | `benchmark.json` | `resnet18/variants/torch_ptq_paper/latency/t4_b1/median_ms` | ms | resnet18 torch_ptq_paper b1 4 thread median |
| `\rnTMKThr` | `benchmark.json` | `resnet18/variants/torch_ptq_paper/latency/t4_b32/throughput_img_s` | citra/s | resnet18 torch_ptq_paper b32 4 thread throughput |
| `\rnTMKSize` | `benchmark.json` | `resnet18/variants/torch_ptq_paper/size_mb` | MB | resnet18 torch_ptq_paper ukuran (ONNX: berkas; PyTorch: state_dict) |
| `\rnTMKSpA` | `benchmark.json` | `resnet18/variants/torch_fp32/latency/t1_b1/median_ms / resnet18/variants/torch_ptq_paper/latency/t1_b1/median_ms` | x | resnet18 speedup torch_ptq_paper vs torch_fp32, b1 1 thread |
| `\rnTMKSpT` | `benchmark.json` | `resnet18/variants/torch_ptq_paper/latency/t4_b32/throughput_img_s / resnet18/variants/torch_fp32/latency/t4_b32/throughput_img_s` | x | resnet18 rasio throughput torch_ptq_paper vs torch_fp32, b32 4 thread |
| `\rnTQMKTop` | `qat_resnet18_paper.json` | `test_top1_int8` | % | resnet18 TQMK akurasi uji top-1 |
| `\rnTQMKDlt` | `qat_resnet18_paper.json` | `rnTQMKTop - rnTFPTop` | pp | resnet18 TQMK Delta = INT8 - FP32 runtime sama (negatif = turun; jangan memakai drop_vs_fp32 = FP32 - INT8) |
| `\rnTQMKLatA` | `benchmark.json` | `resnet18/variants/torch_qat_paper/latency/t1_b1/median_ms` | ms | resnet18 torch_qat_paper b1 1 thread median |
| `\rnTQMKLatAp` | `benchmark.json` | `resnet18/variants/torch_qat_paper/latency/t1_b1/p90_ms` | ms | resnet18 torch_qat_paper b1 1 thread p90 |
| `\rnTQMKLatB` | `benchmark.json` | `resnet18/variants/torch_qat_paper/latency/t4_b1/median_ms` | ms | resnet18 torch_qat_paper b1 4 thread median |
| `\rnTQMKThr` | `benchmark.json` | `resnet18/variants/torch_qat_paper/latency/t4_b32/throughput_img_s` | citra/s | resnet18 torch_qat_paper b32 4 thread throughput |
| `\rnTQMKSize` | `benchmark.json` | `resnet18/variants/torch_qat_paper/size_mb` | MB | resnet18 torch_qat_paper ukuran (ONNX: berkas; PyTorch: state_dict) |
| `\rnTQMKSpA` | `benchmark.json` | `resnet18/variants/torch_fp32/latency/t1_b1/median_ms / resnet18/variants/torch_qat_paper/latency/t1_b1/median_ms` | x | resnet18 speedup torch_qat_paper vs torch_fp32, b1 1 thread |
| `\rnTQMKSpT` | `benchmark.json` | `resnet18/variants/torch_qat_paper/latency/t4_b32/throughput_img_s / resnet18/variants/torch_fp32/latency/t4_b32/throughput_img_s` | x | resnet18 rasio throughput torch_qat_paper vs torch_fp32, b32 4 thread |
| `\rnOMKTop` | `onnx_verification.json` | `resnet18/variants/ptq_torch_paper/onnx_top1` | % | resnet18 OMK akurasi uji top-1 |
| `\rnOMKDlt` | `onnx_verification.json` | `rnOMKTop - rnOFPTop` | pp | resnet18 OMK Delta = INT8 - FP32 runtime sama (negatif = turun; jangan memakai drop_vs_fp32 = FP32 - INT8) |
| `\rnOMKLatA` | `benchmark.json` | `resnet18/variants/ptq_torch_paper/latency/t1_b1/median_ms` | ms | resnet18 ptq_torch_paper b1 1 thread median |
| `\rnOMKLatAp` | `benchmark.json` | `resnet18/variants/ptq_torch_paper/latency/t1_b1/p90_ms` | ms | resnet18 ptq_torch_paper b1 1 thread p90 |
| `\rnOMKLatB` | `benchmark.json` | `resnet18/variants/ptq_torch_paper/latency/t4_b1/median_ms` | ms | resnet18 ptq_torch_paper b1 4 thread median |
| `\rnOMKThr` | `benchmark.json` | `resnet18/variants/ptq_torch_paper/latency/t4_b32/throughput_img_s` | citra/s | resnet18 ptq_torch_paper b32 4 thread throughput |
| `\rnOMKSize` | `benchmark.json` | `resnet18/variants/ptq_torch_paper/size_mb` | MB | resnet18 ptq_torch_paper ukuran (ONNX: berkas; PyTorch: state_dict) |
| `\rnOMKSpA` | `benchmark.json` | `resnet18/variants/fp32/latency/t1_b1/median_ms / resnet18/variants/ptq_torch_paper/latency/t1_b1/median_ms` | x | resnet18 speedup ptq_torch_paper vs fp32, b1 1 thread |
| `\rnOMKSpT` | `benchmark.json` | `resnet18/variants/ptq_torch_paper/latency/t4_b32/throughput_img_s / resnet18/variants/fp32/latency/t4_b32/throughput_img_s` | x | resnet18 rasio throughput ptq_torch_paper vs fp32, b32 4 thread |
| `\rnOQMKTop` | `onnx_verification.json` | `resnet18/variants/qat_torch_paper/onnx_top1` | % | resnet18 OQMK akurasi uji top-1 |
| `\rnOQMKDlt` | `onnx_verification.json` | `rnOQMKTop - rnOFPTop` | pp | resnet18 OQMK Delta = INT8 - FP32 runtime sama (negatif = turun; jangan memakai drop_vs_fp32 = FP32 - INT8) |
| `\rnOQMKLatA` | `benchmark.json` | `resnet18/variants/qat_torch_paper/latency/t1_b1/median_ms` | ms | resnet18 qat_torch_paper b1 1 thread median |
| `\rnOQMKLatAp` | `benchmark.json` | `resnet18/variants/qat_torch_paper/latency/t1_b1/p90_ms` | ms | resnet18 qat_torch_paper b1 1 thread p90 |
| `\rnOQMKLatB` | `benchmark.json` | `resnet18/variants/qat_torch_paper/latency/t4_b1/median_ms` | ms | resnet18 qat_torch_paper b1 4 thread median |
| `\rnOQMKThr` | `benchmark.json` | `resnet18/variants/qat_torch_paper/latency/t4_b32/throughput_img_s` | citra/s | resnet18 qat_torch_paper b32 4 thread throughput |
| `\rnOQMKSize` | `benchmark.json` | `resnet18/variants/qat_torch_paper/size_mb` | MB | resnet18 qat_torch_paper ukuran (ONNX: berkas; PyTorch: state_dict) |
| `\rnOQMKSpA` | `benchmark.json` | `resnet18/variants/fp32/latency/t1_b1/median_ms / resnet18/variants/qat_torch_paper/latency/t1_b1/median_ms` | x | resnet18 speedup qat_torch_paper vs fp32, b1 1 thread |
| `\rnOQMKSpT` | `benchmark.json` | `resnet18/variants/qat_torch_paper/latency/t4_b32/throughput_img_s / resnet18/variants/fp32/latency/t4_b32/throughput_img_s` | x | resnet18 rasio throughput qat_torch_paper vs fp32, b32 4 thread |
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
| `\mbTMKTop` | `ptq_mobilenet_v2.json` | `schemes/paper/test_top1` | % | mobilenet_v2 TMK akurasi uji top-1 |
| `\mbTMKDlt` | `ptq_mobilenet_v2.json` | `mbTMKTop - mbTFPTop` | pp | mobilenet_v2 TMK Delta = INT8 - FP32 runtime sama (negatif = turun; jangan memakai drop_vs_fp32 = FP32 - INT8) |
| `\mbTMKLatA` | `benchmark.json` | `mobilenet_v2/variants/torch_ptq_paper/latency/t1_b1/median_ms` | ms | mobilenet_v2 torch_ptq_paper b1 1 thread median |
| `\mbTMKLatAp` | `benchmark.json` | `mobilenet_v2/variants/torch_ptq_paper/latency/t1_b1/p90_ms` | ms | mobilenet_v2 torch_ptq_paper b1 1 thread p90 |
| `\mbTMKLatB` | `benchmark.json` | `mobilenet_v2/variants/torch_ptq_paper/latency/t4_b1/median_ms` | ms | mobilenet_v2 torch_ptq_paper b1 4 thread median |
| `\mbTMKThr` | `benchmark.json` | `mobilenet_v2/variants/torch_ptq_paper/latency/t4_b32/throughput_img_s` | citra/s | mobilenet_v2 torch_ptq_paper b32 4 thread throughput |
| `\mbTMKSize` | `benchmark.json` | `mobilenet_v2/variants/torch_ptq_paper/size_mb` | MB | mobilenet_v2 torch_ptq_paper ukuran (ONNX: berkas; PyTorch: state_dict) |
| `\mbTMKSpA` | `benchmark.json` | `mobilenet_v2/variants/torch_fp32/latency/t1_b1/median_ms / mobilenet_v2/variants/torch_ptq_paper/latency/t1_b1/median_ms` | x | mobilenet_v2 speedup torch_ptq_paper vs torch_fp32, b1 1 thread |
| `\mbTMKSpT` | `benchmark.json` | `mobilenet_v2/variants/torch_ptq_paper/latency/t4_b32/throughput_img_s / mobilenet_v2/variants/torch_fp32/latency/t4_b32/throughput_img_s` | x | mobilenet_v2 rasio throughput torch_ptq_paper vs torch_fp32, b32 4 thread |
| `\mbTQMKTop` | `qat_mobilenet_v2_paper.json` | `test_top1_int8` | % | mobilenet_v2 TQMK akurasi uji top-1 |
| `\mbTQMKDlt` | `qat_mobilenet_v2_paper.json` | `mbTQMKTop - mbTFPTop` | pp | mobilenet_v2 TQMK Delta = INT8 - FP32 runtime sama (negatif = turun; jangan memakai drop_vs_fp32 = FP32 - INT8) |
| `\mbTQMKLatA` | `benchmark.json` | `mobilenet_v2/variants/torch_qat_paper/latency/t1_b1/median_ms` | ms | mobilenet_v2 torch_qat_paper b1 1 thread median |
| `\mbTQMKLatAp` | `benchmark.json` | `mobilenet_v2/variants/torch_qat_paper/latency/t1_b1/p90_ms` | ms | mobilenet_v2 torch_qat_paper b1 1 thread p90 |
| `\mbTQMKLatB` | `benchmark.json` | `mobilenet_v2/variants/torch_qat_paper/latency/t4_b1/median_ms` | ms | mobilenet_v2 torch_qat_paper b1 4 thread median |
| `\mbTQMKThr` | `benchmark.json` | `mobilenet_v2/variants/torch_qat_paper/latency/t4_b32/throughput_img_s` | citra/s | mobilenet_v2 torch_qat_paper b32 4 thread throughput |
| `\mbTQMKSize` | `benchmark.json` | `mobilenet_v2/variants/torch_qat_paper/size_mb` | MB | mobilenet_v2 torch_qat_paper ukuran (ONNX: berkas; PyTorch: state_dict) |
| `\mbTQMKSpA` | `benchmark.json` | `mobilenet_v2/variants/torch_fp32/latency/t1_b1/median_ms / mobilenet_v2/variants/torch_qat_paper/latency/t1_b1/median_ms` | x | mobilenet_v2 speedup torch_qat_paper vs torch_fp32, b1 1 thread |
| `\mbTQMKSpT` | `benchmark.json` | `mobilenet_v2/variants/torch_qat_paper/latency/t4_b32/throughput_img_s / mobilenet_v2/variants/torch_fp32/latency/t4_b32/throughput_img_s` | x | mobilenet_v2 rasio throughput torch_qat_paper vs torch_fp32, b32 4 thread |
| `\mbOMKTop` | `onnx_verification.json` | `mobilenet_v2/variants/ptq_torch_paper/onnx_top1` | % | mobilenet_v2 OMK akurasi uji top-1 |
| `\mbOMKDlt` | `onnx_verification.json` | `mbOMKTop - mbOFPTop` | pp | mobilenet_v2 OMK Delta = INT8 - FP32 runtime sama (negatif = turun; jangan memakai drop_vs_fp32 = FP32 - INT8) |
| `\mbOMKLatA` | `benchmark.json` | `mobilenet_v2/variants/ptq_torch_paper/latency/t1_b1/median_ms` | ms | mobilenet_v2 ptq_torch_paper b1 1 thread median |
| `\mbOMKLatAp` | `benchmark.json` | `mobilenet_v2/variants/ptq_torch_paper/latency/t1_b1/p90_ms` | ms | mobilenet_v2 ptq_torch_paper b1 1 thread p90 |
| `\mbOMKLatB` | `benchmark.json` | `mobilenet_v2/variants/ptq_torch_paper/latency/t4_b1/median_ms` | ms | mobilenet_v2 ptq_torch_paper b1 4 thread median |
| `\mbOMKThr` | `benchmark.json` | `mobilenet_v2/variants/ptq_torch_paper/latency/t4_b32/throughput_img_s` | citra/s | mobilenet_v2 ptq_torch_paper b32 4 thread throughput |
| `\mbOMKSize` | `benchmark.json` | `mobilenet_v2/variants/ptq_torch_paper/size_mb` | MB | mobilenet_v2 ptq_torch_paper ukuran (ONNX: berkas; PyTorch: state_dict) |
| `\mbOMKSpA` | `benchmark.json` | `mobilenet_v2/variants/fp32/latency/t1_b1/median_ms / mobilenet_v2/variants/ptq_torch_paper/latency/t1_b1/median_ms` | x | mobilenet_v2 speedup ptq_torch_paper vs fp32, b1 1 thread |
| `\mbOMKSpT` | `benchmark.json` | `mobilenet_v2/variants/ptq_torch_paper/latency/t4_b32/throughput_img_s / mobilenet_v2/variants/fp32/latency/t4_b32/throughput_img_s` | x | mobilenet_v2 rasio throughput ptq_torch_paper vs fp32, b32 4 thread |
| `\mbOQMKTop` | `onnx_verification.json` | `mobilenet_v2/variants/qat_torch_paper/onnx_top1` | % | mobilenet_v2 OQMK akurasi uji top-1 |
| `\mbOQMKDlt` | `onnx_verification.json` | `mbOQMKTop - mbOFPTop` | pp | mobilenet_v2 OQMK Delta = INT8 - FP32 runtime sama (negatif = turun; jangan memakai drop_vs_fp32 = FP32 - INT8) |
| `\mbOQMKLatA` | `benchmark.json` | `mobilenet_v2/variants/qat_torch_paper/latency/t1_b1/median_ms` | ms | mobilenet_v2 qat_torch_paper b1 1 thread median |
| `\mbOQMKLatAp` | `benchmark.json` | `mobilenet_v2/variants/qat_torch_paper/latency/t1_b1/p90_ms` | ms | mobilenet_v2 qat_torch_paper b1 1 thread p90 |
| `\mbOQMKLatB` | `benchmark.json` | `mobilenet_v2/variants/qat_torch_paper/latency/t4_b1/median_ms` | ms | mobilenet_v2 qat_torch_paper b1 4 thread median |
| `\mbOQMKThr` | `benchmark.json` | `mobilenet_v2/variants/qat_torch_paper/latency/t4_b32/throughput_img_s` | citra/s | mobilenet_v2 qat_torch_paper b32 4 thread throughput |
| `\mbOQMKSize` | `benchmark.json` | `mobilenet_v2/variants/qat_torch_paper/size_mb` | MB | mobilenet_v2 qat_torch_paper ukuran (ONNX: berkas; PyTorch: state_dict) |
| `\mbOQMKSpA` | `benchmark.json` | `mobilenet_v2/variants/fp32/latency/t1_b1/median_ms / mobilenet_v2/variants/qat_torch_paper/latency/t1_b1/median_ms` | x | mobilenet_v2 speedup qat_torch_paper vs fp32, b1 1 thread |
| `\mbOQMKSpT` | `benchmark.json` | `mobilenet_v2/variants/qat_torch_paper/latency/t4_b32/throughput_img_s / mobilenet_v2/variants/fp32/latency/t4_b32/throughput_img_s` | x | mobilenet_v2 rasio throughput qat_torch_paper vs fp32, b32 4 thread |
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
| `\rnOQMKRelErr` | `onnx_verification.json` | `rnOFPTop - rnOQMKTop / rnOFPErr * 100` | % | resnet18 H1(ii): kenaikan galat relatif QAT-mk = (E_INT8 - E_FP32)/E_FP32 |
| `\rnOQMKSpCons` | `benchmark.json` | `rnOFPLatA / rnOQMKLatAp` | x | resnet18 Sp konservatif = median FP32 / p90 QAT-mk (b1 1T) |
| `\rnOQMKSpLo` | `benchmark.json` | `resnet18/variants/qat_torch_paper/speedup_vs_fp32/t1_b1/ci95[0]` | x | resnet18 qat_torch_paper: batas bawah IK95 bootstrap speedup b1 1T |
| `\rnOQMKSpHi` | `benchmark.json` | `resnet18/variants/qat_torch_paper/speedup_vs_fp32/t1_b1/ci95[1]` | x | resnet18 qat_torch_paper: batas atas IK95 bootstrap speedup b1 1T |
| `\rnOQPTSpLo` | `benchmark.json` | `resnet18/variants/qat_torch_pertensor/speedup_vs_fp32/t1_b1/ci95[0]` | x | resnet18 qat_torch_pertensor: batas bawah IK95 bootstrap speedup b1 1T |
| `\rnOQPTSpHi` | `benchmark.json` | `resnet18/variants/qat_torch_pertensor/speedup_vs_fp32/t1_b1/ci95[1]` | x | resnet18 qat_torch_pertensor: batas atas IK95 bootstrap speedup b1 1T |
| `\rnGapMK` | `ptq_resnet18.json` | `rnTQMKTop - rnTMKTop` | pp | resnet18 G skema makalah = Delta_QAT-mk - Delta_PTQ-mk (PyTorch) |
| `\rnFqGapMK` | `qat_resnet18_paper.json` | `rnTQMKTop - rnQATfqMK` | pp | resnet18 akurasi INT8 - graf tersimulasi (QAT-mk, PyTorch) |
| `\rnTMKvsPT` | `ptq_resnet18.json` | `rnTMKTop - rnTPTTop` | pp | resnet18 PTQ-mk - PTQ-pt (PyTorch): efek aktivasi 8 bit penuh + bobot [-127,127] |
| `\rnTQMKvsPT` | `qat_resnet18_paper.json` | `rnTQMKTop - rnTQPTTop` | pp | resnet18 QAT-mk - QAT-pt (PyTorch) |
| `\rnOMKvsTMK` | `onnx_verification.json` | `rnOMKTop - rnTMKTop` | pp | resnet18 PTQ-mk: ORT - PyTorch (model sama, kernel berbeda) |
| `\rnVerQMKAgree` | `onnx_verification.json` | `resnet18/variants/qat_torch_paper/top1_agreement` | % | resnet18 QAT-mk ONNX kecocokan top-1 vs QAT-mk PyTorch |
| `\rnVerQMKfconv` | `onnx_verification.json` | `resnet18/variants/qat_torch_paper/float_conv_nodes` |  | resnet18 QAT-mk ONNX: jumlah Conv float (syarat H3 = 0) |
| `\rnVerMKAgree` | `onnx_verification.json` | `resnet18/variants/ptq_torch_paper/top1_agreement` | % | resnet18 PTQ-mk ONNX kecocokan top-1 vs PTQ-mk PyTorch |
| `\rnMcGapPT` | `stats.json` | `resnet18/mcnemar/torch_ptq_pertensor__vs__torch_qat_pertensor/p_value` |  | resnet18 McNemar eksak p: H2a: PTQ-pt vs QAT-pt (PyTorch) |
| `\rnMcGapMK` | `stats.json` | `resnet18/mcnemar/torch_ptq_paper__vs__torch_qat_paper/p_value` |  | resnet18 McNemar eksak p: PTQ-mk vs QAT-mk (PyTorch) |
| `\rnMcSatPTQ` | `stats.json` | `resnet18/mcnemar/torch_ptq_pertensor__vs__torch_ptq_paper/p_value` |  | resnet18 McNemar eksak p: PTQ-pt vs PTQ-mk (PyTorch; aktivasi 7 vs 8 bit) |
| `\rnMcSatQAT` | `stats.json` | `resnet18/mcnemar/torch_qat_pertensor__vs__torch_qat_paper/p_value` |  | resnet18 McNemar eksak p: QAT-pt vs QAT-mk (PyTorch; aktivasi 7 vs 8 bit) |
| `\rnMcQMK` | `stats.json` | `resnet18/mcnemar/fp32__vs__qat_torch_paper/p_value` |  | resnet18 McNemar eksak p: FP32 vs QAT-mk (ORT) |
| `\rnSatN` | `saturation_resnet18.json` | `n_eval` |  | resnet18 citra uji untuk cek saturasi (test[0:n]) |
| `\rnSatFP` | `saturation_resnet18.json` | `fp32_top1` | % | resnet18 FP32 pada citra cek saturasi |
| `\rnSatNl` | `saturation_resnet18.json` | `schemes/paper/summary/n_layers` |  | resnet18 jumlah Conv/Linear yang dicek |
| `\rnSatWorst` | `saturation_resnet18.json` | `schemes/paper/summary/worst_layer` | teks | resnet18 lapisan dengan fraksi > 1 LSB terbesar (skema makalah) |
| `\rnSatMkAcc` | `saturation_resnet18.json` | `paper_acc_pytorch` | % | resnet18 PTQ paper: akurasi kernel PyTorch INT8 |
| `\rnSatMkAccEx` | `saturation_resnet18.json` | `paper_acc_exact` | % | resnet18 PTQ paper: akurasi dengan kernel eksak tanpa saturasi |
| `\rnSatMkGap` | `saturation_resnet18.json` | `paper_acc_gap_pp` | pp | resnet18 PTQ paper: akurasi eksak - PyTorch (akurasi yang hilang di kernel) |
| `\rnSatMkGt` | `saturation_resnet18.json` | `paper_frac_outputs_gt1lsb * 100` |  | resnet18 PTQ paper: persen keluaran Conv/Linear yang meleset > 1 LSB |
| `\rnSatMkLsb` | `saturation_resnet18.json` | `paper_max_lsb` | LSB | resnet18 PTQ paper: selisih maksimum (LSB) |
| `\rnSatMkNl` | `saturation_resnet18.json` | `paper_n_layers_with_gt1lsb` |  | resnet18 PTQ paper: jumlah lapisan dengan keluaran > 1 LSB |
| `\rnSatMkOvf` | `saturation_resnet18.json` | `paper_pair_overflow_frac * 100` |  | resnet18 PTQ paper: perkiraan persen pasangan u8*s8 yang melewati int16 |
| `\rnSatPtAcc` | `saturation_resnet18.json` | `pertensor_acc_pytorch` | % | resnet18 PTQ pertensor: akurasi kernel PyTorch INT8 |
| `\rnSatPtAccEx` | `saturation_resnet18.json` | `pertensor_acc_exact` | % | resnet18 PTQ pertensor: akurasi dengan kernel eksak tanpa saturasi |
| `\rnSatPtGap` | `saturation_resnet18.json` | `pertensor_acc_gap_pp` | pp | resnet18 PTQ pertensor: akurasi eksak - PyTorch (akurasi yang hilang di kernel) |
| `\rnSatPtGt` | `saturation_resnet18.json` | `pertensor_frac_outputs_gt1lsb * 100` |  | resnet18 PTQ pertensor: persen keluaran Conv/Linear yang meleset > 1 LSB |
| `\rnSatPtLsb` | `saturation_resnet18.json` | `pertensor_max_lsb` | LSB | resnet18 PTQ pertensor: selisih maksimum (LSB) |
| `\rnSatPtNl` | `saturation_resnet18.json` | `pertensor_n_layers_with_gt1lsb` |  | resnet18 PTQ pertensor: jumlah lapisan dengan keluaran > 1 LSB |
| `\rnSatPtOvf` | `saturation_resnet18.json` | `pertensor_pair_overflow_frac * 100` |  | resnet18 PTQ pertensor: perkiraan persen pasangan u8*s8 yang melewati int16 |
| `\rnBwFP` | `bitwidth_resnet18.json` | `fp32_top1` | % | resnet18 FP32 ter-fold pada citra sweep bit |
| `\rnBwN` | `bitwidth_resnet18.json` | `n_eval` |  | resnet18 citra validasi sweep bit |
| `\rnBwPtEight` | `bitwidth_resnet18.json` | `summary/pertensor/w8a8` | % | resnet18 sweep bit pertensor: W8A8 |
| `\rnBwPtSeven` | `bitwidth_resnet18.json` | `summary/pertensor/w7a7` | % | resnet18 sweep bit pertensor: W7A7 |
| `\rnBwPtDiff` | `bitwidth_resnet18.json` | `summary/pertensor/w8a8_minus_w7a7_pp` | pp | resnet18 sweep bit pertensor: W8A8 - W7A7 |
| `\rnBwPtWfour` | `bitwidth_resnet18.json` | `summary/pertensor/w4a8` | % | resnet18 sweep bit pertensor: W4A8 |
| `\rnBwPtAfour` | `bitwidth_resnet18.json` | `summary/pertensor/w8a4` | % | resnet18 sweep bit pertensor: W8A4 |
| `\rnBwPtCount` | `bitwidth_resnet18.json` | `summary/pertensor/weights_more_sensitive_count` |  | resnet18 sweep bit pertensor: jumlah b<8 dengan top1(W8,Ab) > top1(Wb,A8) |
| `\rnBwPtAll` | `bitwidth_resnet18.json` | `summary/pertensor/weights_more_sensitive_all_bits` |  | resnet18 sweep bit pertensor: bobot lebih sensitif di semua b<8 (ya/tidak) |
| `\rnBwPcEight` | `bitwidth_resnet18.json` | `summary/perchannel/w8a8` | % | resnet18 sweep bit perchannel: W8A8 |
| `\rnBwPcSeven` | `bitwidth_resnet18.json` | `summary/perchannel/w7a7` | % | resnet18 sweep bit perchannel: W7A7 |
| `\rnBwPcDiff` | `bitwidth_resnet18.json` | `summary/perchannel/w8a8_minus_w7a7_pp` | pp | resnet18 sweep bit perchannel: W8A8 - W7A7 |
| `\rnBwPcWfour` | `bitwidth_resnet18.json` | `summary/perchannel/w4a8` | % | resnet18 sweep bit perchannel: W4A8 |
| `\rnBwPcAfour` | `bitwidth_resnet18.json` | `summary/perchannel/w8a4` | % | resnet18 sweep bit perchannel: W8A4 |
| `\rnBwPcCount` | `bitwidth_resnet18.json` | `summary/perchannel/weights_more_sensitive_count` |  | resnet18 sweep bit perchannel: jumlah b<8 dengan top1(W8,Ab) > top1(Wb,A8) |
| `\rnBwPcAll` | `bitwidth_resnet18.json` | `summary/perchannel/weights_more_sensitive_all_bits` |  | resnet18 sweep bit perchannel: bobot lebih sensitif di semua b<8 (ya/tidak) |
| `\rnBwWonly` | `bitwidth_resnet18.json` | `weight_only_top1/pertensor/4` | % | resnet18 bobot 4 bit per-tensor, aktivasi float |
| `\rnBwAonly` | `bitwidth_resnet18.json` | `act_only_top1/4` | % | resnet18 aktivasi 4 bit, bobot float |
| `\mbOQMKRelErr` | `onnx_verification.json` | `mbOFPTop - mbOQMKTop / mbOFPErr * 100` | % | mobilenet_v2 H1(ii): kenaikan galat relatif QAT-mk = (E_INT8 - E_FP32)/E_FP32 |
| `\mbOQMKSpCons` | `benchmark.json` | `mbOFPLatA / mbOQMKLatAp` | x | mobilenet_v2 Sp konservatif = median FP32 / p90 QAT-mk (b1 1T) |
| `\mbOQMKSpLo` | `benchmark.json` | `mobilenet_v2/variants/qat_torch_paper/speedup_vs_fp32/t1_b1/ci95[0]` | x | mobilenet_v2 qat_torch_paper: batas bawah IK95 bootstrap speedup b1 1T |
| `\mbOQMKSpHi` | `benchmark.json` | `mobilenet_v2/variants/qat_torch_paper/speedup_vs_fp32/t1_b1/ci95[1]` | x | mobilenet_v2 qat_torch_paper: batas atas IK95 bootstrap speedup b1 1T |
| `\mbOQPTSpLo` | `benchmark.json` | `mobilenet_v2/variants/qat_torch_pertensor/speedup_vs_fp32/t1_b1/ci95[0]` | x | mobilenet_v2 qat_torch_pertensor: batas bawah IK95 bootstrap speedup b1 1T |
| `\mbOQPTSpHi` | `benchmark.json` | `mobilenet_v2/variants/qat_torch_pertensor/speedup_vs_fp32/t1_b1/ci95[1]` | x | mobilenet_v2 qat_torch_pertensor: batas atas IK95 bootstrap speedup b1 1T |
| `\mbGapMK` | `ptq_mobilenet_v2.json` | `mbTQMKTop - mbTMKTop` | pp | mobilenet_v2 G skema makalah = Delta_QAT-mk - Delta_PTQ-mk (PyTorch) |
| `\mbFqGapMK` | `qat_mobilenet_v2_paper.json` | `mbTQMKTop - mbQATfqMK` | pp | mobilenet_v2 akurasi INT8 - graf tersimulasi (QAT-mk, PyTorch) |
| `\mbTMKvsPT` | `ptq_mobilenet_v2.json` | `mbTMKTop - mbTPTTop` | pp | mobilenet_v2 PTQ-mk - PTQ-pt (PyTorch): efek aktivasi 8 bit penuh + bobot [-127,127] |
| `\mbTQMKvsPT` | `qat_mobilenet_v2_paper.json` | `mbTQMKTop - mbTQPTTop` | pp | mobilenet_v2 QAT-mk - QAT-pt (PyTorch) |
| `\mbOMKvsTMK` | `onnx_verification.json` | `mbOMKTop - mbTMKTop` | pp | mobilenet_v2 PTQ-mk: ORT - PyTorch (model sama, kernel berbeda) |
| `\mbVerQMKAgree` | `onnx_verification.json` | `mobilenet_v2/variants/qat_torch_paper/top1_agreement` | % | mobilenet_v2 QAT-mk ONNX kecocokan top-1 vs QAT-mk PyTorch |
| `\mbVerQMKfconv` | `onnx_verification.json` | `mobilenet_v2/variants/qat_torch_paper/float_conv_nodes` |  | mobilenet_v2 QAT-mk ONNX: jumlah Conv float (syarat H3 = 0) |
| `\mbVerMKAgree` | `onnx_verification.json` | `mobilenet_v2/variants/ptq_torch_paper/top1_agreement` | % | mobilenet_v2 PTQ-mk ONNX kecocokan top-1 vs PTQ-mk PyTorch |
| `\mbMcGapPT` | `stats.json` | `mobilenet_v2/mcnemar/torch_ptq_pertensor__vs__torch_qat_pertensor/p_value` |  | mobilenet_v2 McNemar eksak p: H2a: PTQ-pt vs QAT-pt (PyTorch) |
| `\mbMcGapMK` | `stats.json` | `mobilenet_v2/mcnemar/torch_ptq_paper__vs__torch_qat_paper/p_value` |  | mobilenet_v2 McNemar eksak p: PTQ-mk vs QAT-mk (PyTorch) |
| `\mbMcSatPTQ` | `stats.json` | `mobilenet_v2/mcnemar/torch_ptq_pertensor__vs__torch_ptq_paper/p_value` |  | mobilenet_v2 McNemar eksak p: PTQ-pt vs PTQ-mk (PyTorch; aktivasi 7 vs 8 bit) |
| `\mbMcSatQAT` | `stats.json` | `mobilenet_v2/mcnemar/torch_qat_pertensor__vs__torch_qat_paper/p_value` |  | mobilenet_v2 McNemar eksak p: QAT-pt vs QAT-mk (PyTorch; aktivasi 7 vs 8 bit) |
| `\mbMcQMK` | `stats.json` | `mobilenet_v2/mcnemar/fp32__vs__qat_torch_paper/p_value` |  | mobilenet_v2 McNemar eksak p: FP32 vs QAT-mk (ORT) |
| `\mbSatN` | `saturation_mobilenet_v2.json` | `n_eval` |  | mobilenet_v2 citra uji untuk cek saturasi (test[0:n]) |
| `\mbSatFP` | `saturation_mobilenet_v2.json` | `fp32_top1` | % | mobilenet_v2 FP32 pada citra cek saturasi |
| `\mbSatNl` | `saturation_mobilenet_v2.json` | `schemes/paper/summary/n_layers` |  | mobilenet_v2 jumlah Conv/Linear yang dicek |
| `\mbSatWorst` | `saturation_mobilenet_v2.json` | `schemes/paper/summary/worst_layer` | teks | mobilenet_v2 lapisan dengan fraksi > 1 LSB terbesar (skema makalah) |
| `\mbSatMkAcc` | `saturation_mobilenet_v2.json` | `paper_acc_pytorch` | % | mobilenet_v2 PTQ paper: akurasi kernel PyTorch INT8 |
| `\mbSatMkAccEx` | `saturation_mobilenet_v2.json` | `paper_acc_exact` | % | mobilenet_v2 PTQ paper: akurasi dengan kernel eksak tanpa saturasi |
| `\mbSatMkGap` | `saturation_mobilenet_v2.json` | `paper_acc_gap_pp` | pp | mobilenet_v2 PTQ paper: akurasi eksak - PyTorch (akurasi yang hilang di kernel) |
| `\mbSatMkGt` | `saturation_mobilenet_v2.json` | `paper_frac_outputs_gt1lsb * 100` |  | mobilenet_v2 PTQ paper: persen keluaran Conv/Linear yang meleset > 1 LSB |
| `\mbSatMkLsb` | `saturation_mobilenet_v2.json` | `paper_max_lsb` | LSB | mobilenet_v2 PTQ paper: selisih maksimum (LSB) |
| `\mbSatMkNl` | `saturation_mobilenet_v2.json` | `paper_n_layers_with_gt1lsb` |  | mobilenet_v2 PTQ paper: jumlah lapisan dengan keluaran > 1 LSB |
| `\mbSatMkOvf` | `saturation_mobilenet_v2.json` | `paper_pair_overflow_frac * 100` |  | mobilenet_v2 PTQ paper: perkiraan persen pasangan u8*s8 yang melewati int16 |
| `\mbSatPtAcc` | `saturation_mobilenet_v2.json` | `pertensor_acc_pytorch` | % | mobilenet_v2 PTQ pertensor: akurasi kernel PyTorch INT8 |
| `\mbSatPtAccEx` | `saturation_mobilenet_v2.json` | `pertensor_acc_exact` | % | mobilenet_v2 PTQ pertensor: akurasi dengan kernel eksak tanpa saturasi |
| `\mbSatPtGap` | `saturation_mobilenet_v2.json` | `pertensor_acc_gap_pp` | pp | mobilenet_v2 PTQ pertensor: akurasi eksak - PyTorch (akurasi yang hilang di kernel) |
| `\mbSatPtGt` | `saturation_mobilenet_v2.json` | `pertensor_frac_outputs_gt1lsb * 100` |  | mobilenet_v2 PTQ pertensor: persen keluaran Conv/Linear yang meleset > 1 LSB |
| `\mbSatPtLsb` | `saturation_mobilenet_v2.json` | `pertensor_max_lsb` | LSB | mobilenet_v2 PTQ pertensor: selisih maksimum (LSB) |
| `\mbSatPtNl` | `saturation_mobilenet_v2.json` | `pertensor_n_layers_with_gt1lsb` |  | mobilenet_v2 PTQ pertensor: jumlah lapisan dengan keluaran > 1 LSB |
| `\mbSatPtOvf` | `saturation_mobilenet_v2.json` | `pertensor_pair_overflow_frac * 100` |  | mobilenet_v2 PTQ pertensor: perkiraan persen pasangan u8*s8 yang melewati int16 |
| `\mbBwFP` | `bitwidth_mobilenet_v2.json` | `fp32_top1` | % | mobilenet_v2 FP32 ter-fold pada citra sweep bit |
| `\mbBwN` | `bitwidth_mobilenet_v2.json` | `n_eval` |  | mobilenet_v2 citra validasi sweep bit |
| `\mbBwPtEight` | `bitwidth_mobilenet_v2.json` | `summary/pertensor/w8a8` | % | mobilenet_v2 sweep bit pertensor: W8A8 |
| `\mbBwPtSeven` | `bitwidth_mobilenet_v2.json` | `summary/pertensor/w7a7` | % | mobilenet_v2 sweep bit pertensor: W7A7 |
| `\mbBwPtDiff` | `bitwidth_mobilenet_v2.json` | `summary/pertensor/w8a8_minus_w7a7_pp` | pp | mobilenet_v2 sweep bit pertensor: W8A8 - W7A7 |
| `\mbBwPtWfour` | `bitwidth_mobilenet_v2.json` | `summary/pertensor/w4a8` | % | mobilenet_v2 sweep bit pertensor: W4A8 |
| `\mbBwPtAfour` | `bitwidth_mobilenet_v2.json` | `summary/pertensor/w8a4` | % | mobilenet_v2 sweep bit pertensor: W8A4 |
| `\mbBwPtCount` | `bitwidth_mobilenet_v2.json` | `summary/pertensor/weights_more_sensitive_count` |  | mobilenet_v2 sweep bit pertensor: jumlah b<8 dengan top1(W8,Ab) > top1(Wb,A8) |
| `\mbBwPtAll` | `bitwidth_mobilenet_v2.json` | `summary/pertensor/weights_more_sensitive_all_bits` |  | mobilenet_v2 sweep bit pertensor: bobot lebih sensitif di semua b<8 (ya/tidak) |
| `\mbBwPcEight` | `bitwidth_mobilenet_v2.json` | `summary/perchannel/w8a8` | % | mobilenet_v2 sweep bit perchannel: W8A8 |
| `\mbBwPcSeven` | `bitwidth_mobilenet_v2.json` | `summary/perchannel/w7a7` | % | mobilenet_v2 sweep bit perchannel: W7A7 |
| `\mbBwPcDiff` | `bitwidth_mobilenet_v2.json` | `summary/perchannel/w8a8_minus_w7a7_pp` | pp | mobilenet_v2 sweep bit perchannel: W8A8 - W7A7 |
| `\mbBwPcWfour` | `bitwidth_mobilenet_v2.json` | `summary/perchannel/w4a8` | % | mobilenet_v2 sweep bit perchannel: W4A8 |
| `\mbBwPcAfour` | `bitwidth_mobilenet_v2.json` | `summary/perchannel/w8a4` | % | mobilenet_v2 sweep bit perchannel: W8A4 |
| `\mbBwPcCount` | `bitwidth_mobilenet_v2.json` | `summary/perchannel/weights_more_sensitive_count` |  | mobilenet_v2 sweep bit perchannel: jumlah b<8 dengan top1(W8,Ab) > top1(Wb,A8) |
| `\mbBwPcAll` | `bitwidth_mobilenet_v2.json` | `summary/perchannel/weights_more_sensitive_all_bits` |  | mobilenet_v2 sweep bit perchannel: bobot lebih sensitif di semua b<8 (ya/tidak) |
| `\mbBwWonly` | `bitwidth_mobilenet_v2.json` | `weight_only_top1/pertensor/4` | % | mobilenet_v2 bobot 4 bit per-tensor, aktivasi float |
| `\mbBwAonly` | `bitwidth_mobilenet_v2.json` | `act_only_top1/4` | % | mobilenet_v2 aktivasi 4 bit, bobot float |
| `\iaRowKEx` | `intarith_check.json` | `resnet18/schemes/paper/layer1.0.conv1/intonly_vs_pytorch_exact_frac * 100` | % | resnet18 paper layer1.0.conv1: integer vs PyTorch identik |
| `\iaRowKLsb` | `intarith_check.json` | `resnet18/schemes/paper/layer1.0.conv1/intonly_vs_pytorch_max_lsb` | LSB | resnet18 paper layer1.0.conv1: selisih maksimum |
| `\iaRowKFl` | `intarith_check.json` | `resnet18/schemes/paper/layer1.0.conv1/floatreq_vs_pytorch_exact_frac * 100` | % | resnet18 paper layer1.0.conv1: requant float vs PyTorch identik |
| `\iaRowLEx` | `intarith_check.json` | `resnet18/schemes/paper/fc/intonly_vs_pytorch_exact_frac * 100` | % | resnet18 paper fc: integer vs PyTorch identik |
| `\iaRowLLsb` | `intarith_check.json` | `resnet18/schemes/paper/fc/intonly_vs_pytorch_max_lsb` | LSB | resnet18 paper fc: selisih maksimum |
| `\iaRowLFl` | `intarith_check.json` | `resnet18/schemes/paper/fc/floatreq_vs_pytorch_exact_frac * 100` | % | resnet18 paper fc: requant float vs PyTorch identik |
| `\iaRowMEx` | `intarith_check.json` | `mobilenet_v2/schemes/paper/features.1.conv.0.0/intonly_vs_pytorch_exact_frac * 100` | % | mobilenet_v2 paper features.1.conv.0.0: integer vs PyTorch identik |
| `\iaRowMLsb` | `intarith_check.json` | `mobilenet_v2/schemes/paper/features.1.conv.0.0/intonly_vs_pytorch_max_lsb` | LSB | mobilenet_v2 paper features.1.conv.0.0: selisih maksimum |
| `\iaRowMFl` | `intarith_check.json` | `mobilenet_v2/schemes/paper/features.1.conv.0.0/floatreq_vs_pytorch_exact_frac * 100` | % | mobilenet_v2 paper features.1.conv.0.0: requant float vs PyTorch identik |
| `\iaRowNEx` | `intarith_check.json` | `mobilenet_v2/schemes/paper/features.2.conv.1.0/intonly_vs_pytorch_exact_frac * 100` | % | mobilenet_v2 paper features.2.conv.1.0: integer vs PyTorch identik |
| `\iaRowNLsb` | `intarith_check.json` | `mobilenet_v2/schemes/paper/features.2.conv.1.0/intonly_vs_pytorch_max_lsb` | LSB | mobilenet_v2 paper features.2.conv.1.0: selisih maksimum |
| `\iaRowNFl` | `intarith_check.json` | `mobilenet_v2/schemes/paper/features.2.conv.1.0/floatreq_vs_pytorch_exact_frac * 100` | % | mobilenet_v2 paper features.2.conv.1.0: requant float vs PyTorch identik |
| `\iaRowOEx` | `intarith_check.json` | `mobilenet_v2/schemes/paper/classifier.1/intonly_vs_pytorch_exact_frac * 100` | % | mobilenet_v2 paper classifier.1: integer vs PyTorch identik |
| `\iaRowOLsb` | `intarith_check.json` | `mobilenet_v2/schemes/paper/classifier.1/intonly_vs_pytorch_max_lsb` | LSB | mobilenet_v2 paper classifier.1: selisih maksimum |
| `\iaRowOFl` | `intarith_check.json` | `mobilenet_v2/schemes/paper/classifier.1/floatreq_vs_pytorch_exact_frac * 100` | % | mobilenet_v2 paper classifier.1: requant float vs PyTorch identik |
| `\iaAddN` | `intarith_check.json` | `headline_add/n_adds` |  | ResNet-18 PTQ-pt, penjumlahan residual: jumlah penjumlahan residual |
| `\iaAddOut` | `intarith_check.json` | `headline_add/n_outputs` |  | ResNet-18 PTQ-pt, penjumlahan residual: jumlah elemen keluaran |
| `\iaAddEx` | `intarith_check.json` | `headline_add/intonly_vs_pytorch_exact_frac * 100` | % | ResNet-18 PTQ-pt, penjumlahan residual: persen keluaran ADD integer identik dengan PyTorch |
| `\iaAddLsb` | `intarith_check.json` | `headline_add/intonly_vs_pytorch_max_lsb` | LSB | ResNet-18 PTQ-pt, penjumlahan residual: selisih maksimum ADD integer |
| `\iaAddFlEx` | `intarith_check.json` | `headline_add/floatref_vs_pytorch_exact_frac * 100` | % | ResNet-18 PTQ-pt, penjumlahan residual: persen referensi float identik dengan PyTorch |
| `\iaAddFit` | `intarith_check.json` | `headline_add/all_intermediates_fit_int32` |  | ResNet-18 PTQ-pt, penjumlahan residual: semua nilai antara muat di int32 (ya/tidak) |
| `\iaAddName` | `intarith_check.json` | `headline_add/example_add` | teks | ResNet-18 PTQ-pt, penjumlahan residual: contoh modul penjumlahan |
| `\iaAddMa` | `intarith_check.json` | `headline_add/example_M_a` |  | ResNet-18 PTQ-pt, penjumlahan residual: contoh M_a |
| `\iaAddMb` | `intarith_check.json` | `headline_add/example_M_b` |  | ResNet-18 PTQ-pt, penjumlahan residual: contoh M_b |
| `\iaAddMout` | `intarith_check.json` | `headline_add/example_M_out` |  | ResNet-18 PTQ-pt, penjumlahan residual: contoh M_out |
| `\iaAddMzero` | `intarith_check.json` | `headline_add/example_M0_out` |  | ResNet-18 PTQ-pt, penjumlahan residual: contoh M0_out (Q31) |
| `\iaAddShift` | `intarith_check.json` | `headline_add/example_n_out` |  | ResNet-18 PTQ-pt, penjumlahan residual: contoh geser kanan n_out |
| `\iaAddRnPtN` | `intarith_check.json` | `resnet18/residual_add/pertensor/summary/n_adds` |  | resnet18 pertensor: jumlah penjumlahan residual |
| `\iaAddRnPtEx` | `intarith_check.json` | `resnet18/residual_add/pertensor/summary/intonly_vs_pytorch_exact_frac * 100` | % | resnet18 pertensor: ADD integer identik dengan PyTorch |
| `\iaAddRnPtLsb` | `intarith_check.json` | `resnet18/residual_add/pertensor/summary/intonly_vs_pytorch_max_lsb` | LSB | resnet18 pertensor: selisih maksimum ADD |
| `\iaAddRnPcN` | `intarith_check.json` | `resnet18/residual_add/perchannel/summary/n_adds` |  | resnet18 perchannel: jumlah penjumlahan residual |
| `\iaAddRnPcEx` | `intarith_check.json` | `resnet18/residual_add/perchannel/summary/intonly_vs_pytorch_exact_frac * 100` | % | resnet18 perchannel: ADD integer identik dengan PyTorch |
| `\iaAddRnPcLsb` | `intarith_check.json` | `resnet18/residual_add/perchannel/summary/intonly_vs_pytorch_max_lsb` | LSB | resnet18 perchannel: selisih maksimum ADD |
| `\iaAddRnMkN` | `intarith_check.json` | `resnet18/residual_add/paper/summary/n_adds` |  | resnet18 paper: jumlah penjumlahan residual |
| `\iaAddRnMkEx` | `intarith_check.json` | `resnet18/residual_add/paper/summary/intonly_vs_pytorch_exact_frac * 100` | % | resnet18 paper: ADD integer identik dengan PyTorch |
| `\iaAddRnMkLsb` | `intarith_check.json` | `resnet18/residual_add/paper/summary/intonly_vs_pytorch_max_lsb` | LSB | resnet18 paper: selisih maksimum ADD |
| `\iaAddMbPtN` | `intarith_check.json` | `mobilenet_v2/residual_add/pertensor/summary/n_adds` |  | mobilenet_v2 pertensor: jumlah penjumlahan residual |
| `\iaAddMbPtEx` | `intarith_check.json` | `mobilenet_v2/residual_add/pertensor/summary/intonly_vs_pytorch_exact_frac * 100` | % | mobilenet_v2 pertensor: ADD integer identik dengan PyTorch |
| `\iaAddMbPtLsb` | `intarith_check.json` | `mobilenet_v2/residual_add/pertensor/summary/intonly_vs_pytorch_max_lsb` | LSB | mobilenet_v2 pertensor: selisih maksimum ADD |
| `\iaAddMbPcN` | `intarith_check.json` | `mobilenet_v2/residual_add/perchannel/summary/n_adds` |  | mobilenet_v2 perchannel: jumlah penjumlahan residual |
| `\iaAddMbPcEx` | `intarith_check.json` | `mobilenet_v2/residual_add/perchannel/summary/intonly_vs_pytorch_exact_frac * 100` | % | mobilenet_v2 perchannel: ADD integer identik dengan PyTorch |
| `\iaAddMbPcLsb` | `intarith_check.json` | `mobilenet_v2/residual_add/perchannel/summary/intonly_vs_pytorch_max_lsb` | LSB | mobilenet_v2 perchannel: selisih maksimum ADD |
| `\iaAddMbMkN` | `intarith_check.json` | `mobilenet_v2/residual_add/paper/summary/n_adds` |  | mobilenet_v2 paper: jumlah penjumlahan residual |
| `\iaAddMbMkEx` | `intarith_check.json` | `mobilenet_v2/residual_add/paper/summary/intonly_vs_pytorch_exact_frac * 100` | % | mobilenet_v2 paper: ADD integer identik dengan PyTorch |
| `\iaAddMbMkLsb` | `intarith_check.json` | `mobilenet_v2/residual_add/paper/summary/intonly_vs_pytorch_max_lsb` | LSB | mobilenet_v2 paper: selisih maksimum ADD |
| `\envVRAM` | `env.json` | `gpu_total_mem_gb` |  | total VRAM GPU (GB) |
| `\envPowerPlan` | `env.json` | `power_plan` | teks | Windows power plan saat run |
| `\envACPower` | `env.json` | `ac_power` | teks | laptop terhubung ke listrik saat run (True/False) |
| `\rnMcOPC` | `stats.json` | `resnet18/mcnemar/fp32__vs__ptq_ort_perchannel/p_value` |  | resnet18 McNemar eksak p: FP32 vs PTQ-pc (ORT, tanpa reduce_range) |
| `\rnMcOPCRR` | `stats.json` | `resnet18/mcnemar/fp32__vs__ptq_ort_perchannel_rr/p_value` |  | resnet18 McNemar eksak p: FP32 vs PTQ-pc-rr (ORT) |
| `\rnMcOMK` | `stats.json` | `resnet18/mcnemar/fp32__vs__ptq_torch_paper/p_value` |  | resnet18 McNemar eksak p: FP32 vs PTQ-mk (ORT) |
| `\rnMcOrtMK` | `stats.json` | `resnet18/mcnemar/ptq_torch_paper__vs__qat_torch_paper/p_value` |  | resnet18 McNemar eksak p: PTQ-mk vs QAT-mk (ORT) |
| `\rnMcTPT` | `stats.json` | `resnet18/mcnemar/torch_fp32__vs__torch_ptq_pertensor/p_value` |  | resnet18 McNemar eksak p: FP32 vs PTQ-pt (PyTorch; H2a) |
| `\rnOPCvsRR` | `onnx_verification.json` | `rnOPCTop - rnOPCRRTop` | pp | resnet18 PTQ-pc - PTQ-pc-rr (ORT): harga bobot 8 bit tanpa reduce_range |
| `\rnOQMKvsMK` | `onnx_verification.json` | `rnOQMKTop - rnOMKTop` | pp | resnet18 QAT-mk - PTQ-mk (ORT) |
| `\rnSatMkAgree` | `saturation_resnet18.json` | `schemes/paper/top1_agreement_pytorch_vs_exact` | % | resnet18 PTQ-mk: kecocokan top-1 kernel PyTorch vs eksak |
| `\rnSatMkExDrop` | `saturation_resnet18.json` | `rnSatMkAccEx - rnSatFP` | pp | resnet18 PTQ-mk dengan kernel eksak - FP32 (citra cek saturasi) |
| `\rnSensAFrac` | `sensitivity_resnet18.json` | `0 - rnSensARec / rnSensDlt * 100` | % | resnet18 pemulihan lapisan teratas sebagai persen penurunan PTQ-pt (subset sensitivitas) |
| `\mbMcOPC` | `stats.json` | `mobilenet_v2/mcnemar/fp32__vs__ptq_ort_perchannel/p_value` |  | mobilenet_v2 McNemar eksak p: FP32 vs PTQ-pc (ORT, tanpa reduce_range) |
| `\mbMcOPCRR` | `stats.json` | `mobilenet_v2/mcnemar/fp32__vs__ptq_ort_perchannel_rr/p_value` |  | mobilenet_v2 McNemar eksak p: FP32 vs PTQ-pc-rr (ORT) |
| `\mbMcOMK` | `stats.json` | `mobilenet_v2/mcnemar/fp32__vs__ptq_torch_paper/p_value` |  | mobilenet_v2 McNemar eksak p: FP32 vs PTQ-mk (ORT) |
| `\mbMcOrtMK` | `stats.json` | `mobilenet_v2/mcnemar/ptq_torch_paper__vs__qat_torch_paper/p_value` |  | mobilenet_v2 McNemar eksak p: PTQ-mk vs QAT-mk (ORT) |
| `\mbMcTPT` | `stats.json` | `mobilenet_v2/mcnemar/torch_fp32__vs__torch_ptq_pertensor/p_value` |  | mobilenet_v2 McNemar eksak p: FP32 vs PTQ-pt (PyTorch; H2a) |
| `\mbOPCvsRR` | `onnx_verification.json` | `mbOPCTop - mbOPCRRTop` | pp | mobilenet_v2 PTQ-pc - PTQ-pc-rr (ORT): harga bobot 8 bit tanpa reduce_range |
| `\mbOQMKvsMK` | `onnx_verification.json` | `mbOQMKTop - mbOMKTop` | pp | mobilenet_v2 QAT-mk - PTQ-mk (ORT) |
| `\mbSatMkAgree` | `saturation_mobilenet_v2.json` | `schemes/paper/top1_agreement_pytorch_vs_exact` | % | mobilenet_v2 PTQ-mk: kecocokan top-1 kernel PyTorch vs eksak |
| `\mbSatMkExDrop` | `saturation_mobilenet_v2.json` | `mbSatMkAccEx - mbSatFP` | pp | mobilenet_v2 PTQ-mk dengan kernel eksak - FP32 (citra cek saturasi) |
| `\mbSensAFrac` | `sensitivity_mobilenet_v2.json` | `0 - mbSensARec / mbSensDlt * 100` | % | mobilenet_v2 pemulihan lapisan teratas sebagai persen penurunan PTQ-pt (subset sensitivitas) |
| `\iaRowBN` | `intarith_check.json` | `resnet18/schemes/pertensor/fc/n_outputs` |  | resnet18 pt fc: jumlah keluaran yang diuji |
| `\iaRowBMiss` | `intarith_check.json` | `1 - resnet18/schemes/pertensor/fc/intonly_vs_pytorch_exact_frac * resnet18/schemes/pertensor/fc/n_outputs` |  | resnet18 pt fc: jumlah keluaran integer yang berbeda dari PyTorch |
| `\rnMcSatMK` | `stats.json` | `resnet18/mcnemar/satcheck_paper_exact__vs__satcheck_paper_pytorch/p_value` |  | resnet18 McNemar eksak p: cek saturasi PTQ-mk: kernel eksak vs PyTorch |
| `\rnMcSatPT` | `stats.json` | `resnet18/mcnemar/satcheck_pertensor_exact__vs__satcheck_pertensor_pytorch/p_value` |  | resnet18 McNemar eksak p: cek saturasi PTQ-pt: kernel eksak vs PyTorch |
| `\rnMcFqPC` | `stats.json` | `resnet18/mcnemar/torch_qat_fq_perchannel__vs__torch_qat_perchannel/p_value` |  | resnet18 McNemar eksak p: H4-ii QAT-pc: graf tersimulasi vs INT8 (PyTorch) |
| `\rnMcFqPT` | `stats.json` | `resnet18/mcnemar/torch_qat_fq_pertensor__vs__torch_qat_pertensor/p_value` |  | resnet18 McNemar eksak p: H4-ii QAT-pt: graf tersimulasi vs INT8 (PyTorch) |
| `\rnMcFqMK` | `stats.json` | `resnet18/mcnemar/torch_qat_fq_paper__vs__torch_qat_paper/p_value` |  | resnet18 McNemar eksak p: H4-ii QAT-mk: graf tersimulasi vs INT8 (PyTorch) |
| `\rnMcPCvsRR` | `stats.json` | `resnet18/mcnemar/ptq_ort_perchannel__vs__ptq_ort_perchannel_rr/p_value` |  | resnet18 McNemar eksak p: PTQ-pc vs PTQ-pc-rr (ORT) |
| `\rnMcOPT` | `stats.json` | `resnet18/mcnemar/fp32__vs__ptq_ort_pertensor/p_value` |  | resnet18 McNemar eksak p: FP32 vs PTQ-pt (ORT) |
| `\rnOPTSpLo` | `benchmark.json` | `resnet18/variants/ptq_ort_pertensor/speedup_vs_fp32/t1_b1/ci95[0]` | x | resnet18 ptq_ort_pertensor: batas bawah IK95 bootstrap speedup b1 1T |
| `\rnOPTSpHi` | `benchmark.json` | `resnet18/variants/ptq_ort_pertensor/speedup_vs_fp32/t1_b1/ci95[1]` | x | resnet18 ptq_ort_pertensor: batas atas IK95 bootstrap speedup b1 1T |
| `\rnOPCRRSpLo` | `benchmark.json` | `resnet18/variants/ptq_ort_perchannel_rr/speedup_vs_fp32/t1_b1/ci95[0]` | x | resnet18 ptq_ort_perchannel_rr: batas bawah IK95 bootstrap speedup b1 1T |
| `\rnOPCRRSpHi` | `benchmark.json` | `resnet18/variants/ptq_ort_perchannel_rr/speedup_vs_fp32/t1_b1/ci95[1]` | x | resnet18 ptq_ort_perchannel_rr: batas atas IK95 bootstrap speedup b1 1T |
| `\rnOQPCSpLo` | `benchmark.json` | `resnet18/variants/qat_torch_perchannel/speedup_vs_fp32/t1_b1/ci95[0]` | x | resnet18 qat_torch_perchannel: batas bawah IK95 bootstrap speedup b1 1T |
| `\rnOQPCSpHi` | `benchmark.json` | `resnet18/variants/qat_torch_perchannel/speedup_vs_fp32/t1_b1/ci95[1]` | x | resnet18 qat_torch_perchannel: batas atas IK95 bootstrap speedup b1 1T |
| `\rnSensN` | `sensitivity_resnet18.json` | `n_eval` |  | resnet18 citra validasi subset sensitivitas |
| `\mbMcSatMK` | `stats.json` | `mobilenet_v2/mcnemar/satcheck_paper_exact__vs__satcheck_paper_pytorch/p_value` |  | mobilenet_v2 McNemar eksak p: cek saturasi PTQ-mk: kernel eksak vs PyTorch |
| `\mbMcSatPT` | `stats.json` | `mobilenet_v2/mcnemar/satcheck_pertensor_exact__vs__satcheck_pertensor_pytorch/p_value` |  | mobilenet_v2 McNemar eksak p: cek saturasi PTQ-pt: kernel eksak vs PyTorch |
| `\mbMcFqPC` | `stats.json` | `mobilenet_v2/mcnemar/torch_qat_fq_perchannel__vs__torch_qat_perchannel/p_value` |  | mobilenet_v2 McNemar eksak p: H4-ii QAT-pc: graf tersimulasi vs INT8 (PyTorch) |
| `\mbMcFqPT` | `stats.json` | `mobilenet_v2/mcnemar/torch_qat_fq_pertensor__vs__torch_qat_pertensor/p_value` |  | mobilenet_v2 McNemar eksak p: H4-ii QAT-pt: graf tersimulasi vs INT8 (PyTorch) |
| `\mbMcFqMK` | `stats.json` | `mobilenet_v2/mcnemar/torch_qat_fq_paper__vs__torch_qat_paper/p_value` |  | mobilenet_v2 McNemar eksak p: H4-ii QAT-mk: graf tersimulasi vs INT8 (PyTorch) |
| `\mbMcPCvsRR` | `stats.json` | `mobilenet_v2/mcnemar/ptq_ort_perchannel__vs__ptq_ort_perchannel_rr/p_value` |  | mobilenet_v2 McNemar eksak p: PTQ-pc vs PTQ-pc-rr (ORT) |
| `\mbMcOPT` | `stats.json` | `mobilenet_v2/mcnemar/fp32__vs__ptq_ort_pertensor/p_value` |  | mobilenet_v2 McNemar eksak p: FP32 vs PTQ-pt (ORT) |
| `\mbOPTSpLo` | `benchmark.json` | `mobilenet_v2/variants/ptq_ort_pertensor/speedup_vs_fp32/t1_b1/ci95[0]` | x | mobilenet_v2 ptq_ort_pertensor: batas bawah IK95 bootstrap speedup b1 1T |
| `\mbOPTSpHi` | `benchmark.json` | `mobilenet_v2/variants/ptq_ort_pertensor/speedup_vs_fp32/t1_b1/ci95[1]` | x | mobilenet_v2 ptq_ort_pertensor: batas atas IK95 bootstrap speedup b1 1T |
| `\mbOPCRRSpLo` | `benchmark.json` | `mobilenet_v2/variants/ptq_ort_perchannel_rr/speedup_vs_fp32/t1_b1/ci95[0]` | x | mobilenet_v2 ptq_ort_perchannel_rr: batas bawah IK95 bootstrap speedup b1 1T |
| `\mbOPCRRSpHi` | `benchmark.json` | `mobilenet_v2/variants/ptq_ort_perchannel_rr/speedup_vs_fp32/t1_b1/ci95[1]` | x | mobilenet_v2 ptq_ort_perchannel_rr: batas atas IK95 bootstrap speedup b1 1T |
| `\mbOQPCSpLo` | `benchmark.json` | `mobilenet_v2/variants/qat_torch_perchannel/speedup_vs_fp32/t1_b1/ci95[0]` | x | mobilenet_v2 qat_torch_perchannel: batas bawah IK95 bootstrap speedup b1 1T |
| `\mbOQPCSpHi` | `benchmark.json` | `mobilenet_v2/variants/qat_torch_perchannel/speedup_vs_fp32/t1_b1/ci95[1]` | x | mobilenet_v2 qat_torch_perchannel: batas atas IK95 bootstrap speedup b1 1T |
| `\mbSensN` | `sensitivity_mobilenet_v2.json` | `n_eval` |  | mobilenet_v2 citra validasi subset sensitivitas |
| `\macRnCifar` | `macs.json` | `gmac_per_image/resnet18_cifar32` | GMAC | GMAC per citra ResNet-18 CIFAR 32x32 |
| `\macMbCifar` | `macs.json` | `gmac_per_image/mobilenet_v2_cifar32` | GMAC | GMAC per citra MobileNetV2 CIFAR 32x32 |
| `\macRnImnet` | `macs.json` | `gmac_per_image/resnet18_imagenet224` | GMAC | GMAC per citra ResNet-18 ImageNet 224 |
| `\macRfImnet` | `macs.json` | `gmac_per_image/resnet50_imagenet224` | GMAC | GMAC per citra ResNet-50 ImageNet 224 |
| `\macImgRatio` | `macs.json` | `train_image_ratio_imagenet_over_cifar` | kali | rasio citra latih ImageNet / CIFAR-10 (45.000) |
| `\macRnPerImg` | `macs.json` | `resnet18_imagenet_over_cifar_per_image` | kali | rasio MAC per citra ResNet-18 ImageNet / CIFAR |
| `\macRnEpoch` | `macs.json` | `resnet18_imagenet_over_cifar_per_epoch` | kali | rasio MAC per epoch ResNet-18 ImageNet / CIFAR |
| `\macRfEpoch` | `macs.json` | `resnet50_imagenet_over_resnet18_cifar_per_epoch` | kali | rasio MAC per epoch ResNet-50 ImageNet / ResNet-18 CIFAR |
| `\runStageOneMin` | `run_all_timing.json` | `resnet18/train/seconds + mobilenet_v2/train/seconds / 60` | menit | tahap 1 (train_fp32 kedua arsitektur): jumlah seconds / 60 |
| `\runStageTwoMin` | `run_all_timing.json` | `resnet18/ptq/seconds + resnet18/qat_perchannel/seconds + resnet18/qat_pertensor/seconds + resnet18/qat_paper/seconds + resnet18/export/seconds + resnet18/bench/seconds + resnet18/sens/seconds + resnet18/intarith/seconds + resnet18/sat/seconds + resnet18/bitwidth/seconds + mobilenet_v2/ptq/seconds + mobilenet_v2/qat_perchannel/seconds + mobilenet_v2/qat_pertensor/seconds + mobilenet_v2/qat_paper/seconds + mobilenet_v2/export/seconds + mobilenet_v2/bench/seconds + mobilenet_v2/sens/seconds + mobilenet_v2/intarith/seconds + mobilenet_v2/sat/seconds + mobilenet_v2/bitwidth/seconds / 60` | menit | tahap 2 (semua tahap lain kedua arsitektur): jumlah seconds / 60 |
| `\runTotalH` | `run_all_timing.json` | `runStageOneMin + runStageTwoMin / 60` | jam | durasi run penuh terukur (jumlah seconds semua tahap) dalam jam |
| `\sensCalib` | `sensitivity_resnet18.json` | `calib_images` |  | citra kalibrasi model PTQ untuk analisis sensitivitas |
| `\iaNimg` | `intarith_check.json` | `resnet18/n_images` |  | citra validasi untuk uji integer per lapisan |
| `\bwCalib` | `bitwidth_resnet18.json` | `calib_images` |  | citra validasi untuk rentang MinMax sweep bit |
| `\satPairImg` | `saturation_resnet18.json` | `pair_images` |  | citra untuk perkiraan pasangan u8*s8 di luar int16 |
| `\cfgMom` | `train_fp32_resnet18.json` | `hparams/momentum` |  | momentum SGD |
| `\cfgBS` | `train_fp32_resnet18.json` | `hparams/batch_size` |  | ukuran batch pelatihan FP32 |
