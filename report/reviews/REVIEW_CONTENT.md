# REVIEW_CONTENT: validasi isi laporan E1 (Jacob dkk., CVPR 2018)

Validator: agen validator konten, 6 Des 2026. Yang diperiksa: `report/main.tex` (661 baris), `report/numbers.tex`,
`report/references.bib`, `report/PLACEHOLDERS.md`, `docs/PAPER_NOTES_E1.md`, `docs/paper_targets.json`, semua `src/*.py`
(termasuk `sensitivity.py`, `intarith_check.py`, `make_figures.py`, dan `run_all.py`, yang sudah ada walaupun laporan
menganggapnya belum ada), `results_smoke/*.json`, serta `IF5152-Project-Assignment.md` (track E1, Sec. 4, rubrik).
Klaim paper yang meragukan dicek langsung ke ar5iv (1712.05877). Folder `results/` (run penuh) belum ada, jadi semua
angka eksperimen masih placeholder. Itu sesuai harapan dan bukan temuan.

Tingkat keparahan: **kritis** = salah fakta, tidak cocok dengan kode, atau kehilangan nilai rubrik; **sedang** = akan
ditandai dosen yang ketat; **minor** = kerapian atau ketelitian.

Ringkasan: **5 kritis, 12 sedang, 13 minor.**

---

## 1. Angka dan klaim paper vs PAPER_NOTES / paper_targets.json / ar5iv

### 1.1 Yang sudah benar (tidak perlu diubah)
| Lokasi (baris main.tex) | Klaim | Status |
|---|---|---|
| 62–63, 168–169, 338–340 | Tabel 4.1: 76,4/78,0/78,8 → 74,9/76,6/76,7; turun 1,5/1,4/2,1 pp | cocok dengan JSON `table_4_1` |
| 169–170 | "within 2%" vs ResNet-150 turun 2,1 pp; tidak ada kata "top-1" | dicek di ar5iv: benar |
| 171–172 | Appendix D.1: momentum 0,9, batch 32, LR 1e-5 ×0,1/30 epoch, delay 500k, 50 worker, ~100 epoch | cocok |
| 172–174 | latensi hanya untuk MobileNet, Snapdragon 835 big/LITTLE dan 821, gemmlowp vs Eigen, tanpa latensi ResNet | cocok |
| 63, 175, 196, 377–380 | rasio 1,13–1,98× (T4.4) dan 1,49–2,19× (T4.6); 1,36/1,13, 1,98/1,85, 2,19/1,91, 1,57/1,49 | cocok dengan `derived_*` |
| 176, 193 | tidak ada eksperimen PTQ; T4.2 = BWN/TWN/INQ/FGQ | dicek di ar5iv: benar |
| 177–178 | rentang bobot antar-channel ">100×" | dicek di ar5iv: "more than 100×" |
| 104–105 | $M\in(0,1)$ empiris, $M_0\in[0{,}5;1)$, int32 | cocok |
| 110–111 | paper tidak memakai istilah per-channel/simetrik; bobot int8 di [−127,127] | dicek di ar5iv: kedua kata itu tidak ada |
| 114–118 | Pers. 12, $n=2^8$, EMA "mendekati 1", delay 50k–2M, Pers. 14 | cocok |
| 119–121 | STE tidak disebut paper | dicek di ar5iv: tidak ada "straight-through" |
| 190, 341–342 | T4.3: ReLU6 78,4→75,4 (−3,0), ReLU 78,3→74,2 (−4,1) | cocok |
| 276–277 | Sec. 2.3: overhead zero-point kecil kecuali N sangat kecil | cocok (paper: "anything but the smallest values of N") |
| 412–413 | Appendix B: RSHL membulatkan seri ke atas | cocok |
| 400 | T4.6 DM100% 2,19×, DM25% 1,57× (big) | cocok |
| 403–404 | Addition mahal (Appendix A) | cocok |

Tidak ditemukan angka paper yang dikarang, nomor tabel yang salah, atau hardware yang salah. Laporan juga tidak
mengklaim paper menjalankan PTQ, menamai STE, atau memakai per-channel. Atribusi ke paper ditulis hati-hati.

### 1.2 Temuan

**[S2] sedang: "7-bit" di Tabel 4.3 diatribusikan hanya ke aktivasi**
- Lokasi: §IV, baris 273–274; §VI-A, baris 473.
- Masalah: paper membuat varian 7-bit dengan mengatur $n=2^7$ di Pers. 12, dan $n$ "fixed for all layers". Artinya
  bobot dan aktivasi sama-sama 7-bit, bukan aktivasi saja.
- Bukti (ar5iv): "setting the number of quantization levels in equation 12 to n=2^7".
- Perbaikan baris 273–274: ganti dengan
  `Pada Tabel~4.3 paper, kuantisasi 7-bit ($n=2^7$ pada Pers.~12, untuk bobot dan aktivasi) menurunkan akurasi Inception v3 ReLU6 0,4\pp{} lebih banyak daripada 8-bit.`
  Baris 473: lihat K1 (analogi ini harus ditulis ulang).

**[M3] minor: label klaim melompati (d)**
- Lokasi: Tabel I (baris 190–199) dan Kesimpulan (594–597). Label yang dipakai (a), (b), (c), (e).
- Masalah: (d) (ReLU6, dari PAPER_NOTES §6) tidak diuji, sehingga pembaca mencari (d).
- Perbaikan: ganti (e) menjadi (d) di Tabel I, abstrak, §V-C, dan Kesimpulan. Bisa juga menambah catatan kaki di
  Tabel I: `Klaim (d) paper (ReLU6 lebih ramah kuantisasi, Tabel~4.3) tidak diuji; lihat Keterbatasan.`

---

## 2. Angka non-placeholder: dapat dilacak atau tidak

### 2.1 Nilai lingkungan dan default kode di numbers.tex
| Makro | Nilai | Sumber | Status |
|---|---|---|---|
| `\envCPU` | AMD Ryzen 9 6900HS | env.json: "AMD Ryzen 9 6900HS with Radeon Graphics" | OK |
| `\envCores` | 16 | env.json `logical_cores` 16 (`torch_num_threads_default` 8 = core fisik) | OK, lihat M1 |
| `\envGPU` | RTX 3060 Laptop | "NVIDIA GeForce RTX 3060 Laptop GPU" | OK |
| `\envTorch` | 2.6.0+cu124 | env.json, requirements.txt | OK |
| `\envTV` | 0.21.0 | env.json **0.21.0+cu124** | M1 |
| `\envORT` / `\envONNX` | 1.27.0 / 1.22.0 | env.json | OK |
| `\envPy` / `\envCUDA` / `\envQEngine` | 3.12.4 / 12.4 / x86 | env.json | OK |
| `\cfgEpochs` 30, `\cfgLR` 0,1 | train_fp32.py default | OK |
| `\cfgQATepochs` 5, `\cfgQATlr` 1e-3, `\cfgFreezeBN` 2, `\cfgFreezeObs` 3 | qat.py default (`ep > freeze_*` → beku mulai epoch 3/4 = "setelah epoch 2/3") | OK |
| `\cfgCalib` 16, `\cfgCalibBS` 32 | ptq.py/export_onnx.py default | OK (sensitivity.py memakai **8**×32, lihat K3) |
| `\cfgWarm` 20, `\cfgIters` 200, `\cfgItersB` 50 | benchmark.py default | OK (warm-up batch-32 = max(2, 20//4) = **5**, tidak disebut; S6) |
| `\cfgOpset` 17 | export_onnx.py | OK |
| `onnxscript` tidak terpasang | `find_spec('onnxscript')` = None | OK |
| backend: x86, fbgemm, onednn, tanpa qnnpack | env.json `quantized_engines_supported` | OK |

### 2.2 Angka hitam di main.tex yang tidak berasal dari placeholder

**[S1] sedang: estimasi "biaya per epoch sekitar 1.400× lebih besar" salah secara teknis**
- Lokasi: §III-F, baris 258–259.
- Masalah: 28,5× (jumlah citra) × 49× (piksel) mengasumsikan FLOP per citra sebanding dengan piksel. ResNet-18 versi
  CIFAR di kode **membuang downsampling stem** (conv1 3×3 stride 1, tanpa maxpool), sehingga layer1 berjalan pada
  32×32. Dengan angka umum yang perlu dicek, ResNet-18 ImageNet sekitar 1,8 GMAC/citra dan ResNet-18 CIFAR sekitar
  0,56 GMAC/citra. Rasio per citra hanya sekitar 3,3×, jadi per epoch sekitar 90–95×. Untuk ResNet-50 (target Tabel 4.1,
  sekitar 4,1 GMAC) rasionya sekitar 200×. Angka 1.400× tidak dapat dilacak ke kode.
- Bukti: models.py, "conv1 = 3x3, stride 1, padding 1 ... maxpool -> Identity".
- Perbaikan: hitung MAC kedua model (misalnya `torch.utils.flop_counter.FlopCounterMode` pada input 1×3×32×32 dan
  1×3×224×224), simpan ke JSON, lalu tulis:
  `\emph{CIFAR-10 menggantikan ImageNet} karena ImageNet memiliki sekitar 28,5\x{} lebih banyak citra latih, dan satu citra 224$\times$224 membutuhkan \TBD{flops: rasio}\x{} lebih banyak MAC daripada citra 32$\times$32 pada ResNet-18 versi CIFAR kami (yang tidak melakukan \emph{downsampling} di \emph{stem}). Biaya per epoch karenanya sekitar \TBD{flops: rasio epoch}\x{} lebih besar. Dengan waktu step terukur \rnStepMs{} ms, protokol 100 epoch paper diperkirakan memakan \TBD{ekstrapolasi} jam GPU, sehingga yang dibandingkan adalah \emph{selisih} float--INT8.`
  Ekstrapolasi step-time ini juga diminta tugas (Sec. 4.3, "step-time extrapolation").

**[S5] sedang: "selisih di bawah sekitar 0,3 pp tidak dapat dibedakan dari variasi antar-run" tidak punya sumber**
- Lokasi: Kesimpulan, baris 598–599.
- Masalah: hanya ada satu seed, jadi variasi antar-run tidak pernah diukur. Angka 0,3 pp dikarang.
- Perbaikan: pakai galat sampling set uji yang dapat dihitung. Pada 10.000 citra dan akurasi $p\approx0{,}93$,
  $\mathrm{SE}=\sqrt{p(1-p)/n}\approx0{,}26$ pp (IK95% sekitar ±0,5 pp). Untuk pasangan FP32/INT8 pada citra yang sama,
  uji McNemar dari logit yang sudah disimpan lebih tepat. Teks pengganti:
  `Keterbatasannya: satu \emph{seed} per konfigurasi, sehingga variasi antar-run tidak terukur; galat sampling set uji 10.000 citra saja sekitar $\pm$\TBD{ci95}\pp{} (IK 95\%, binomial), dan signifikansi selisih FP32--INT8 diuji dengan McNemar (\TBD{p-value}); ...`
  Bila waktu cukup, jalankan QAT-pt dan PTQ dengan 3 seed (QAT hanya 5 epoch) dan laporkan rata-rata ± sd.

**[K5-a] kritis: klaim proses di Audit AI yang tidak terverifikasi** (lihat juga K5)
- Lokasi: §VII, baris 577 dan 580–585.
- Masalah: (1) "Angka tabel diekstraksi dua kali secara independen ... kedua hasilnya cocok": tidak ada log atau berkas
  yang membuktikannya. (2) "makro placeholder yang diisi otomatis dari results/" dan "angka eksperimen diisi otomatis
  dari results/*.json": **tidak ada skrip pengisi** di `src/` atau `tools/` (grep `numbers.tex`/`placeholders.json`
  kosong). (3) "Semua keluaran diperiksa dan dijalankan ulang oleh mahasiswa": klaim tentang mahasiswa yang belum
  dikonfirmasi.
- Bukti: "kedua hasilnya cocok"; "diisi otomatis dari \texttt{results/*.json}".
- Perbaikan: hapus atau ubah menjadi placeholder sampai ada buktinya, misalnya
  `(1) Ekstraksi Tabel~4.1--4.8 dan Appendix~D ke \texttt{docs/paper\_targets.json}, lalu dicocokkan manual dengan ar5iv oleh \TBD{AI\_AUDIT\_LOG: siapa/kapan}.`
  Bila pengisian otomatis dipertahankan, skrip `tools/fill_numbers.py` harus benar-benar dibuat lebih dulu.

---

## 3. Metodologi di laporan vs implementasi di src/

| Aspek | Laporan | Kode | Status |
|---|---|---|---|
| Split | 45k/5k permutasi seed 42 + 10k uji | `split_indices` randperm seed 42 | cocok |
| Stem ResNet-18 | 3×3 s1, tanpa maxpool | sama | cocok |
| MobileNetV2 | stride conv pertama dan tahap kedua = 1, peta akhir 4×4, ReLU | `CIFAR_MBV2_SETTING`, `features[0][0].stride=(1,1)`, `--act relu` | cocok |
| Training FP32 | SGD Nesterov, wd 5e-4, warm-up 1 epoch + kosinus per iterasi, batch 128, AMP, best-val | sama (+ channels_last, `drop_last` → 351 step/epoch) | cocok |
| Fusi PTQ | Conv–BN(–ReLU) eager, engine x86 | `fuse_model(is_qat=False)` | cocok |
| qconfig per-channel | histogram akt. uint8, bobot int8 simetrik per channel | `get_default_qconfig('x86')` | cocok |
| qconfig per-tensor | MinMax akt., bobot int8 afin per tensor | sama, `reduce_range=True` untuk aktivasi | cocok |
| QAT | ConvBn QAT, 5 epoch, SGD Nesterov 1e-3 kosinus, tanpa AMP, BN beku >2, observer beku >3, seleksi val INT8 | sama | cocok |
| Ekspor | TorchScript `dynamo=False`, opset 17, batch dinamis | sama | cocok |
| ORT PTQ | QDQ, U8/S8, MinMax, 16×32 citra val yang sama | sama | cocok, tetapi lihat S3 (bobot **simetrik**) dan K1 (`reduce_range` = **bobot** 7-bit) |
| Benchmark | CPU EP, ENABLE_ALL, sequential, inter 1, intra {1,4}; 20+200; b32 50 | sama | cocok (S6) |
| Sensitivitas | lihat K3 | lihat K3 | **tidak cocok** |
| Uji integer | lihat K4 | lihat K4 | **tidak cocok** |
| Gambar | `report/figures/*.pdf|png`, `size_bar` | `results/figures/*.png`, `model_size.png` | **tidak cocok** (S8) |

**[K1] kritis: `reduce_range` ONNX Runtime mengkuantisasi BOBOT ke 7 bit, bukan aktivasi**
- Lokasi: §III-C baris 235–236; §IV baris 270–275 dan Tabel II baris 293; §VI-A baris 472–473.
- Masalah: laporan menyamakan varian ORT `ptq_ort_perchannel_rr` dengan aktivasi 7-bit PyTorch dan dengan "8-bit vs
  7-bit" di Tabel 4.3. Docstring ORT 1.27 yang terpasang menyatakan `reduce_range` mengkuantisasi bobot dengan 7 bit.
  Di PyTorch (x86) yang direduksi adalah aktivasi. Keduanya mencegah saturasi int16 `VPMADDUBSW` (u8×s8, dua hasil kali
  per lane) dari sisi yang berbeda. Jadi selisih PTQ-pc vs PTQ-pc-rr mengukur harga **bobot 7-bit** pada ORT.
- Bukti (onnxruntime/quantization/quantize.py): "reduce_range: quantize weights with 7-bits. It may improve the accuracy ... non-VNNI".
- Perbaikan:
  - Baris 235–237: `... dalam varian per-channel, per-tensor, dan per-channel dengan \texttt{reduce\_range} (pada ONNX Runtime, opsi ini mengkuantisasi \emph{bobot} ke 7 bit) sebagai diagnostik saturasi AVX2 tanpa VNNI \cite{ortquant}.`
  - Baris 270–275: `... gap yang paling halus adalah \emph{reduce range}. Instruksi AVX2 \texttt{VPMADDUBSW} menjumlahkan dua hasil kali u8$\times$s8 ke int16 jenuh, sehingga pada CPU tanpa VNNI salah satu operand harus dibatasi ke 7 bit. PyTorch (x86/fbgemm) membatasi \emph{aktivasi}, sedangkan opsi \texttt{reduce\_range} ONNX Runtime membatasi \emph{bobot} \cite{ptquant,ortquant}. Trik ini analog dengan pembatasan bobot ke $[-127,127]$ di Appendix~B paper ... PyTorch melaporkan kapabilitas CPU kami (\envCPU, Zen~3+) sebagai AVX2; tanpa VNNI, kernel U8S8 ORT tanpa \texttt{reduce\_range} berisiko jenuh, dan varian \texttt{reduce\_range} mengukur harga bobot 7-bit.`
  - Tabel II baris 293: `Aktivasi uint8 (PyTorch: 7 bit); ORT \texttt{rr}: bobot 7 bit`.
  - Baris 472–473: `Selisih PTQ-pc dan PTQ-pc-rr di ONNX Runtime mengukur harga bobot 7-bit (atau, bila PTQ-pc lebih buruk, efek saturasi U8S8 pada AVX2), bukan harga aktivasi 7-bit.`
- Catatan: smoke run ResNet-18 ORT PTQ memberi max|Δlogit| 14.826 vs FP32 (bandingkan 68,8 untuk `ptq_torch_*`).
  Model smoke belum terlatih, jadi ini bukan bukti, tetapi cek ulang di run penuh. Jika angka ini tetap besar,
  saturasi U8S8 pada AVX2 adalah kandidat akar masalah dan layak dibahas sebagai temuan.

**[K3] kritis: deskripsi dan makro sensitivitas tidak cocok dengan `src/sensitivity.py`**
- Lokasi: §III-E baris 250–255; §VI-B baris 476–479; Gambar 3 baris 517–520; Tabel VII baris 526–540; baris 546–547;
  numbers.tex blok `sensitivity_*`; PLACEHOLDERS asumsi 2.
- Masalah:
  1. Kunci yang dipakai makro (`ranked[i]`, `sqnr_median_db`, `max_channel_range_ratio`,
     `median_channel_range_ratio`, `depthwise_median_channel_range_ratio`) **tidak ada**. Kode menulis
     `schemes/<scheme>/top5_sensitive[i]/{layer,kind,recovery_pp,act_sqnr_db,...}`, `schemes/<scheme>/layers[...]`,
     `mean_by_kind`, dan CSV `weight_stats_<arch>.csv`.
  2. Metrik rentang di laporan adalah "rasio rentang bobot maksimum/minimum antar-channel". Kode tidak menyimpan rentang
     channel maksimum. Yang ada: `w_tensor_range`, `w_ch_range_median`, `w_ch_range_min`,
     `w_range_ratio_tensor_over_median_ch`, `levels_median_ch_pertensor`, dan `frac_ch_below_8_levels_pertensor`.
  3. "Pemulihan akurasi **uji**" (caption Tabel VII): kode mengukur di **subset validasi 2.000 citra** yang terpisah
     dari citra kalibrasi.
  4. Kalibrasi sensitivitas memakai **8×32** citra, bukan 16×32 seperti PTQ utama, sehingga akurasi all-INT8 di sini
     tidak sama dengan Tabel V.
  5. SQNR yang dihitung adalah SQNR **aktivasi kumulatif** (galat menumpuk sepanjang jaringan) pada **satu batch
     32 citra**, bukan SQNR per layer terisolasi. Rumus di baris 251 benar, tetapi sifat kumulatifnya perlu disebut.
  6. Kode juga menghitung SQNR bobot per-tensor vs per-channel. Ini bukti langsung untuk klaim (b) dan belum dipakai.
- Bukti: sensitivity.py, "measured on a validation subset that is disjoint from the calibration images".
- Perbaikan:
  - Baris 250–254: `Sensitivitas per layer diukur pada PTQ per-tensor dan per-channel (8$\times$32 citra kalibrasi): (i) SQNR aktivasi kumulatif, $10\log_{10}(\|y\|^2/\|y-\hat y\|^2)$, antara keluaran FP32 dan INT8 ter-\emph{dequantize} pada layer yang sama; (ii) pemulihan akurasi bila hanya satu layer dibiarkan FP32, diukur pada 2.000 citra validasi yang terpisah dari citra kalibrasi; (iii) statistik bobot setelah BN folding: rasio rentang tensor terhadap rentang channel (median dan minimum), jumlah level yang dipakai channel median pada skema per-tensor, dan SQNR bobot per-tensor vs per-channel.` Hapus komentar di baris 255.
  - Baris 476–478: ganti dengan rasio yang memang dihitung, misalnya `Rasio rentang tensor terhadap rentang channel terkecil dalam satu layer (batas atas rasio maks/min antar-channel) mencapai ...`. Alternatifnya, minta agen kode menambahkan `w_ch_range_max` agar rasio maks/min sesuai definisi paper. Hati-hati: channel mati membuat `w_ch_range_min≈0` dan rasionya meledak, jadi laporkan juga median.
  - Caption Tabel VII: `Rec.\ = pemulihan akurasi validasi (pp, 2.000 citra terpisah dari kalibrasi) bila hanya layer itu FP32.`
  - numbers.tex: petakan `\rnSensAName` → `sensitivity_resnet18.json: schemes/pertensor/top5_sensitive[0]/layer` (+`kind`), `...Sqnr` → `act_sqnr_db`, `...Rec` → `recovery_pp`. Median SQNR dan rasio rentang harus dihitung dari `layers[*]` oleh skrip pengisi, atau ditambahkan ke kode.

**[K4] kritis: deskripsi dan makro uji aritmetika integer tidak cocok dengan `src/intarith_check.py`, dan penjelasan sumber galatnya bertentangan dengan kode**
- Lokasi: abstrak baris 69–70; Tabel I baris 198–199; §III-E baris 253–254; §V-C baris 409–413; numbers.tex blok `intarith.json`.
- Masalah:
  1. File yang ditulis kode adalah `intarith_check.json`, bukan `intarith.json`, dengan struktur
     `<arch>/schemes/<scheme>/<layer>/...`. Kunci yang benar: `M_example`, `M0_example`, `n_shift_example`, `M_range`,
     `n_outputs`, `intonly_vs_pytorch_exact_frac`, `intonly_vs_pytorch_max_lsb`, `floatreq_vs_pytorch_exact_frac`,
     `eq7_expanded_equals_direct`, dan `acc_fits_int32`. Makro memakai `M_real`, `M0`, `num_outputs`,
     `exact_match_frac`, `max_lsb_diff`, yang tidak ada.
  2. Uji tidak dilakukan pada "satu layer". Kode menguji conv-ReLU pertama setelah stem, satu depthwise (MobileNetV2),
     dan layer `fc`, pada dua skema, dari model **PTQ**, dengan 8 citra validasi. Pada per-channel, $M$ berbeda per
     channel (`M_range`), jadi satu nilai $M$/$M_0$/$n$ hanya contoh.
  3. Baris 412 menyebut selisih 1 LSB "paling mungkin berasal dari pembulatan seri". Docstring kode sendiri menyatakan
     fbgemm melakukan *requantization* dalam float (round-half-even), bukan dengan pengali fixed-point gemmlowp, dan
     referensi float-requant dibuat untuk membuktikannya. Pada smoke run, int-only cocok 99,96% (maks 1 LSB) sedangkan
     float-requant cocok 100%. Sumber selisihnya dapat ditunjukkan langsung, tidak perlu ditebak.
  4. Kode juga memverifikasi bahwa ekspansi Pers. (7)–(8) identik dengan bentuk langsung, dan bahwa akumulator muat di
     int32. Keduanya belum dilaporkan.
- Bukti: intarith_check.py, "fbgemm requantizes in *float* ... not with the gemmlowp fixed-point multiplier".
- Perbaikan §V-C (pertahankan kondisional sampai angka masuk):
  `Uji ini adalah verifikasi tambahan, bukan replikasi tabel, karena paper hanya memberi derivasi. Pada model PTQ, tiga layer diuji (\emph{conv}-ReLU pertama setelah \emph{stem}, satu \emph{depthwise} pada MobileNetV2, dan \texttt{fc}) dengan 8 citra validasi. Ekspansi \emph{zero-point} Pers.~(7)--(8) menghasilkan akumulator yang identik dengan bentuk langsung, dan semua akumulator muat di int32 (\TBD{intarith\_check: acc\_abs\_max\_frac\_of\_int32}). Pada layer \iaLayer{} (per-tensor), $M=$~\iaM{} dinormalisasi menjadi $M_0=$~\iaMzero{} dengan $n=$~\iaShift; pada per-channel, $M$ berbeda per channel (\TBD{M\_range}). Dari \iaCount{} elemen, \iaExact\% identik bit demi bit dengan kernel INT8 PyTorch (maks.\ \iaMaxLSB{} LSB). Dengan \emph{requantization} float \iaFloatExact\% identik, sehingga sisa selisih dapat dijelaskan oleh cara fbgemm melakukan \emph{requantization} dalam float, bukan oleh galat jalur integer. Bila ini terkonfirmasi, kesetaraan Pers.~(1)--(11) dengan kernel x86 hanya berlaku sampai 1 LSB.`
  Abstrak baris 69: `Uji numerik Pers.~(1)--(11) pada tiga layer menghasilkan \iaExact\% ...`. Tabel I: `satu layer` → `tiga layer`.
  numbers.tex: ubah semua kunci ke `intarith_check.json: resnet18/schemes/pertensor/layer1.0.conv1/<kunci yang benar>`.

**[S3] sedang: "per-tensor = paling dekat dengan paper" masih berbeda dari paper di beberapa titik, dan PTQ-pt ORT ≠ PTQ-pt PyTorch**
- Lokasi: abstrak baris 66–68; §III-B baris 223–228; Tabel II baris 292–294.
- Masalah:
  1. PyTorch QAT-pt: aktivasi tetap **7-bit** (`reduce_range=True`). Rentang bobot memakai `MovingAverageMinMaxObserver`
     (EMA, `averaging_constant` bawaan 0,01), bukan $[\min w,\max w]$ seketika seperti Sec. 3.1. Bobot int8 memakai
     [−128,127], bukan [−127,127]. BN folding memakai koreksi ala Krishnamoorthi (statistik batch vs *running*), bukan
     Pers. 14 apa adanya.
  2. ORT PTQ-pt (`ptq_ort_pertensor`): bobot int8 **simetrik** per tensor (`WeightSymmetric` bawaan True) dan aktivasi
     **8-bit penuh**, sedangkan PyTorch PTQ-pt memakai bobot afin dan aktivasi 7-bit. Abstrak mengutip `\mbOPTDlt` (ORT)
     sebagai "PTQ per-tensor" tanpa menyebut perbedaan ini.
- Bukti: models.py, "observer=MovingAverageMinMaxObserver ... reduce_range=rr"; ORT, "WeightSymmetric ... (default is True)".
- Perbaikan: tambahkan setelah baris 226:
  `Skema per-tensor tetap berbeda dari paper: aktivasi 7 bit (PyTorch), rentang bobot QAT dari EMA min/max, bobot int8 $[-128,127]$, dan koreksi BN folding ala \cite{krishnamoorthi2018quantizing}. Pada ONNX Runtime, varian per-tensor memakai bobot int8 simetrik dan aktivasi 8 bit penuh.`
  Di Tabel II baris "Skema", tambahkan `ORT per-tensor: bobot simetrik`.

**[S4] sedang: sumber selisih PTQ PyTorch vs ORT diklaim sebagai fakta, dan klaimnya hanya benar untuk per-channel**
- Lokasi: §VI-A baris 471–472.
- Masalah: frasa "(histogram 7 bit vs MinMax 8 bit)" hanya berlaku untuk per-channel. Untuk per-tensor, PyTorch juga
  MinMax (7-bit, bobot afin) dan ORT MinMax (8-bit, bobot simetrik). Frasa "bukan dari galat ekspor" belum dibuktikan.
  Buktinya sudah tersedia di kode: varian `ptq_torch_<scheme>` (model PTQ PyTorch yang diekspor ke QDQ), dengan
  `top1_agreement` terhadap model PyTorch-nya.
- Bukti: "bukan dari galat ekspor; kesepakatan top-1 keduanya \rnVerTorchAgree\%".
- Perbaikan: `Selisih PTQ PyTorch dan ONNX Runtime pada skema yang sama dapat berasal dari \emph{quantizer} yang berbeda (per-channel: histogram 7 bit vs MinMax 8 bit; per-tensor: bobot afin vs simetrik, aktivasi 7 vs 8 bit). Galat ekspor diuji terpisah: model PTQ PyTorch yang diekspor ke QDQ sepakat \TBD{onnx\_verification: ptq\_torch\_perchannel/top1\_agreement}\% dengan model asalnya.`

**[S12] sedang: jalur ekspor QAT fake-quant tidak menjalankan kernel INT8**
- Lokasi: §IV-A baris 315–317.
- Masalah: jalur kedua (`fake_quantize_per_*_affine` berskala beku) disajikan sebagai alternatif yang setara. Di smoke
  run, `qat_fakequant_*` memiliki 20 (ResNet-18) dan 52 (MobileNetV2) **Conv float** dengan `executes_int8=False`,
  karena Conv–BN QAT tetap ada di graph dan Q/DQ tidak ter-*fuse* ke QLinearConv. Ini temuan friksi yang berharga.
- Bukti: onnx_verification.json (smoke), `qat_fakequant_perchannel`: `float_conv_nodes` 20, `executes_int8` False.
- Perbaikan: tambahkan `Pada jalur kedua, Conv--BN QAT tetap ada di graph sehingga ONNX Runtime menjalankan \TBD{onnx\_verification: qat\_fakequant\_perchannel/float\_conv\_nodes} Conv float: graph itu hanya \emph{mensimulasikan} INT8. Karena itu model QAT utama adalah model yang sudah dikonversi.`

---

## 4. Kesahihan metodologi (dari sudut pandang dosen yang ketat)

**[S-cal] sedang: ablasi kalibrasi dievaluasi di set UJI, bertentangan dengan pernyataan protokol**
- Lokasi: §III-A baris 208–209 vs Tabel VI baris 488 dan baris 509–510; ptq.py `--ablation-eval` default `test`.
- Masalah: baris 208–209 menyatakan set uji "hanya untuk angka akhir", tetapi seluruh kurva kalibrasi (8 titik per
  model) dihitung di set uji. Pembelaan "16 batch ditetapkan sebelum ablasi" masuk akal, tetapi akan tetap ditandai.
  Validasi 5.000 citra cukup besar, dan citra kalibrasi bisa dipisahkan (64×32 = 2.048 citra pertama untuk kalibrasi,
  2.952 sisanya untuk evaluasi).
- Bukti: ptq.py, `default="test"`; main.tex, "set uji hanya untuk angka akhir".
- Perbaikan: jalankan `ptq.py ... --ablation-eval val`. Agen kode sebaiknya mengevaluasi pada citra val yang **tidak**
  dipakai kalibrasi, karena saat ini `eval_split=val` memakai seluruh val termasuk citra kalibrasi. Lalu ubah caption
  Tabel VI: `Akurasi validasi top-1 (\%, citra validasi di luar citra kalibrasi) ...`. Jika tetap di set uji, tambahkan
  di baris 209: `Satu-satunya pengecualian adalah ablasi kalibrasi (Subbagian~VI-C), yang dievaluasi di set uji tanpa dipakai untuk memilih konfigurasi apa pun.`

**[S5]** satu seed tanpa ukuran ketidakpastian: lihat §2.2.

**[S6] sedang: protokol latensi**
- Lokasi: §III-D baris 242–247.
- Masalah: (1) setiap varian diukur satu kali secara berurutan dalam satu proses, tanpa pengulangan atau urutan
  berselang-seling, sehingga efek suhu dan turbo menumpuk ke varian yang diukur belakangan. (2) Power plan Windows dan
  status AC tidak dicatat. (3) Warm-up batch 32 = 5 iterasi, tidak disebut. (4) 4 thread pada CPU 8 core/16 thread
  tanpa *affinity*. (5) Waktu `perf_counter` mencakup overhead Python/binding `sess.run`, yang relatif besar untuk model
  32×32 batch 1. Overhead ini menekan rasio speedup ke arah 1×.
- Perbaikan: tambahkan di baris 247:
  `Batch 32 didahului 5 iterasi \emph{warm-up}. Semua varian diukur dalam satu proses pada laptop terhubung listrik (power plan: \TBD{env}); waktu mencakup overhead pemanggilan Python, yang relatif besar pada input 32$\times$32.`
  Bila memungkinkan, ulangi benchmark 3 kali dengan urutan varian diacak dan laporkan rentang median.

**[M14] minor: rasio x86 vs ARM**
- Lokasi: Tabel IV baris 369–385; kriteria (c) baris 197.
- Masalah: kolom kanan mencampur b1/1T dengan throughput b32/4T. Paper hanya memberi rasio 1 core. Kriteria "Speedup
  >1×" sangat longgar.
- Perbaikan caption: `... Hanya kolom pertama (b1, 1 thread) yang sebanding dengan rasio paper; kolom kedua (b32, 4 thread) adalah konteks \emph{throughput}. Perbandingan lintas arsitektur (ARM gemmlowp vs x86 MLAS) bersifat kualitatif.`

**[M6] minor: konvensi tanda**
- Lokasi: numbers.tex (semua `*Dlt`), PLACEHOLDERS baris 10–11.
- Masalah: laporan memakai Δ = INT8 − FP32 (negatif = turun), sedangkan kode memakai `drop_vs_fp32` = FP32 − INT8 dan
  `sensitivity.drop_pp` = FP32 − INT8. Teks laporan sudah konsisten. Risikonya ada di skrip pengisi.
- Perbaikan: skrip pengisi harus menghitung `Dlt` dari `test_top1`/`onnx_top1` dan **tidak** membaca `drop_vs_fp32`.
  Tambahkan juga ke caption Tabel V: `($\Delta<0$ = turun)`.

**[S9] sedang: puncak memori GPU tidak dicatat kode**
- Lokasi: Tabel II baris 302–303 (`\rnPeakMem`); train_fp32.py tidak memanggil `torch.cuda.max_memory_allocated()`.
- Masalah: tugas (Sec. 4.3) menyebut `torch.cuda.max_memory_allocated()` sebagai bukti, dan rubrik meminta
  "honest hardware/metric reporting". Placeholder ini akan tetap kosong. VRAM total GPU (6 GB) juga tidak dicatat di
  env.json.
- Perbaikan: minta agen kode menambahkan `torch.cuda.reset_peak_memory_stats()` sebelum training, menyimpan
  `max_memory_allocated_gb` di `train_fp32_<arch>.json` dan `qat_<arch>_<scheme>.json`, serta menambahkan
  `gpu_total_mem_gb` (`torch.cuda.get_device_properties(0).total_memory`) di env.json. Bila tidak sempat, hapus frasa
  `puncak memori \rnPeakMem{} GB` dari Tabel II.

**[M13] minor: interpretasi ablasi kalibrasi**
- Lokasi: baris 510–511.
- Masalah: jenuhnya akurasi pada 4–16 batch tidak membuktikan galat "didominasi bobot". Itu hanya menunjukkan bahwa
  estimasi rentang aktivasi sudah stabil. Tabel 4.7 menguji lebar bit (atribut wajah), bukan ukuran kalibrasi.
- Perbaikan: `Jika akurasi jenuh pada 4--16 batch, estimasi rentang aktivasi sudah stabil, sehingga sisa galat PTQ berasal dari granularitas bobot atau pembulatan; pembanding langsungnya adalah PTQ-pt-hist vs PTQ-pc (Tabel~V) dan SQNR bobot per-tensor vs per-channel (Subbagian~VI-D).`

**[M12] minor:** baris 482–483, "BN folding memperburuk hal ini" ditulis sebagai fakta. Kode hanya menghitung statistik
bobot setelah fold. Tulis secara kondisional (`dapat memperburuk ... karena`) atau tambahkan statistik sebelum fold.

---

## 5. Cakupan vs tugas dan rubrik

| Bagian wajib (Sec. 4) / rubrik | Status | Catatan |
|---|---|---|
| 1. Klaim paper: tabel tepat, hardware, dataset, hyperparameter | lengkap | §II, Tabel I |
| 2. Gap lingkungan: akselerator, versi, hyperparameter tak terdokumentasi, konflik dependensi | lengkap | perbaiki K1, S9, M1 |
| 3. Tabel paper vs replikasi (+ surrogate) | lengkap (placeholder) | Tabel III |
| 3. Bukti kuantitatif bila gagal (log, memori, ekstrapolasi step-time) | tipis | S1 (ekstrapolasi), S9 (memori) |
| 4. Ablasi wajib E1: FP32 vs PTQ vs QAT akurasi+latensi di CPU ORT | lengkap | Tabel V |
| 4. Diagnosis layer sensitif | ada, tetapi tidak cocok dengan kode | K3 |
| 4. Bukti visual | semua gambar placeholder, path/nama salah | S8 |
| Friksi: fbgemm vs qnnpack | dibahas, tidak diukur | qnnpack tidak tersedia; pertimbangkan perbandingan engine `x86` vs `onednn` sebagai pengganti terukur |
| Friksi: INT8 GPU tanpa TensorRT | lengkap | probe CUDA + FP16; M9 |
| 5. Audit AI: alat, 2–3 tugas, ≥1 bug nyata | **belum ada** | K5 (rubrik 10%) |
| Rubrik 30%: perintah reproduksi persis, seed | sebagian | S11 (README hilang, perintah lampiran belum lengkap) |
| Rubrik 10%: kejelasan, 4–6 halaman | berisiko | S10 |

**[K5] kritis: Audit AI kosong**
- Lokasi: §VII baris 571–589 (3 `\TBD`, `docs/AI_AUDIT_LOG.md` belum ada).
- Masalah: rubrik 10% mensyaratkan minimal satu bug, halusinasi, atau kegagalan diam yang nyata, lengkap dengan cara
  diagnosis. Saat ini tidak ada entri nyata. Ada juga klaim yang tidak terverifikasi (K5-a).
- Perbaikan: buat `docs/AI_AUDIT_LOG.md` dari riwayat kerja yang nyata. Kandidat yang **tercatat di kode/log** (bukan
  dikarang): (1) skala per-tensor berbentuk [1] menggagalkan fusi `QLinearAdd` ("Scale and Zero-point must be a
  scalar"; models.py `FixedFakeQuant`); (2) probe INT8 CUDA membuat proses crash, lalu dipindah ke subproses
  (benchmark.py); (3) ekspor naif `fused_moving_avg_obs_fake_quant` gagal (results_smoke/errors). Konfirmasi ke
  mahasiswa apakah masalah itu ditimbulkan atau ditemukan oleh AI sebelum ditulis sebagai "bug AI". Kandidat yang
  kuat: K1 di atas (draf AI salah mengartikan `reduce_range` ORT) dan K3/K4 (makro mengasumsikan kunci JSON yang tidak
  ada). Keduanya adalah halusinasi nyata yang terdeteksi lewat validasi silang.

**[S8] sedang: gambar**
- Lokasi: baris 27–30 (`\figfile` mencari `report/figures/`), 392, 517–518, 642, 649, 656.
- Masalah: (1) make_figures.py menulis ke `results/figures/*.png`, dan tidak ada langkah yang menyalinnya ke
  `report/figures/`. (2) Laporan meminta `size_bar`, sedangkan kode menghasilkan `model_size.png`. `speedup.png` tidak
  dipakai. (3) Caption Gambar 3 ("SQNR batang, pemulihan titik; PTQ per-tensor") tidak cocok dengan isi gambar: tiga
  panel bertumpuk berisi pemulihan (batang), SQNR aktivasi kumulatif (garis), dan SQNR bobot pt/pc, untuk **kedua**
  skema. Tinggi 9 inci pada lebar 0,49\textwidth tidak akan terbaca. (4) Gambar 2 berisi panel 1 dan 4 thread.
- Perbaikan: ubah `\figfile{size_bar}` menjadi `\figfile{model_size}` dan tambahkan langkah salin
  `results/figures/*.png → report/figures/`. Caption Gambar 3:
  `Sensitivitas per layer (subset validasi 2.000 citra). Atas: pemulihan akurasi bila layer itu dibiarkan FP32 (pp) untuk PTQ per-tensor dan per-channel; tengah: SQNR aktivasi kumulatif (dB); bawah: SQNR bobot per-tensor afin vs per-channel simetrik. Pita abu-abu = \emph{depthwise conv}. Kiri: ResNet-18. Kanan: MobileNetV2.`
  Pertimbangkan `figure*` satu kolom penuh per model, atau minta versi ringkas (2 panel, hanya top-k layer).

**[S10] sedang: panjang laporan**
- Lokasi: keseluruhan; `main.log`: "Output written on main.pdf (8 pages".
- Masalah: tugas meminta 4–6 halaman. Isi utama sudah sampai halaman 6, referensi di halaman 7, lampiran di halaman 8,
  padahal placeholder masih pendek. Paragraf REVISI yang ditulis ulang dengan angka akan menambah panjang.
- Perbaikan: pindahkan Tabel V (ablasi lengkap) atau Tabel II ke lampiran dan sisakan baris kunci di teks. Gabungkan
  Tabel III dan IV. Tanyakan ke dosen apakah referensi dan lampiran dihitung dalam batas halaman.

**[S11] sedang: perintah reproduksi**
- Lokasi: Lampiran A baris 610 dan 632–634; akar repo tidak punya `README.md`.
- Masalah: skrip sensitivitas, uji integer, gambar, dan orkestrator sekarang **sudah ada**. Rubrik 30% meminta
  perintah reproduksi persis, dan struktur repo yang disarankan memuat README.
- Perbaikan untuk baris 632–633:
  ```
  python src/sensitivity.py --arch resnet18 --schemes pertensor perchannel --subset 2000
  python src/intarith_check.py --arch resnet18 --schemes pertensor perchannel
  python src/make_figures.py
  # atau seluruh pipeline: python src/run_all.py   (uji cepat: --smoke)
  ```
  Tambahkan `--ablation-eval val` di baris perintah PTQ bila S-cal diikuti. Hapus komentar di baris 610. Minta agen
  kode membuat `README.md` (track, lingkungan, perintah).

---

## 6. Referensi

| Kunci | Status | Catatan |
|---|---|---|
| jacob2018quantization | benar (penulis, CVPR 2018, arXiv 1712.05877) | M5: tambah `pages = {2704--2713}` (pengetahuan umum; cocokkan dengan CVF open access) |
| krishnamoorthi2018quantizing | benar (arXiv 1806.08342, 2018) | – |
| nagel2021white | benar (arXiv 2106.08295; 6 penulis benar) | – |
| he2016deep | benar (CVPR 2016) | – |
| sandler2018mobilenetv2 | benar (CVPR 2018; 5 penulis benar) | – |
| howard2017mobilenets | benar (arXiv 1704.04861) | tidak disitasi, sehingga tidak tercetak; tidak masalah |
| krizhevsky2009learning | benar (tech report, U. Toronto, 2009) | – |
| bengio2013estimating | benar (arXiv 1308.3432; Bengio, Léonard, Courville) | – |
| ortquant | benar (URL resmi ORT) | – |
| ptquant | URL benar | M5: catatannya "PyTorch 2.6" tetapi URL `stable`; pakai `https://pytorch.org/docs/2.6/quantization.html` |
| gemmlowp | benar (URL dari footnote paper) | M5: tambah `author = {{Google}}` agar gaya IEEE tidak kosong |

Tidak ada entri fiktif atau atribusi yang salah.

---

## 7. Paragraf `% REVISI-SETELAH-RUN`: apakah ada hasil yang ditulis sebagai fakta

| # | Baris | Status | Temuan |
|---|---|---|---|
| 1 | 58–72 (abstrak) | **melanggar** | K2 |
| 2 | 255 (komentar) | usang | skrip sudah ada (K3) |
| 3 | 355–360 | aman (kondisional) | – |
| 4 | 398–405 | aman | – |
| 5 | 408–416 | **melanggar sebagian** | "paling mungkin berasal dari pembulatan seri" menebak sebab, dan bertentangan dengan kode (K4) |
| 6 | 465–473 | **melanggar sebagian** | "berasal dari quantizer yang berbeda ... bukan dari galat ekspor" (S4); analogi 7-bit salah (K1) |
| 7 | 480–483 | sebagian | "BN folding memperburuk" (M12) |
| 8 | 506–512 | sebagian | "Kalibrasi satu batch rentan terhadap outlier" ditulis sebagai fakta → `diperkirakan rentan`; M13 |
| 9 | 545–552 | aman | – |
| 10 | 562–567 | aman | M9 |
| 11 | 593–600 (kesimpulan) | **melanggar** | K2; angka 0,3 pp (S5) |
| 12 | 610 (komentar) | usang | S11 |

**[K2] kritis: abstrak dan kesimpulan menyatakan hasil per-channel sebagai fakta sebelum run**
- Lokasi: baris 70–71 dan 596–597.
- Bukti: "Bobot per-channel bawaan x86 menghilangkan mode kegagalan PTQ yang menjadi motivasi QAT" (abstrak);
  "bobot per-channel bawaan x86 menghapus mode kegagalan" (kesimpulan).
- Masalah: ini adalah hipotesis dari PAPER_NOTES ([Umum]), bukan hasil. Jika PTQ-pc MobileNetV2 ternyata turun banyak,
  kalimat ini salah.
- Perbaikan abstrak: `Karena bobot per-channel bawaan x86 diperkirakan menekan mode kegagalan PTQ yang menjadi motivasi QAT di paper, varian per-tensor dijalankan untuk menguji klaim tersebut.`
  Kesimpulan: `Klaim (b) diuji terutama lewat varian per-tensor, karena bobot per-channel (bawaan x86) dirancang untuk mengatasi mode kegagalan rentang antar-channel; selisih PTQ-pc terhadap QAT adalah \rnOPCDlt\pp{} vs \rnOQPCDlt\pp{} (ResNet-18) dan ...` Tulis ulang setelah angka masuk.
- Sekalian (M8): baris 68, "INT8 ONNX Runtime memberi \emph{speedup}" → `rasio latensi FP32/INT8 ONNX Runtime adalah`.
  Rasio itu bisa < 1.

---

## 8. Temuan minor lainnya
- **[M1]** numbers.tex: `\envTV` → `0.21.0+cu124`. `\envCPUcap` sudah dapat diisi `AVX2` (results_smoke/env.json, mesin
  sama; cocokkan dengan env.json run penuh). Tabel II: `\envCores{} thread logis, 8 core fisik`.
- **[M2]** baris 274–275, "jika tanpa VNNI": torch melaporkan `AVX2`. Ryzen 6900HS (Zen 3+) tidak punya AVX-512/VNNI
  menurut pengetahuan umum; konfirmasi dengan flag CPU (misalnya `py-cpuinfo` atau `coreinfo`), lalu tulis secara
  definitif (sudah tercakup di perbaikan K1).
- **[M4]** baris 556: qconfig bawaan qnnpack memakai bobot **per-tensor simetrik** (MinMax qint8) dan aktivasi 8-bit.
  Tulis `bobot per tensor (simetrik)`, karena paper memakai asimetrik, jadi "lebih dekat" hanya pada granularitas.
- **[M7]** komentar usang di baris 255 dan 610, serta PLACEHOLDERS asumsi 2 dan 11: sensitivity.py, intarith_check.py,
  make_figures.py, dan run_all.py sudah ada.
- **[M9]** baris 565: provider ORT yang terpasang hanya `AzureExecutionProvider`, `CPUExecutionProvider` (env.json).
  Tulis `tidak menyertakan CUDAExecutionProvider maupun TensorrtExecutionProvider`.
- **[M15]** VRAM 6 GB RTX 3060 Laptop tidak disebut. Rubrik "honest hardware reporting" (lihat S9).
- **[M5]** bib: lihat §6.

---

## 9. Daftar perbaikan berprioritas

1. [ ] **K1**: perbaiki makna `reduce_range` ORT (bobot 7-bit) di baris 235–237, 270–275, 293, dan 472–473.
2. [ ] **K2**: ubah klaim per-channel di abstrak (70–71) dan kesimpulan (596–597) menjadi hipotesis; ganti "memberi speedup" (M8).
3. [ ] **K3**: selaraskan §III-E, §VI-B, Gambar 3, Tabel VII, dan makro `sensitivity_*` dengan `sensitivity.py` (kunci, subset val 2.000 citra, kalibrasi 8×32, SQNR kumulatif, definisi rasio rentang).
4. [ ] **K4**: selaraskan §V-C, abstrak, Tabel I, dan makro `intarith` dengan `intarith_check.json`; ganti penjelasan "pembulatan seri" dengan bukti float-requant.
5. [ ] **K5**: isi Audit AI dari `docs/AI_AUDIT_LOG.md` yang nyata; hapus klaim yang tidak terverifikasi ("diekstraksi dua kali", "diisi otomatis", "dijalankan ulang oleh mahasiswa") atau buat dulu skrip pengisinya.
6. [ ] **S-cal**: jalankan ablasi kalibrasi di val (di luar citra kalibrasi), atau nyatakan pengecualian di baris 209.
7. [ ] **S5**: ganti "0,3 pp" dengan IK binomial dan uji McNemar; idealnya 3 seed untuk QAT-pt/PTQ.
8. [ ] **S1**: ganti estimasi 1.400× dengan rasio MAC terukur dan ekstrapolasi jam GPU.
9. [ ] **S3**: sebutkan perbedaan QAT-pt/PTQ-pt dari paper (7-bit akt., EMA bobot, [−128,127]) dan bobot simetrik di ORT per-tensor.
10. [ ] **S8**: perbaiki path/nama gambar (`model_size`, salin dari `results/figures/`) dan caption Gambar 3.
11. [ ] **S9**: tambahkan `max_memory_allocated` + VRAM total ke kode, atau hapus `\rnPeakMem`.
12. [ ] **S11**: lengkapi perintah lampiran (sensitivity, intarith, make_figures, run_all); buat README.md.
13. [ ] **S12, S4**: jelaskan bahwa ONNX QAT fake-quant hanya mensimulasikan INT8; pakai `ptq_torch_*` sebagai bukti galat ekspor.
14. [ ] **S2**: atribusi 7-bit Tabel 4.3 = bobot + aktivasi.
15. [ ] **S6**: lengkapi protokol benchmark (warm-up b32 = 5, power plan, overhead Python, pengulangan).
16. [ ] **S10**: pangkas ke 4–6 halaman (pindahkan Tabel V/II ke lampiran).
17. [ ] Minor: M1–M15 (versi torchvision, AVX2, label klaim (d), qnnpack simetrik, bib pages/URL versi, komentar usang, provider ORT, interpretasi kalibrasi, konvensi tanda di skrip pengisi).
