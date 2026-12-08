# Integration log: REVIEW_BAHASA, REVIEW_CONTENT, REVIEW_LOGIKA → report/

Agen penulis laporan, 7–8 Des 2026. Berkas yang diubah: `main.tex`, `numbers.tex`, `placeholders.json`,
`PLACEHOLDERS.md`, `references.bib`. Berkas baru: `PREREG_2026-12-07.md`, `scripts/count_macs.py`.
Cadangan sebelum integrasi ada di scratchpad agen (`main_before_reviews.tex`, `main_after_AB.tex`); tidak disalin ke repo.
Urutan: BAHASA A (search-replace persis, sekali per butir) → BAHASA B → CONTENT kritis → LOGIKA → kunci → halaman.
Status: **applied**, **partial** (sebagian, alasan ditulis), **superseded** (digantikan perbaikan lain),
**rejected** (tidak diterapkan setelah dicek, alasan ditulis).

Hasil akhir: compile tanpa galat (`pdflatex`, `bibtex`, `pdflatex` ×2). Badan (s.d. Bagian VIII) 6 halaman,
Referensi di halaman 7, Lampiran A–B di halaman 8–11 (total 11). Uji isi dengan `fill_numbers.py --results-dir
results_smoke` + compile: tanpa galat, badan tetap 6 halaman.

---

## REVIEW_BAHASA

| ID | Status | Catatan |
|---|---|---|
| A.1–A.163 | applied | Dicocokkan "Teks asli" → "Perbaikan" satu per satu; dicek tidak ada yang diterapkan dua kali. Butir yang teksnya kemudian dihapus atau ditulis ulang (Tabel I, paragraf kondisional) tetap diterapkan dulu, lalu teks barunya mengikuti kaidah yang sama. |
| B.1 paper → makalah | applied | Termasuk tabel ("Makalah T4.x"). |
| B.2 glosarium | applied | Bentuk tunggal untuk *fake-quant*, *per-channel*/*per-tensor*, *requantization*, PTQ-pc/pt/pt-hist, QAT-pc/pt. |
| B.3 sudut pandang | applied | Opsi (b): kalimat impersonal di badan. Kata "Kami" dipertahankan hanya sebagai label baris tabel pembanding (Tabel III dan IV: "Makalah T4.x" vs "Kami"); Tabel II memakai "Replikasi ini". |
| B.4 koma sebelum sehingga/karena | applied | Lewat butir A yang bersangkutan, ditambah pemeriksaan global. |
| B.5 koma sebelum "dan" antarklausa | partial | Diterapkan pada baris yang masih ada; sebagian kalimat yang dirujuk sudah dihapus saat pemangkasan halaman. |
| B.6 rujukan persamaan | applied | Seragam `Pers.~(n)`. |
| B.7 rentang bilangan | applied | En dash, tanpa "s.d.". |
| B.8 penomoran klaim (a,b,c,e) | superseded | Label klaim diganti H1, H2a, H2b, H3, H4 (LOGIKA N1/K8). |
| B.9 singkatan | applied | ORT, BN, LR, LSB, AMP, SQNR, IK didefinisikan pada pemakaian pertama. |
| B.10 | – | Bukan temuan (hal yang sudah baik). |

**Ringkas:** 170 applied, 1 partial, 1 superseded, 0 rejected.

---

## REVIEW_CONTENT

| ID | Status | Catatan |
|---|---|---|
| K1 reduce_range ORT = bobot 7 bit | applied | III-C dan IV: PyTorch x86 membatasi aktivasi, ORT `reduce_range` membatasi bobot; akar masalah VPMADDUBSW int16 jenuh tanpa VNNI (dicek terhadap `docs/AI_AUDIT_LOG.md` #5). Ditulis kondisional sampai angka PTQ-pc vs PTQ-pc-rr ada. |
| K2 klaim hasil di abstrak/kesimpulan | applied | Semua hasil menjadi makro; vonis per hipotesis `\TBD`. |
| K3 kunci JSON salah | applied | Dicek terhadap `src/*.py`, `results_smoke/`, lalu `docs/RESULTS_SCHEMA.md` (muncul belakangan). Termasuk kunci baru: `levels_median_ch_pertensor` di `top5_sensitive`, `spearman_wsqnr_recovery`, `frac_ch_below_8_levels_pertensor` di `mean_by_kind`. Smoke: 365/373 makro terisi; 8 sisanya hanya indeks kalibrasi 16/64 yang tidak ada di run smoke. |
| K4 uji integer | applied | Dengan koreksi: bukan 3 lapisan; versi akhir kode menguji 5 lapisan (ResNet-18 `layer1.0.conv1`, `fc`; MobileNetV2 `features.1.conv.0.0`, `features.2.conv.1.0`, `classifier.1`) × 2 skema = 10 baris (`tab:intall`, `iaRowA–J`). |
| K5 Audit AI kosong | applied | Diisi dari `docs/AI_AUDIT_LOG.md` (#1 ekspor fused fake-quant, #3 Conv float senyap, #6 `channels_last`) dan REVIEW_CONTENT K1 (kesalahan draf laporan). Satu `\TBD` tersisa: siapa/kapan pencocokan manual `paper_targets.json` (hanya mahasiswa yang tahu). |
| K5-a klaim proses tak terverifikasi | applied | "Diekstraksi dua kali" dan "dijalankan ulang oleh mahasiswa" dihapus. "Diisi otomatis" dipertahankan karena `tools/fill_numbers.py` kini ada dan diuji. |
| S1 rasio biaya ImageNet | applied | Dihitung ulang: ≈93× per epoch untuk ResNet-18 (bukan 1.400×), ≈210× untuk ResNet-50; skrip `report/scripts/count_macs.py`. |
| S2 | applied | Paragraf *reduce range* PyTorch vs ORT di IV. |
| S3 | applied | Kalimat perbedaan skema per-tensor vs makalah (aktivasi 7 bit, EMA, int8 [−128,127], BN folding) di III-B. |
| S4 | applied | Kecocokan PyTorch vs ORT per skema (`\rnVerTorchPCAgree`) di VI-A. |
| S5, S6, S8, S9, S11 | applied | Sesuai usulan review. |
| S10 tabel terlalu banyak | applied | Tabel I dihapus; Tabel II (kesenjangan) dan tabel kalibrasi ke Lampiran B. |
| S12 graf fake-quant = Conv float | applied | IV-A dengan `\rnVerFQfconv`/`\mbVerFQfconv`. |
| S-cal kalibrasi di set uji | applied | Default kode kini `--ablation-eval val` (val[2048:5000], 2.952 citra); teks III-E dan caption disesuaikan. |
| M1, M2 | applied | M2 dicek dengan numpy sebelum diterapkan. |
| M3 | superseded | Paragraf yang dirujuk ditulis ulang oleh LOGIKA R2. |
| M4 qnnpack | applied | Dua kalimat di VI-E. |
| M5 bib | applied | `pages = {2704--2713}` (Jacob dkk.), URL PyTorch 2.6, `author = {{Google}}` untuk gemmlowp. |
| M6, M7, M9, M12, M13, M14, M15 | applied | M9: paragraf GPU, kini dengan bukti crash `0xC0000005` di subproses. M13: tafsiran kalibrasi (= LOGIKA C6/R4). |
| M8 "memberi speedup" | applied | Diganti rasio latensi FP32/INT8 ORT. |

**Ringkas:** 30 applied (31 ID; M3 superseded), 0 rejected.

---

## REVIEW_LOGIKA

| ID | Status | Catatan |
|---|---|---|
| N1 label klaim | applied | H1, H2a, H2b, H3, H4 (+ eksploratif) di II-D, abstrak, V–VIII. Review menyebut "H1–H5"; pemetaan §1.2 memakai H2a/H2b, jadi jumlahnya sama. |
| N2 vonis per hipotesis | applied | Bagian VIII, satu vonis per H (`\TBD` sampai run penuh). |
| N3 urutan hasil | applied | V-A (H1/H2a), V-B (H3), V-C (H4), VI (H2b + eksploratif). |
| N4 baris PTQ-pt di Tabel III | applied | |
| N5 asumsi 500.000 langkah | applied | Ditulis sebagai asumsi. |
| C1 tidak terfalsifikasi | applied | Diganti cabang R1 dengan kriteria H2a/H2b. |
| C2 penjelasan 1 LSB | applied | R2: *requantization* float fbgemm (dicek di `intarith_check.py` dan AI_AUDIT_LOG #11). |
| C3 rasio rentang | applied | R3: level kanal median (`levels_median_ch_pertensor`) sesuai kode. |
| C4 mekanisme MobileNetV2 | applied | Ditulis sebagai dugaan, bukan fakta. |
| C5 profil per operator | rejected (sebagai tindakan) | Profiling ORT tidak dijalankan (di luar wilayah laporan); klaim penyebab *speedup* yang tidak didukung dihapus. |
| C6 kalibrasi ≠ bobot vs aktivasi | applied | R4. |
| C7 SQNR kumulatif | applied | R5: SQNR bobot + Spearman (`spearman_wsqnr_recovery`), caveat kumulatif. |
| C8 BN folding | applied | Diturunkan menjadi dugaan. |
| C9 peran PTQ-pc-rr | applied | Satu aturan keputusan: saturasi vs harga bobot 7 bit. |
| C10 aktivasi 7 bit | applied | Disebut sebagai kesenjangan H1 dan keterbatasan. |
| C11 QAT dapat 5 epoch tambahan | partial | Ditulis sebagai keterbatasan; run kontrol FP32+5 epoch tidak dijalankan. |
| C12 lapisan pertama | applied | Penjelasan "akumulasi pendek" dihapus. |
| K1 H3 memakai QAT-pt | applied | Abstrak dan kesimpulan memakai `\*OQPTSpA` dan `\*OQPTSpCons`. |
| K2 "uji" → "validasi" | applied | Caption Tabel VI dan Gambar sensitivitas. |
| K3 kunci makro | applied | Lihat CONTENT K3. |
| K4 satu konvensi Δ | applied | Δ = INT8 − FP32 (negatif = turun), didefinisikan sekali di II-D. Makro sensitivitas juga dibalik (`\*SensDlt` = `drop_pp * -1`, dicek pada smoke). |
| K5 kolom speedup | applied | Tabel IV dipisah menjadi kolom "b1, 1T" dan "b32, 4T". |
| K6 nama varian | applied | PTQ-pc/pt/pt-hist, PTQ-pc-rr, QAT-pc/pt. |
| K7 PTQ-pt ORT 8 bit vs PyTorch 7 bit | applied | H2a dinilai di PyTorch (quantizer sama untuk PTQ-pt dan QAT-pt). |
| K8 label (d) | applied | Via N1. |
| §3.1 kriteria | applied | Di II-D dan `PREREG_2026-12-07.md`. Penyimpangan: H4(ii) "≤0,2 pp" diganti "tidak terbedakan" karena 0,2 pp di bawah derau sampling (SE ≈ 0,2–0,3 pp). |
| §3.2 McNemar/IK | partial | SE binomial dan aturan konservatif 1,96·√2·SE dipakai; McNemar dan IK bootstrap menunggu kode menyimpan prediksi per citra dan waktu per iterasi. `Sp_kons` (median/p90) dipakai sebagai pengganti. |
| §3.3 paragraf kondisional | applied | Tiap `% REVISI-SETELAH-RUN` punya cabang tereplikasi/sebagian/tidak. |
| §3.4 pra-registrasi | applied | `report/PREREG_2026-12-07.md`. |
| §4.1 Tabel V blok PyTorch | applied | Hanya kolom Top-1 (Δ) PyTorch di badan; latensi PyTorch ke Lampiran B. |
| §4.2 kolom Sp. ganda | applied | Kolom Sp. dihapus dari Tabel V. |
| §4.3 Bag. IV berulang | applied | Baris "Dependensi" Tabel II dihapus; IV-A satu-satunya tempat. |
| §4.4 qnnpack | applied | Dua kalimat. |
| §4.5 Gambar 1(b) | applied | Ke lampiran (`fig:qatgraph`). |
| §4.6 II-A Pers. 7–10 | applied | Satu kalimat. |
| §4.7 kontribusi di pendahuluan | applied | Satu kalimat ke II-D. |
| §4.8 validasi ekspor ke III-C | rejected | Kalimat itu tetap di V-C karena memakai makro hasil (`\rnVerFPDiff`); III-C sudah menjelaskan prosedurnya. Memindahkannya tidak menghemat ruang. |
| Prioritas 12 (keterbatasan, figur tak dirujuk, `\rnQATfq`) | applied | Semua figur dirujuk; H4(ii) memakai `\*FqGapPT`; puncak memori GPU dilaporkan (`max_memory_allocated_gb`). |
| Prioritas 14 (run opsional) | rejected | ReLU6: ekspor INT8 gagal (`quantized::relu6`, AI_AUDIT_LOG #15). Kontrol FP32+5 epoch dan statistik pra-folding tidak dijalankan (wilayah kode). Dicatat sebagai keterbatasan. |

**Ringkas:** 34 applied, 2 partial (C11, §3.2), 3 rejected (C5, §4.8, prioritas 14).

---

## Pesan koordinator (fakta kode final, 7 Des 2026): status
1. Jalur ekspor QAT (fused fake-quant gagal di opset 17; model utama = hasil konversi; `qat_fakequant` = Conv float;
   `qat_ort_static` = kontrol berlabel): IV-A. **applied**
2. Crash INT8 di CUDA (`0xC0000005`, subproses) sebagai bukti friksi GPU: VI-E. **applied**
3. ReLU6 tidak dapat diekspor (`quantized::relu6`); ablasi ReLU vs ReLU6 di luar cakupan: IV-A, VIII. **applied**
4. reduce_range/VNNI sebagai akar masalah, `ptq_ort_perchannel` (spesifikasi) dan `_rr` (diagnostik), kondisional: III-C, IV, VI-A. **applied**
5. Angka smoke (99,89–99,98%) tidak dikutip; hanya makro. **applied**
6. Audit AI dari `docs/AI_AUDIT_LOG.md`: 3 tugas, 4 kegagalan (gejala → diagnosis → perbaikan). **applied**
7. `\IfFileExists{numbers_filled.tex}{...}{numbers.tex}` di preamble; perkiraan run 2–2,5 jam di Lampiran A. **applied**

## Permintaan ke agen kode (belum ada di keluaran)
- Simpan prediksi per citra (untuk McNemar) dan waktu per iterasi (untuk IK bootstrap latensi).
- Catat power plan Windows dan total memori GPU di `env.json` (`\envVRAM` kini spesifikasi umum 6 GB).

## TODO setelah run penuh
- `python src/run_all.py`, `python tools/fill_numbers.py`, salin `results/figures/*.png` ke `report/figures/`.
- Tulis ulang 10 paragraf `% REVISI-SETELAH-RUN`, vonis H1–H4 di abstrak dan Bagian VIII.
- Isi `\TBD{siapa/kapan}` di Audit AI dan power plan di III-D.
- Cek ulang badan ≤ 6 halaman (saat ini tanpa sisa ruang).

---

## Putaran 3 (8 Des 2026): eksperimen baru dari agen kode

Sumber: README.md, docs/RESULTS_SCHEMA.md, docs/AI_AUDIT_LOG.md (butir 17–22), results_smoke/. Tidak ada
`report/numbers_filled.tex` yang ditulis; uji tata letak dengan angka smoke dilakukan pada salinan di scratchpad.

| # | Permintaan koordinator | Status | Catatan |
|---|---|---|---|
| 1 | Skema `paper` di badan + saturasi | applied | Label PTQ-mk/QAT-mk (mk = makalah) didefinisikan di III-B. Baris QAT-mk dan PTQ-mk di Tabel III (pembanding Tabel 4.1), Tabel IV (QAT-mk menggantikan QAT-pt), Tabel V, dan tabel latensi PyTorch. Subbagian baru IV-A "Saturasi Kernel INT8 pada AVX2": 64.770 > 32.767, bukti `saturation_<arch>.json` (lapisan > 1 LSB, akurasi yang hilang di kernel, PTQ-pt sebagai kontrol; `reduce_range` tidak menghilangkan saturasi sepenuhnya, AI_AUDIT_LOG #20), dua cabang `% REVISI-SETELAH-RUN`, McNemar PTQ-pt vs PTQ-mk. Abstrak menyebut skema makalah dan akurasi yang hilang di kernel. |
| 1a | H1/H3 pada skema makalah | applied | Ini mengubah kriteria pra-registrasi. Perubahannya dicatat bertanggal di `PREREG_2026-12-07.md` dan II-D, dibuat sebelum run penuh (hanya smoke yang ada). H3 kini memakai batas bawah IK95 bootstrap (kunci `speedup_vs_fp32/t1_b1/ci95`) sebagai pengganti Sp_kons, sesuai catatan prereg. McNemar dari `stats.json` dipakai untuk "terbedakan"; batasan "menunggu prediksi per citra" dihapus dari II-D dan Keterbatasan. |
| 2 | Lampiran "Analisis Tambahan" | applied | Lampiran B baru: (A) sweep lebar bit, dibingkai sebagai uji Tabel 4.7/4.8 dan baris 7 vs 8 bit Tabel 4.3, dengan keterbatasan "PTQ tersimulasi, bukan QAT"; tabel `tab:bitwidth`, gambar `bitwidth_<arch>`. (B) Penjumlahan residual integer-only (`headline_add`, `tab:addcheck` 6 baris). (C) Rincian cek saturasi (`tab:sat`, gambar `saturation`). (D) Ukuran kalibrasi, dipindah dari badan (eksploratif, bukan ablasi wajib). |
| 3 | Kalimat penundaan kuantisasi | applied | III-B: FP32 lalu QAT adalah padanan penundaan kuantisasi makalah; bedanya skala, bukan metode (asumsi N5 lama dihapus). Rentang [−127,127] dan aktivasi 8 bit kini disebut terimplementasi di skema makalah; pc/pt tetap bawaan x86. Baris "Skema" dan "Hyperparameter" tabel kesenjangan diperbarui; qnnpack dipindah dari VI-E ke baris perangkat keras tabel itu. |
| 4 | Konfigurasi dan reproduksi | applied | Prosa memakai makro `cfg*` (60/10/4/6). Lampiran A: alur bertahap (`--stages train_fp32` → `sanity.json` → `--resume`), perintah per tahap termasuk QAT `paper`, `saturation_check`, `bitwidth_sweep`, `sanity_check`, `stats`, `manifest`, `pack_artifacts`; perkiraan 4,5–5,5 jam; catatan analisis ulang dari `logits/`, `preds/`, `qparams/`, `latency_raw/`, `manifest.json`. Semua flag dicek terhadap argparse. |
| 5 | Makro baru | applied | `placeholders.json`/`numbers.tex`: 609 placeholder + 24 nilai tetap (sebelumnya 373 + 25). Baru: varian TMK/TQMK/OMK/OQMK (akurasi, Δ, latensi, ukuran, speedup), IK95 speedup, McNemar (`Mc*`), saturasi (`Sat*`), sweep bit (`Bw*`), ADD residual (`iaAdd*`), baris uji integer skema makalah (`iaRowK–O`), `envVRAM`/`envPowerPlan`/`envACPower` dari `env.json` (perubahan koordinator dipertahankan). `fill_numbers.py --results-dir results_smoke`: 601 terisi, 8 tidak (hanya titik kalibrasi 16/64 yang lama). Makro kalibrasi skema makalah sengaja tidak ditambahkan agar daftar unresolved tetap 8. |
| 6 | Audit AI | applied | Bug: butir 22 (`--resume` QAT dari checkpoint di atas FP32 lama, diperbaiki dengan sha256) dan butir 3 (graf fake-quant = Conv float). Butir `channels_last` dan kesalahan draf `reduce_range` dihapus demi ruang. Tugas yang dipercepat: 3. |
| 7 | Halaman dan compile | applied | Badan s.d. Bagian VIII = 6 halaman, Referensi mulai halaman 7, total 14 halaman. Agar muat, beberapa paragraf diringkas: pendahuluan, II-C, III-F, IV-B, V-B, V-C, VI-A, VI-B, VI-D, dan audit. Baris PTQ-pt-hist pindah ke caption Tabel V. Compile: 0 galat, 0 rujukan tak terdefinisi. Dengan angka smoke (salinan scratchpad): badan tetap 6 halaman, overfull tersisa 1 pt. |

**Ditolak / tidak dikerjakan:** tidak ada. Catatan: H2a dan H4(ii) tetap pada QAT-pt (kriteria prereg tidak diubah);
angka skema makalah untuk keduanya ditampilkan sebagai pembanding (`\*GapMK`, `\*FqGapMK`).

**TODO setelah run penuh:** jalankan alur bertahap, `fill_numbers.py`. Tulis ulang 13 paragraf `% REVISI-SETELAH-RUN`
dan vonis H1–H4, termasuk cabang saturasi di IV-A dan cabang sweep bit/ADD di Lampiran B. Isi `\TBD{siapa/kapan}` di
Audit AI. Periksa ulang badan ≤ 6 halaman, karena tidak ada sisa ruang.

## Putaran 4 (hasil run penuh)

Diperbarui oleh agen penulis laporan, 8 Des 2026. Sumber: `results/` dari commit deb42c4 (FP32 60 epoch, QAT 10 epoch,
kedua arsitektur). `fill_numbers.py`: 631 terisi, 0 belum terisi. Semua 13 paragraf `% REVISI-SETELAH-RUN` sudah diganti
dengan teks final (0 penanda tersisa). Blok H1–H4 dipertahankan sebagai Tabel `tab:hyp` di II-D. Kriteria prereg
(`PREREG_2026-12-07.md` + perubahan 8 Des) tidak diubah.

| Hip. | Vonis | Bukti (makro → nilai) |
|---|---|---|
| H1 | tereplikasi | QAT-mk ORT Δ: `rnOQMKDlt` −0,15 pp, `mbOQMKDlt` −0,56 pp; RelErr `*OQMKRelErr` 2,68 / 8,02 %. McNemar FP32 vs QAT-mk `rnMcQMK` 0,255, `mbMcQMK` 4,80e-4 (MobileNetV2 terbedakan, tetapi Δ masih di dalam ambang). Pembanding MobileNetV2: QAT-mk < PTQ-mk ORT (`mbOQMKvsMK` −0,39 pp, `mbMcOrtMK` 5,57e-3) dan < QAT-pt PyTorch (`mbTQMKvsPT` −0,50 pp, `mbMcSatQAT` 2,22e-3). Epoch terbaik QAT-mk MobileNetV2 = `mbQATbestMK` 2, sebelum BN dibekukan (epoch 4). Penyebabnya ditulis sebagai hipotesis. |
| H2a | tidak tereplikasi | MobileNetV2 PTQ-pt PyTorch Δ `mbTPTDlt` −0,22 pp, `mbMcTPT` 0,109 (tidak terbedakan dari FP32, jadi tidak ada penurunan besar seperti di makalah). H2b tidak dinilai, karena menurut kriteria H2b hanya dinilai bila H2a lolos. |
| H3 | tereplikasi | Speedup QAT-mk ORT t1/b1: `rnOQMKSpA` 1,95× (IK95 1,93–1,96), `mbOQMKSpA` 1,21× (IK95 1,19–1,24); batas bawah IK95 > 1. Conv float di graf INT8 `*VerQMKfconv` = 0. Semua varian INT8 ORT lebih cepat dari FP32. |
| H4 | sebagian | (i) Uji integer gagal secara formal pada dua baris: fc ResNet-18 PTQ-pt `iaRowBEx` 98,75 % (`iaRowBMiss` 1 dari `iaRowBN` 80 keluaran) dan depthwise `features.2.conv.1.0` MobileNetV2 PTQ-mk `iaRowNEx` 98,79 %. Semua selisih ≤ 1 LSB, semua nilai antara muat di int32, requant float 100 % identik. (ii) Lolos: celah fake-quant vs INT8 `*FqGapPT` 0,03 / 0,09 pp; McNemar tidak signifikan (`scripts/extra_mcnemar.py`). Prereg tidak punya kategori "sebagian"; teks menyebut ini terang-terangan. |

**Temuan platform (bukan hipotesis prereg):** PTQ-pc ORT tanpa `reduce_range` turun `rnOPCDlt` −0,99 pp
(`rnMcOPC` 5,14e-10) dan `mbOPCDlt` −0,63 pp (`mbMcOPC` 1,84e-4). Dengan rr turunnya `rnOPCRRDlt` 0,00 / `mbOPCRRDlt`
−0,13 pp (`*McOPCRR` 1 / 0,193, tidak signifikan). Selisih pc − rr: `*OPCvsRR` −0,99 / −0,50 pp. Penjelasan U8S8
(saturasi VPMADDUBSW) ditulis sebagai hipotesis. McNemar pc vs rr belum tersedia di `stats.json`.

**Saturasi (IV-A, Lampiran B):** pada ResNet-18 PTQ-mk, kernel PyTorch vs eksak berselisih 0,50 pp, p ≈ 0,0525
(McNemar eksak dari `scripts/extra_mcnemar.py`; bukan makro, jadi tidak dikutip sebagai angka di prosa). Pada
MobileNetV2 selisihnya 0,10 pp. Dengan kernel eksak, PTQ-mk berada `*SatMkExDrop` 0,05 / 0,15 pp di atas FP32. Teks
final: bias kecil, bukan penyebab utama.

**Latensi:** speedup antarvarian berbeda (ekspor torch per-tensor/makalah lebih lambat). Hipotesis yang ditulis:
zero-point bobot tidak nol (dicek di `results/qparams/`). Hipotesis ini tidak menjelaskan PTQ-pc yang bobotnya simetris
tetapi juga lambat. Efek urutan run atau termal mungkin berperan. Tidak diprofil; ditulis sebagai hipotesis.

**Makro baru (22):** per arsitektur (`rn`/`mb`): `McOPC`, `McOPCRR`, `McOMK`, `McOrtMK`, `McTPT`, `OPCvsRR`,
`OQMKvsMK`, `SatMkAgree`, `SatMkExDrop`, `SensAFrac`; ditambah `iaRowBN` dan `iaRowBMiss`. Semuanya ada di
`placeholders.json` dan `numbers.tex`; `PLACEHOLDERS.md` dibuat ulang (`PLACEHOLDERS_TABLE.md` dihapus).

**Skrip baru:** `report/scripts/extra_mcnemar.py` (hanya baca, tidak menulis file). Isinya McNemar eksak untuk pasangan
cek saturasi (`logits/<arch>_satcheck_<scheme>_{pytorch,exact}.npy`) dan H4-ii (`preds/<arch>_torch_qat_fq_<s>.npy` vs
`preds/<arch>_torch_qat_<s>.npy`).

**Permintaan ke pemilik `src/`:** tambahkan ke `src/stats.py` pasangan satcheck pytorch vs eksak, pasangan fake-quant vs
INT8 (H4-ii), dan `ptq_ort_perchannel` vs `ptq_ort_perchannel_rr`, agar p-value tersebut bisa menjadi makro dan
`extra_mcnemar.py` tidak diperlukan lagi.

**Audit AI:** `\TBD{siapa/kapan}` diisi: `paper_targets.json` dibuat agen analis makalah (AI) dari ar5iv, 6 Des 2026,
dicek silang oleh agen validator konten (AI). Satu TODO merah tersisa: `\TBD{nama/tanggal pencocokan manual}` untuk
pencocokan manual oleh mahasiswa terhadap PDF makalah.

**Lingkungan:** daya AC dan rencana daya "Performance" dari `env.json`. Mode Armoury Crate tidak tercatat dan tidak
diklaim.

**Ketidakpastian:** angka rasional desain (28,5×, 1,81 GMAC, 93×) diketik tangan dari keluaran `count_macs.py`, bukan
makro. `envPhysCores` = 8 diambil dari `torch_num_threads_default`, yang diasumsikan sama dengan jumlah inti fisik. Kurva
sweep bit MobileNetV2 tidak monoton (WARN di sanity) dan disebut di Lampiran B.

## Putaran 5 (tipografi)

Diperbarui oleh agen penulis laporan, 8 Des 2026, setelah putaran 4. Setiap halaman dirender ke PNG (~100 dpi) dan
diperiksa.

| # | Masalah | Perbaikan |
|---|---|---|
| 1 | `\texttt` panjang dan jarak antarkata lebar | `\emergencystretch=1.5em`; `\_` dapat dipatah (`\allowbreak`); daftar `\hyphenation`; pesan galat ekspor QAT (`\qatRawErr`) dipindah ke Lampiran A; Lampiran A memakai `\RaggedRight` (Lampiran B kembali `\justifying`). |
| 2 | Pasangan garis miring | Diganti "ResNet-18: x; MobileNetV2: y". Tanda minus memakai `$-$` (makro negatif di mode matematika, mis. `$\rho=\rnSpearman$`). Pemisah ribuan memakai `siunitx` `\num` (titik, `\bignum`). |
| 3 | Persen dari penyebut kecil | Baris uji integer ditulis sebagai jumlah ("1 dari 80 keluaran") dan bukan hanya persen. |
| 4 | Abstrak dan judul | Abstrak ~180 kata, 4 angka, satu kalimat vonis. Judul dipendekkan menjadi "Replikasi Skala Kecil Kuantisasi *Integer-Arithmetic-Only* (Jacob dkk., CVPR 2018)" (2 baris). |
| 5 | Persamaan (1) | Definisi $M=S_1S_2/S_3$ dipindah ke teks. |
| 6 | Caption | Caption dipendekkan dan tanpa `\texttt`. Rincian dipindah ke catatan `\parbox` di bawah tabel. Caption gambar ditulis ulang setelah melihat setiap PDF baru. Pengodean dijelaskan: warna = skema, penanda = metode, berongga/arsir = PTQ-pc-rr. |
| 7 | Penempatan float | `\FloatBarrier` sebelum Lampiran C dihapus (menyisakan setengah halaman kosong). Dua gambar sensitivitas digabung dalam satu `figure*[p]` (`fig:sens`). Gambar bit dan saturasi memakai `figure*[!t]`. |
| 8 | Tabel kesenjangan | `tabularx` dengan kolom raggedright, `\small`. Memori puncak per model dipindah ke tabel ini dari badan. |
| 9 | Hipotesis | Tabel ringkas `tab:hyp` (Hip. / Klaim dan kriteria / Vonis + rujukan ke subbagian). |
| 10 | Penamaan dan satuan | PTQ-pt/pc/mk, QAT-pt/mk, dan PTQ-pc-rr dipakai konsisten di tabel dan teks. Satuan `\pp` dan `\x` sebagai makro. Tabel `tab:intall` diurutkan PTQ-pt/pc/mk. |
| 11 | Kotak overfull/underfull | Tabel saturasi `\scriptsize`, `tabcolsep` 1,5 pt (sebelumnya overfull 26 pt). Hasil akhir: 0 overfull, 14 underfull (kecil, di kolom sempit dan tabel). |
| 12 | Gambar baru | Dipakai pada ukuran cetak 100 %: `\columnwidth` untuk accuracy_vs_latency, model_size, calibration_ablation, training_curves; `figure*` `\textwidth` untuk sensitivity_*, bitwidth_*, saturation. |

**Compile akhir** (pdflatex, bibtex, pdflatex ×2): 0 galat, 0 rujukan tak terdefinisi, 0 overfull, 14 underfull.
Badan (I–VIII) berakhir di halaman 6. Referensi mulai di bawah kolom kanan halaman 6 dan berlanjut ke halaman 7. Total
14 halaman.

**Sisa masalah:** (a) Referensi mulai di halaman 6, bukan 7. Badan tetap ≤ 6 halaman. Jika "mulai halaman 7" wajib
persis, tambahkan `\clearpage` sebelum `\bibliography`. (b) 14 kotak underfull. (c) TODO pencocokan manual di Audit AI.

## Putaran 6 (validasi akhir)

Diperbarui oleh agen penulis laporan, 8–9 Des 2026, pada repo 77f5323. Sumber: `reviews/REVIEW_FINAL.md` (2 kritis,
13 sedang, 22 minor) dan keputusan koordinator. Setiap temuan dicek ulang terhadap `results/*.json` sebelum diterapkan.
`fill_numbers.py`: 676 terisi, 0 tidak terisi. Compile (pdflatex, bibtex, pdflatex ×2): 0 galat, 0 rujukan tak
terdefinisi, 0 overfull, 15 underfull kecil. Badan I–VIII berakhir di halaman 6, Referensi mulai halaman 7, total 13
halaman. Semua halaman dirender ke PNG 100 dpi dan diperiksa.

| ID | Status | Tindakan dan bukti |
|---|---|---|
| K1 | applied | Makro `\cekManual` di preamble (sekarang `\TBD{nama/tanggal}`, diisi mahasiswa bersama koordinator). Kalimat audit: angka makalah diekstrak oleh agen analis makalah (AI) dari ar5iv dan dicek silang oleh agen validator (AI); pencocokan manual oleh mahasiswa terhadap PDF = `\cekManual`. |
| K2 | applied | Abstrak ditulis ulang agar sesuai Kesimpulan: H1/H3 tereplikasi, H2a tidak, H4 tidak terpenuhi secara formal. Penurunan PTQ-pc ORT tanpa `reduce_range` dipisahkan dari saturasi kernel PyTorch (di batas derau). Kalimat terpanjang < 35 kata; 4 angka (makro). |
| S1 | applied (keputusan koordinator) | Vonis H4 = "tidak terpenuhi secara formal" di Tabel I, V-C, Abstrak, dan Kesimpulan; kata "sebagian" sebagai vonis H4 dihapus (sisa "sebagian" hanya kategori prereg H3). V-C: H4-i gagal pada 2 dari 15 uji lapisan (`iaRowBEx` 98,75 % = `iaRowBMiss` 1 dari `iaRowBN` 80; `iaRowNEx` 98,79 %). Semua ≤ 1 LSB, muat di int32, requant float 100 % identik (`iaRow*Fl`), sehingga selisihnya berasal dari requantization float fbgemm. |
| S2 | applied | IV-A: "bias kecil" dibatasi ke kernel PyTorch; di ORT saturasi *diduga* menyebabkan penurunan PTQ-pc. |
| S3 | applied | Kesimpulan: "kemungkinan besar bersifat platform …; CPU dengan VNNI tidak diuji". Cakupan klaim dibatasi pada dua model CIFAR-10 dan satu CPU x86 AVX2 tanpa VNNI. VI-A juga mencatat bahwa cek saturasi untuk kernel ORT tidak dijalankan. |
| S4 | applied | "PTQ 8-bit PyTorch … sudah cukup; di ORT selama saturasi dihindari". |
| S5 | applied | III-B dan baris *Hyperparameter* Tabel kesenjangan: hanya "padanan kasar". Makalah menunda kuantisasi **aktivasi** saja (dicek di `docs/PAPER_NOTES_E1.md`, glosarium dan §3.1). |
| S6 | applied | Dicek di `benchmark.json`. Tiga tercepat: PTQ-pt ORT, PTQ-pc-rr, dan QAT-pc, dengan IK95 saling tumpang tindih (ResNet-18: 2,18 / 2,21 / 2,19; MobileNetV2: 1,44 / 1,42 / 1,43). Ditambahkan bahwa PTQ-pc dan PTQ-pc-rr hanya berbeda pada rentang bobot. Makro baru `*{OPT,OPCRR,OQPC}Sp{Lo,Hi}` ada di `numbers.tex` tetapi tidak dicetak, karena ruang tidak cukup. |
| S7 | applied | Makro baru dari `stats.json`: `*McPCvsRR` (2,61e-10; 4,45e-3), `*McFq{PT,PC,MK}`, `*McSat{MK,PT}`, dan `*McOPT`. "Belum tersedia" dihapus. Semua rujukan `extra_mcnemar.py` dihapus, dan `report/scripts/extra_mcnemar.py` dihapus. |
| S8 | applied | Durasi terukur dari `run_all_timing.json`: `runTotalH` 2,72 jam, `runStageOneMin` 40,0 menit, `runStageTwoMin` 122,9 menit (jumlah `seconds` semua tahap). Perkiraan README tidak dikutip. |
| S9 | applied (sebagian) | Kalimat panjang di III-B, III-C, III-E, dan IV dipecah atau ditulis ulang. Lampiran B (≈39 kata) dan Keterbatasan (daftar) dipertahankan. |
| S10 | applied | Makro `\flag{…}` = `\texttt{-{}-…}` untuk `--smoke`, `--resume` (Lampiran A dan Audit), `--results-only`, `--results-dir`. Semua perintah di Lampiran A dicocokkan dengan keluaran `python src/<script>.py -h` (run_all, train_fp32, ptq, qat, export_onnx, benchmark, sensitivity, intarith_check, saturation_check, bitwidth_sweep, sanity_check, make_figures, stats, manifest, count_macs) serta `tools/fill_numbers.py` dan `tools/pack_artifacts.py`. `python src/count_macs.py` ditambahkan, karena tidak dijalankan oleh `run_all`. |
| S11 | applied | Lampiran C: float dua kolom (Tabel kesenjangan, Gambar saturasi) dipindah ke setelah Tabel latensi PyTorch. Dengan begitu, float satu kolom tidak tertahan dan tidak ada kolom teks kosong. Judul Lampiran C diberi paragraf pengantar, jadi tidak yatim. Halaman 10–13 adalah halaman float yang terisi dua kolom. Lampiran A: `\par` sebelum blok `\scriptsize`/`\footnotesize` (sebelumnya jarak baris paragraf ikut menyempit). |
| S12 + M17 | applied | IV (badan): CPU, GPU + VRAM, PyTorch, CUDA, dan ORT (makro `env*`), ditambah catatan bahwa qnnpack tidak tersedia (`env.json: quantized_engines_supported`). "PyTorch 2.6" di Pendahuluan dihapus. |
| M1 | applied | "Satu dugaan: …". |
| M2 | applied | V-A: graf tersimulasi QAT-mk vs QAT-pt (`mbQATfqMK`/`mbQATfqPT`) dan konversi INT8 (`mbFqGapMK`/`mbFqGapPT`). Hanya bagian kedua yang dapat berasal dari saturasi. |
| M3 | applied | "hampir pasti berasal dari saturasi (rumus requantization fbgemm yang sama)". |
| M4, M19, M20 | applied | "skema bernama sama … quantizer dan simetri bobot"; catatan Tabel IV untuk kolom ORT/PyTorch; ResNet-18 PTQ-pt/PTQ-mk ORT terbedakan (`rnMcOPT` 0,0184, `rnMcOMK` 0,0222), MobileNetV2 tidak. |
| M5 | applied | "di hampir semua lebar bit (Hit. di Tabel VI)"; kalimat "Hitungan … kecil" dihapus. Hit. = 0/0/1/0 (`*BwP?Count`). |
| M6, M7 | applied | `results/macs.json` → `macImgRatio` 28,5, `macRnImnet` 1,81, `macRnPerImg` 3,27, `macRnCifar` 0,555, `macRnEpoch` 93, `macRfEpoch` 210 (+ `macMbCifar`, `macRfImnet`). `rnExtrapH` kini memakai `steps_per_epoch` dan `macRnEpoch` (44,9 jam). `report/scripts/count_macs.py` dihapus karena digantikan `src/count_macs.py`. Konstanta: `cfgMom`, `cfgBS`, `cfgWD`, `cfgWarmB`, `cfgBoot`, `sensCalib` (256), `rnSensN`, `iaNimg`, `bwCalib`, `satPairImg`, dan `cfgCalibBS` di teks Ukuran Kalibrasi. |
| M8 | applied | "Makalah (Lampiran A)". Catatan makalah menempatkan *addition* di Lampiran A. |
| M9 | applied | "*qconfig* bawaan PyTorch x86 (fbgemm)". |
| M10, M12 | applied | menguantisasi, menyimulasikan, bukan nol; interval memakai titik koma (`[0;255]`, `[-127;127]`, `[-128;127]`, rentang bit). |
| M11 | applied | `\emph{sweep}` di prosa; caption tabel/gambar memakai "Variasi lebar bit". "batch" tetap tegak (konsisten). |
| M13 | applied (sebagian) | "memuat 0 dan 0", "keempat hipotesis" (sekarang "H1–H4 … sebelum run penuh"), dan "PTQ gagal" (sekarang "PTQ turun berarti") diperbaiki. **Ditunda:** format angka Spearman/Lv/21,51 % membutuhkan aturan desimal per makro di `tools/fill_numbers.py`, yang di luar wilayah agen ini. |
| M14 | ditolak di wilayah ini | Pembulatan 11,3 vs 11,2 MB berasal dari `src/make_figures.py`. Permintaan untuk pemilik `src/`: samakan pembulatan dengan `fill_numbers.py`. |
| M15 | applied | `\emph` di caption Tabel III dan Tabel latensi PyTorch dihapus. |
| M16 | applied | IV-B memakai "operator *fake-quant* gabungan"; nama operator ada di pesan galat Lampiran A. `onnxscript`/`dynamo=False` dan kontrol `quantize_static` pindah ke Lampiran A ("Catatan ekspor"). |
| M18 | applied | (a) dinyatakan sebagai bug buatan agen AI, didiagnosis dari baris log "resumed … at epoch 3" (audit #22). (b) asumsi awal agen "fake-quant → QDQ" salah (audit #1/#3). |
| M21 | applied | II-D: commit `29de1f1`; dengan kriteria asli (QAT-pt, Sp_kons) vonis H1/H3 tidak berubah. Dihitung ulang: QAT-pt Δ −0,08/+0,08 pp, galat relatif 1,43/−1,15 %, Sp_kons 1,87/1,17, 0 Conv float. Teks tidak mencetak angka ini. |
| M22 | di luar wilayah | `extra_mcnemar.py` sudah dihapus. Permintaan untuk pemilik `src/`: `sanity_check.py` juga memeriksa baris uji integer skema `paper`. |

**Ruang badan:** untuk menampung teks baru, beberapa paragraf diringkas: IV pembuka dan IV-B, H1, H3, *speedup*, V-C,
VI-A, VI-B, VI-C, Audit, dan Keterbatasan. Konteks *throughput* GPU FP16 dipindah ke catatan Tabel latensi PyTorch.

**Angka yang masih diketik tangan:** "2 dari 15 uji lapisan" (hitungan baris Tabel XII), seed 42, angka makalah
(diverifikasi validator terhadap `PAPER_NOTES_E1.md`), serta label baris tabel kalibrasi (32/128/512/2.048).

**Repositori (permintaan koordinator):** Lampiran A kini diawali paragraf "Repositori" dengan
`\url{https://github.com/WwzFwz/13523065-if5152-e1-quantization-replication}`. Paragraf itu menjelaskan tata letak
`src/`, `tools/`, `notebooks/`, `results/`, `report/`, dan `docs/`, serta mencatat bahwa `checkpoints/` (termasuk
`checkpoints/onnx/`) ada di arsip artefak yang ditautkan di README. `url` diganti dengan `xurl` agar URL panjang
terpotong rapi, termasuk di daftar referensi. Penyebutan URL di blok penulis sempat dicoba, tetapi mendorong
Keterbatasan ke halaman 7, jadi dibatalkan. Catatan: tautan arsip di `README.md` masih berstatus "TODO".
