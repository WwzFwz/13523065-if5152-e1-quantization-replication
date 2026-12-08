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
