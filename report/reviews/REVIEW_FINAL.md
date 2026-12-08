# REVIEW_FINAL: validasi akhir laporan E1 (Jacob dkk. 2018)

Tanggal: 8 Desember 2026. Validator independen (AI), hanya membaca dan tidak mengubah berkas lain.
Bahan yang diperiksa: `report/main.tex` (1006 baris) dengan nilai dari `report/numbers_filled.tex` (631 makro),
`report/PREREG_2026-12-07.md`, `results/*.json` (summary_table, stats, benchmark, saturation, bitwidth, sensitivity,
intarith_check, onnx_verification, sanity, run_all_timing, env), `docs/PAPER_NOTES_E1.md`, `docs/AI_AUDIT_LOG.md`,
`IF5152/IF5152-Project-Assignment.md`, serta `report/main.pdf` (13 halaman) yang dirender ke PNG 100 dpi
(`C:\Users\ASUS\AppData\Local\Temp\claude\s\829796467025\scratchpad\final_pages\p01.png` sampai `p13.png`).

Ringkasan jumlah temuan: **kritis 2, sedang 13, minor 22.** Daftar perbaikan berurutan ada di bagian 8.

---

## 1. Vonis H1–H4 dihitung ulang dari `results/`

Semua angka di bawah dihitung ulang langsung dari JSON, bukan dari makro.

| Hip. | Kriteria (prereg + perubahan 8 Des) | Hitung ulang | Vonis yang benar | Vonis di laporan |
|---|---|---|---|---|
| H1 | QAT-mk ORT kedua model: (i) Δ ≥ −2,1 pp; (ii) (E_INT8−E_FP32)/E_FP32 ≤ 10% | ResNet-18: 94,25−94,40 = −0,15 pp; (5,75−5,60)/5,60 = 2,68%. MobileNetV2: 92,46−93,02 = −0,56 pp; (7,54−6,98)/6,98 = 8,02%. | tereplikasi | tereplikasi (Tabel I, V-A, Kesimpulan, Abstrak): **konsisten, benar** |
| H2a | PyTorch MobileNetV2: Δ_PTQ-pt < −2,1 pp, dst.; bila Δ ≥ −2,1 → tidak | `torch_ptq_pertensor` 92,80 − 93,02 = −0,22 pp (McNemar p = 0,109) | tidak tereplikasi | tidak tereplikasi: **benar** |
| H2b | Hanya dinilai bila H2a lolos | H2a tidak lolos | tidak dinilai | tidak dinilai: **benar** |
| H3 | QAT-mk, 0 `Conv` float; Sp ≥ 1,13 dan batas bawah IK95 > 1 | `ort_optimized_ops` QAT-mk: 0 `Conv` (kedua model). Sp = 9,905/5,089 = 1,946 (IK95 1,935–1,956); 1,742/1,441 = 1,209 (IK95 1,190–1,242) | tereplikasi | tereplikasi: **benar** |
| H4 | (i) setiap lapisan uji ≥ 99% identik, ≤ 1 LSB, muat int32; (ii) graf QAT-pt tersimulasi vs INT8 tidak terbedakan | (i) 13 dari 15 baris lolos; gagal: `fc` ResNet-18 PTQ-pt 79/80 = 98,75% dan `features.2.conv.1.0` MobileNetV2 PTQ-mk 98,795%; semua ≤ 1 LSB, semua muat int32. (ii) `stats.json`: ResNet-18 p = 0,25, MobileNetV2 p = 0,0784 | Prereg tidak mendefinisikan tingkat vonis untuk H4; secara harfiah H4 = (i) **dan** (ii), jadi **tidak terpenuhi** | "sebagian" (diungkap terang-terangan sebagai label buatan) |

Catatan ketahanan (bukan kesalahan): dengan kriteria asli sebelum perubahan 8 Des (QAT-pt dan Sp_kons = median FP32 /
p90 INT8), vonis H1 dan H3 tetap sama. QAT-pt ORT: Δ = −0,08 / +0,08 pp, galat relatif 1,43% / −1,15%;
Sp_kons = 9,905/5,30 = 1,87 dan 1,742/1,49 = 1,17. Commit `29de1f1` (8 Des 17:21) yang memuat perubahan prereg juga
mendahului awal run penuh (pelatihan ResNet-18 selesai 17:45:45 setelah 1151,9 s, jadi mulai sekitar 17:26). Dua fakta
ini layak ditulis karena menangkal kesan bahwa kriteria diubah setelah hasil terlihat (lihat M21).

### S1 (sedang): label vonis H4 lebih longgar daripada prereg
- Lokasi: Tabel I baris H4 (main.tex 205–207), V-C (449–453), Abstrak (80–82), Kesimpulan (595).
- Bukti: prereg H4 hanya mendefinisikan (i) dan (ii), tanpa kategori "sebagian". Teks V-C sendiri mengakui bahwa "H4-i
  gagal secara formal".
- Perbaikan. Tabel I, kolom vonis: `tidak terpenuhi secara formal: (i) gagal pada 2 dari 15 uji lapisan (selisih
  $\le$1~LSB); (ii) terpenuhi (\ref{sec:intcheck})`. V-C: ganti `\textbf{Vonis H4: sebagian.}` dengan `\textbf{Vonis
  H4: tidak terpenuhi secara formal.}`, lalu ganti kalimat "Kriteria tidak mendefinisikan vonis ``sebagian''; ..."
  dengan: `Kegagalan H4-i berasal dari 1 keluaran dari 80 pada \texttt{fc} dan dari selisih pembulatan 1~LSB, bukan
  dari kesalahan derivasi; ambang 99\% pada 80 keluaran memang kasar, dan ini keterbatasan desain kriteria kami.`
  Abstrak dan Kesimpulan: "hanya terpenuhi sebagian" → "tidak terpenuhi secara formal (H4-i), walau H4-ii terpenuhi".
  Jika mahasiswa tetap memakai "sebagian", label itu harus diberi tanda petik dan catatan "di luar kriteria prereg" di
  Tabel I juga, tidak hanya di V-C.

---

## 2. Klaim kausal dan *overclaiming*

### K2 (kritis): Abstrak bertentangan dengan temuan terpenting laporan
- Lokasi: Abstrak, main.tex 82–83.
- Bukti: Abstrak menulis "Saturasi int16 ... terukur, tetapi dampaknya pada akurasi berada di batas derau". Padahal
  Kesimpulan (595–597) menyebut temuan terpenting bahwa PTQ-pc ORT tanpa `reduce_range` kehilangan akurasi yang
  terbedakan, dan VI-A mengaitkannya dengan saturasi U8S8: ResNet-18 −0,99 pp (p = 5,14×10⁻¹⁰), MobileNetV2 −0,63 pp
  (p = 1,84×10⁻⁴). Klaim "di batas derau" hanya berlaku untuk kernel PyTorch dengan skema makalah. Kalimat abstrak
  79–82 juga sepanjang 62 kata.
- Perbaikan. Ganti kalimat 79–83 dengan:
  `Menurut kriteria tersebut, klaim akurasi (H1) dan latensi (H3) tereplikasi pada kedua model. Klaim bahwa PTQ turun
  pada model kecil (H2a) tidak tereplikasi: PTQ per-tensor PyTorch pada MobileNetV2 hanya turun \mbTPTDlt\pp{} dan
  tidak terbedakan dari FP32. Verifikasi aritmetika integer (H4) tidak terpenuhi secara formal karena dua dari lima
  belas uji lapisan sedikit di bawah ambang kecocokan 99\%, walau selisihnya paling besar 1~LSB. Pada kernel PyTorch,
  saturasi int16 CPU AVX2 tanpa VNNI terukur tetapi dampaknya di batas derau. Sebaliknya, PTQ per-channel ORT tanpa
  \texttt{reduce\_range} turun \rnOPCDlt\pp{} (ResNet-18) dan \mbOPCDlt\pp{} (MobileNetV2), pola yang sesuai dengan
  saturasi tersebut.`

### S2 (sedang): "bukan penyebab utama penurunan akurasi" tidak dibatasi cakupannya
- Lokasi: IV-A, main.tex 306–308.
- Bukti: cek saturasi hanya mengukur kernel PyTorch. Di VI-A, penurunan PTQ terbesar (ORT PTQ-pc) justru diduga
  berasal dari saturasi.
- Perbaikan: `Kesimpulannya, pada kernel PyTorch saturasi merupakan bias kecil terhadap skema makalah. Di ORT, saturasi
  yang sama diduga menjadi penyebab penurunan PTQ-pc tanpa \texttt{reduce\_range} (Subbagian~\ref{sec:abl}), karena
  ORT/MLAS memakai instruksi yang sama \cite{ortquant}.`

### S3 (sedang): "Temuan ... bersifat platform" dinyatakan sebagai fakta
- Lokasi: Kesimpulan, main.tex 595–597.
- Bukti: tidak ada pengukuran ORT pada CPU dengan VNNI, dan cek saturasi tidak dijalankan untuk kernel ORT. Buktinya
  korelasional: PTQ-pc-rr, yang memakai bobot 7 bit, tidak turun.
- Perbaikan: `Temuan terpenting di luar hipotesis kemungkinan besar bersifat platform: pada CPU AVX2 tanpa VNNI, PTQ-pc
  ORT tanpa \texttt{reduce\_range} kehilangan akurasi yang terbedakan, dan penurunan itu hilang bila bobot dibatasi ke
  7 bit. CPU dengan VNNI tidak diuji.`

### S4 (sedang): generalisasi "PTQ 8-bit ... sudah cukup tanpa QAT" dibantah paragraf berikutnya
- Lokasi: VI-A, main.tex 505–506.
- Bukti: dua kalimat sesudahnya, PTQ-pc ORT turun 0,99 pp (p < 10⁻⁹). Di ORT, PTQ-mk dan PTQ-pt ResNet-18 juga
  terbedakan dari FP32 (`stats.json`: p = 0,0222 dan 0,0184), walau selisihnya kecil.
- Perbaikan: `Pada kedua model CIFAR-10 ini, PTQ 8-bit PyTorch dengan kalibrasi biasa sudah cukup tanpa QAT; di ORT
  hal ini berlaku selama saturasi dihindari (lihat paragraf berikut).`

### S5 (sedang): kesetaraan "float lalu QAT" dengan penundaan kuantisasi makalah dilebih-lebihkan
- Lokasi: III-B, main.tex 240–241. Juga Tabel X baris *Hyperparameter* (872–873).
- Bukti: menurut `docs/PAPER_NOTES_E1.md` §4.5, makalah hanya menunda kuantisasi **aktivasi** selama 50 ribu sampai
  2 juta langkah. Replikasi ini menunda bobot dan aktivasi sekaligus.
- Perbaikan: `Pelatihan float \cfgEpochs{} epoch yang diikuti QAT ini adalah padanan kasar penundaan kuantisasi
  makalah. Bedanya, makalah hanya menunda kuantisasi aktivasi, sedangkan di sini bobot dan aktivasi sama-sama mulai
  dikuantisasi saat QAT, dengan jumlah langkah yang jauh lebih kecil.`

### S6 (sedang): pernyataan "varian tercepat" salah untuk ResNet-18
- Lokasi: V-B, main.tex 424–426.
- Bukti (`benchmark.json`, b1 1T): ResNet-18 PTQ-pc-rr Sp = 2,21 (IK95 2,19–2,22) lebih tinggi daripada PTQ-pt ORT 2,18
  (2,16–2,20) dan QAT-pc 2,19 (2,18–2,21). PTQ-pc dan PTQ-pc-rr memiliki histogram operator dan bobot simetris yang
  sama, tetapi PTQ-pc lebih lambat (5,17 vs 4,49 ms). Ini petunjuk penting untuk paragraf yang sama.
- Perbaikan: `Varian tercepat adalah PTQ-pt ORT, PTQ-pc-rr, dan QAT-pc (ResNet-18: \rnOPTSpA\x, \rnOPCRRSpA\x, dan
  \rnOQPCSpA\x; MobileNetV2: \mbOPTSpA\x, \mbOPCRRSpA\x, dan \mbOQPCSpA\x), dengan IK95 yang saling tumpang tindih.`
  Setelah "Namun dugaan ini tidak menjelaskan PTQ-pc, yang bobotnya simetris", tambahkan: `PTQ-pc dan PTQ-pc-rr hanya
  berbeda pada rentang bobot, tetapi PTQ-pc lebih lambat; penyebabnya belum diketahui.`

### M1 (minor): dugaan zero-point ditulis dengan kata "sehingga" seolah sudah terbukti
- Lokasi: main.tex 426–428.
- Perbaikan: `Satu dugaan: bobot per-tensor hasil PyTorch memiliki \emph{zero-point} bukan nol di hampir semua lapisan
  (\texttt{results/qparams/}), sehingga MLAS perlu menghitung suku koreksi Pers.~(7)--(8).`

### M2 (minor): argumen H1 untuk MobileNetV2 belum lengkap
- Lokasi: V-A, main.tex 369–371.
- Bukti: selisih QAT-mk − QAT-pt di PyTorch = −0,50 pp. Sebagian sudah muncul di graf tersimulasi (92,76 vs 92,98:
  −0,22 pp), dan sebagian lagi muncul saat konversi INT8 (`mbFqGapMK` −0,19 pp vs `mbFqGapPT` +0,09 pp). Bagian kedua
  itu bisa sebagian berasal dari saturasi.
- Perbaikan: `graf tersimulasi QAT-mk sudah \mbQATfqMK\% (QAT-pt: \mbQATfqPT\%; FP32 PyTorch \mbTFPTop\%), dan konversi
  ke INT8 menambah \mbFqGapMK\pp{} (QAT-pt: \mbFqGapPT\pp)`.

### M3 (minor): "hanya dapat berasal dari saturasi"
- Lokasi: main.tex 300–301. Klaim ini cukup didukung oleh audit butir 20 (referensi eksak cocok > 99,99%), tetapi lebih
  aman ditulis: `selisih sebesar itu hampir pasti berasal dari saturasi (referensi eksak memakai rumus
  \emph{requantization} fbgemm yang sama)`.

### M4 (minor): "pada skema yang sama"
- Lokasi: main.tex 516. Audit R2 menyatakan PTQ per-tensor ORT (bobot simetris) dan PyTorch (bobot afin) bukan skema
  yang sama. Perbaikan: `Selisih PTQ PyTorch dan ORT pada skema bernama sama dapat berasal dari \emph{quantizer} dan
  simetri bobot yang berbeda.`

### M5 (minor): generalisasi pada sweep lebar bit
- Lokasi: Lampiran B-A, main.tex 687–689.
- Bukti: Hit. MobileNetV2 per-tensor = 1. Pada b = 7, W8A7 93,8 > W7A8 93,6 (Gambar 3), jadi bobot lebih sensitif.
- Perbaikan: `Hasilnya berlawanan dengan makalah: pada kedua model dan kedua granularitas, aktivasi lebih sensitif
  daripada bobot di hampir semua lebar bit (kecuali $b=7$ pada MobileNetV2 per-tensor, yang selisihnya di dalam
  derau). Hit.\ di Tabel~\ref{tab:bitwidth} bernilai 0 atau 1 dari 4.` Kalimat "Hitungan di Tabel VI kecil" dihapus.

---

## 3. Angka yang diketik tangan

Yang sudah diketahui (tidak dihitung ulang di sini): 28,5×, 1,81 GMAC, 93×, dan p McNemar saturasi.

### S7 (sedang): p McNemar yang kini sudah ada di `stats.json` masih ditulis "belum tersedia" atau dirujuk ke skrip
- Lokasi: VI-A, main.tex 512: "Uji McNemar langsung PTQ-pc vs PTQ-pc-rr belum tersedia" — **pernyataan ini kini
  salah**. `stats.json` → `ptq_ort_perchannel__vs__ptq_ort_perchannel_rr`: ResNet-18 p = 2,61×10⁻¹⁰, MobileNetV2
  p = 4,45×10⁻³ (keduanya terbedakan). V-C, main.tex 450–451: H4-ii dirujuk ke `extra_mcnemar.py`, padahal
  `stats.json` sudah memuat `torch_qat_fq_<s>__vs__torch_qat_<s>` (pt: 0,25 / 0,0784; pc: 0,0759 / 1; mk: 0,399 /
  0,163).
- Perbaikan (makro baru di `placeholders.json`, misalnya `rnMcPCvsRR`, `mbMcPCvsRR`, `rnMcFqPT`, `mbMcFqPT`, serta
  `rnMcSat`/`mbMcSat` untuk saturasi). Kalimat 512–513: `Uji McNemar langsung PTQ-pc vs PTQ-pc-rr juga terbedakan
  ($p=$~\rnMcPCvsRR{} dan \mbMcPCvsRR).` Kalimat 450–451: `Selisih itu tidak terbedakan (McNemar $p=$~\rnMcFqPT{} dan
  \mbMcFqPT), demikian pula pada QAT-pc dan QAT-mk.` Setelah itu, rujukan ke `extra_mcnemar.py` di 302–303 dan 451
  dapat dihapus.

### S8 (sedang): perkiraan waktu dari README ditulis, padahal waktu terukur tersedia
- Lokasi: Lampiran A, main.tex 620: "perkiraan README sekitar 4,5--5,5 jam".
- Bukti: jumlah `seconds` di `results/run_all_timing.json` = 2,72 jam (ResNet-18 1,30 jam; MobileNetV2 1,41 jam).
- Perbaikan: buat makro dari `run_all_timing.json` (misalnya `\runTotalH`), lalu tulis `durasi run penuh terukur
  \runTotalH{} jam (jumlah waktu tahap di \texttt{results/run\_all\_timing.json})`.

### M6 (minor): angka MAC lain di III-F juga diketik tangan
- Lokasi: main.tex 275: `0,56~GMAC`, `3,3\x`, `210\x`. Nilainya benar (`count_macs.py`: 0,555, 3,27×, 209,8×), tetapi
  harus ikut dijadikan makro bersama 28,5/1,81/93. Komentar makro `rnExtrapH` juga menulis "×93" secara manual.

### M7 (minor): konstanta eksperimen diketik tangan, padahal ada makro sejenis atau JSON sumbernya
- main.tex 100: "PyTorch 2.6" → `PyTorch \envTorch`.
- 224–225: momentum 0,9, *weight decay* 5×10⁻⁴, batch 128; 257: "5 iterasi *warm-up*" (b32); 259: "2.000 sampel
  ulang" *bootstrap*.
- 264: "8×32 citra kalibrasi"; 266, 552, 559, 998: "2.000 citra" (subset sensitivitas); 269: "2.000 citra uji" (gunakan
  `\bignum{\rnSatN}` seperti di 297); 696: gunakan `\bignum{\rnBwN}`.
- 434, 734, 761, 948: "8 citra validasi" (`intarith_check.json: n_images`); 683: "512 citra validasi"; 790: "2 citra".
- Saran: makro `cfg*`/`ia*` dari blok `hparams`/`config` JSON. Prioritas rendah karena nilainya konsisten dengan kode.

Nilai makalah yang diperiksa terhadap `PAPER_NOTES_E1.md` dan semuanya cocok: T4.1 (76,4/74,9; 78,0/76,6; 78,8/76,7;
Δ 1,4–2,1; galat relatif 6,4–9,9%), T4.3 (78,4/75,4; 78,3/74,2; 7 bit 0,4–0,5 pp), T4.4 (1,36/1,13; 1,98/1,85), T4.6
(2,19/1,91; 1,57/1,49), T4.7 (W4A8 −11,4%, W8A4 −3,5%), D.1 (batch 32, LR 10⁻⁵, 500.000 langkah, 50 *worker*, ~100
epoch), Bagian 3 (> 100×), dan penundaan 50 ribu–2 juta. Angka turunan juga benar: ±0,43–0,59 pp, 0,6–0,8 pp,
2,55 level, dan 2·255·127 = 64.770.

---

## 4. Fakta makalah

- Nomor tabel/gambar, nilai, dan perangkat keras (Snapdragon 835 big/LITTLE dan 821, gemmlowp vs Eigen, latensi hanya
  untuk MobileNet) benar.
- **M8 (minor)**, main.tex 731: "Makalah (Bagian~2.4 dan Lampiran~A) menjelaskan penjumlahan dua tensor". Catatan makalah
  hanya menempatkan *addition* di Lampiran A (Bagian 2.4 = *fused layer*). Cocokkan dengan PDF; jika tidak ada di 2.4,
  tulis `Makalah (Lampiran~A) menjelaskan ...`.
- **M9 (minor)**, main.tex 292–293: "pada CPU AVX2 tanpa VNNI ini PyTorch (fbgemm) membatasi aktivasi ke 7 bit"
  menyiratkan bahwa pembatasan itu bergantung pada CPU. `reduce_range=True` adalah bawaan *qconfig* x86 di semua CPU
  x86. Perbaikan: `Karena itu, \emph{qconfig} bawaan PyTorch x86 (fbgemm) membatasi \emph{aktivasi} ke 7 bit, ...`.

---

## 5. Bahasa (EYD V/KBBI)

### S9 (sedang): kalimat > 35 kata
- Abstrak 79–83 (62 kata): sudah dipecah di perbaikan K2.
- III-B 232–235 (≈46 kata). Pecah menjadi: `Dua skema lain adalah bawaan x86 dengan aktivasi 7 bit
  (\texttt{reduce\_range}) \cite{ptquant}. PTQ-pt sama dengan skema makalah kecuali aktivasi 7 bit dan bobot
  $[-128;127]$, sehingga PTQ-pt vs PTQ-mk mengisolasi efek aktivasi 8 bit penuh. PTQ-pc memakai ...`
- III-C 245–248 (≈50 kata). Pecah setelah "(aktivasi uint8, bobot int8, kalibrasi MinMax pada citra validasi yang
  sama)": `Ada tiga varian: per-channel, per-tensor (bobot simetris, aktivasi 8 bit penuh), dan per-channel dengan
  \texttt{reduce\_range} (PTQ-pc-rr). Pada ORT, opsi ini menguantisasi \emph{bobot} ke 7 bit; PTQ-pc-rr dipakai
  sebagai diagnostik saturasi AVX2 tanpa VNNI \cite{ortquant}.`
- III-E 264–269 (≈70 kata dalam satu kalimat berbutir (i)–(iii)): jadikan tiga kalimat, satu per metrik.
- IV 283–286 (≈40 kata), Lampiran B 681–684 (≈39 kata), dan Keterbatasan 599–602 (52 kata, berupa daftar; boleh
  dipertahankan atau dipecah dua).

### M10 (minor): kata tidak baku
- 248, 739: "mengkuantisasi" → **menguantisasi** (k luluh).
- 237, 316: "mensimulasikan" → **menyimulasikan** (KBBI).
- 427: "tak-nol" → **bukan nol**.

### M11 (minor): istilah asing tidak dimiringkan
- "sweep" di 685, 691, keterangan Tabel VI (701), dan Gambar 3 (724) → `\emph{sweep}` (atau gunakan "sapuan" secara
  konsisten). "batch" tidak pernah dimiringkan; ini konsisten, jadi boleh dibiarkan, tetapi idealnya `\emph{batch}`
  atau "tumpak" dipakai sekali di awal.

### M12 (minor): interval dengan koma bisa dibaca sebagai desimal
- Laporan memakai `(0;1)` dan `[0{,}5;1)` (112), tetapi `[0,255]`, `[-127,127]`, dan `[-128,127]` (116, 118, 143, 232,
  234, 859–861). Karena desimal ditulis dengan koma, `[0,255]` ambigu. Seragamkan dengan titik koma: `$[0;255]$`,
  `$[-127;127]$`, `$[-128;127]$`, `$[a;b]$`.

### M13 (minor): kalimat janggal atau tidak tepat
- 416–417: "Graf ORT QAT-mk memuat 0 (ResNet-18) dan 0 (MobileNetV2) \texttt{Conv} float." → `Graf ORT QAT-mk tidak
  memuat \texttt{Conv} float pada kedua model (\rnVerQMKfconv{} dan \mbVerQMKfconv).`
- 76: "Kriteria keempat hipotesis ditetapkan sebelum eksperimen." Ada lima kriteria (H1, H2a, H2b, H3, H4), dan
  perubahan dibuat sesudah uji cepat. Perbaikan: `Kriteria hipotesis H1--H4 ditetapkan sebelum run penuh.`
- Tabel I memakai "PTQ turun pada model kecil", Abstrak dan Kesimpulan memakai "PTQ gagal pada model kecil".
  Seragamkan menjadi "PTQ turun berarti pada model kecil".
- 82: "lapisan klasifikasi ResNet-18" → "lapisan klasifikasi ResNet-18 (PTQ-pt)", karena `fc` PTQ-pc dan PTQ-mk 100%.
- Format angka: Spearman `−0,0403` vs `0,23` (563, dari makro `rnSpearman`); Lv `100` vs `63,6` (Tabel V); `21,51%`
  (dua desimal) di antara nilai satu desimal. Seragamkan ke dua desimal (ρ) dan satu desimal (level, persen kanal) di
  `fill_numbers.py`.

Persen sudah ditulis tanpa spasi di semua tempat ("92,80%"). Minus sudah benar-benar tanda minus (`$-$` atau mode
matematika). Nama varian PTQ-pc/PTQ-pt/PTQ-mk/QAT-*/PTQ-pc-rr dan istilah makalah/lapisan sudah konsisten (tidak ada
"paper" atau "layer" di prosa).

---

## 6. Tipografi (PDF yang dirender)

### K1 (kritis): *placeholder* merah masih tercetak
- Lokasi: VII, main.tex 581; halaman 6, kolom kanan atas: "[nama/tanggal pencocokan manual]" berwarna merah.
- Perbaikan: mahasiswa mencocokkan sendiri angka T4.1/4.3/4.4/4.6/4.7 di laporan dengan PDF makalah (± 30 angka),
  lalu menulis `dicek silang oleh agen validator konten (juga AI) dan dicocokkan manual oleh mahasiswa terhadap PDF
  makalah pada <tanggal>.` Jika tidak sempat, hapus `\TBD` dan tulis jujur: `pencocokan manual terhadap PDF makalah
  tidak dilakukan; angka makalah hanya diverifikasi silang antar-agen AI.` Validator tidak boleh mengisi nama atau
  tanggal.

### S10 (sedang): tanda `--` pada `\texttt` sebaris tercetak sebagai en-dash, sehingga perintah salah bila disalin
- Lokasi: main.tex 585 (`--resume`, halaman 6), 615 (`--smoke`), 630 (`--resume`), 661–662 (`--results-only`,
  `--results-dir`) di halaman 8. Teks PDF yang diekstrak berbunyi "-smoke", "-resume", "-results-only".
  Blok `verbatim` tidak terdampak.
- Perbaikan: tulis `\texttt{-{}-smoke}`, `\texttt{-{}-resume}`, `\texttt{-{}-results-only}`, `\texttt{-{}-results-dir}`
  (atau `\verb|--smoke|`). Bisa juga dengan makro `\newcommand{\flag}[1]{\texttt{-{}-#1}}`.

### S11 (sedang): halaman 10 menyisakan satu kolom kosong dan judul yatim
- Lokasi: halaman 10, setelah Tabel IX (main.tex 802–841). Judul "LAMPIRAN C TABEL DAN GAMBAR TAMBAHAN" berada di dasar
  kolom kiri tanpa isi, dan seluruh kolom kanan kosong. Log mencatat "Text page 11 contains only floats".
- Perbaikan: sisipkan `\clearpage` tepat sebelum `\section{Tabel dan Gambar Tambahan}` (841). Bisa juga dengan mengganti
  `[!htbp]` Tabel IX/Gambar 5 menjadi `[t]`, agar Gambar 5 mengisi kolom kanan halaman 10.

### M14 (minor): Gambar 7 tidak sama dengan Tabel IV
- Halaman 12: Gambar 7 menulis 11,3 MB untuk PTQ-mk, QAT-pt, dan QAT-mk ResNet-18 (11,25 MB), sedangkan Tabel IV menulis
  11,2. Penyebabnya perbedaan pembulatan (matplotlib vs `fill_numbers.py`). Samakan aturan pembulatan di
  `make_figures.py`, atau tampilkan dua desimal di kedua tempat.

### M15 (minor): peringatan font `T1/ptm/m/scit`
- Keterangan Tabel III (`\emph{speedup}`, 382) dan Tabel XI (`\emph{eager}`, 887) memakai kapital kecil miring yang
  tidak tersedia, sehingga tercetak miring biasa. Ini kosmetik. Bila ingin bersih, hapus `\emph` di keterangan tabel.

### M16 (minor): spasi renggang
- IV-B, main.tex 311–320 (*underfull* badness 10000): halaman 3 kolom kanan, baris "mengenal operator
  fused_moving_avg_obs_fake_". Pertimbangkan `\texttt{fused\_moving\_avg\_obs\_fake\_quant}` dipindah ke baris
  tersendiri atau dipendekkan ("operator `fused_moving_avg_...`" lalu nama lengkap di Lampiran A).

### Catatan
- Badan utama berakhir di halaman 6 (Kesimpulan selesai di halaman 6), jadi syarat terpenuhi. Daftar referensi
  berlanjut ke sepertiga atas halaman 7, lalu `\clearpage` menyisakan halaman 7 yang hampir kosong. Ini wajar sebelum
  lampiran, tetapi jika penilai menghitung referensi sebagai halaman laporan, jumlahnya menjadi 7. Pertimbangkan
  `\footnotesize` untuk bibliografi atau memendekkan dua entri URL.
- Semua gambar terbaca pada 100 dpi. Keterangan cocok dengan isinya: Gambar 2 delapan varian, Gambar 6 garis
  BN/*observer* di epoch 4/6, Gambar 9 legenda Δ −0,30/−0,35 pp = `rnSensDlt`/`mbSensDlt`.

---

## 7. Cakupan tugas

| Butir tugas | Status | Catatan |
|---|---|---|
| 1. *Paper Claim Summary* | ada (II) | tabel, perangkat keras, data, dan *hyperparameter* makalah lengkap |
| 2. *Environment & Gap Analysis* | sebagian di lampiran | lihat S12 |
| 3. *Replication Results* | ada (V, Tabel II–III) | makalah vs replikasi; ekstrapolasi jam GPU (III-F), `max_memory_allocated` (Tabel X) |
| 4. *Diagnostic & Ablation* (E1: FP32 vs PTQ vs QAT di CPU ORT + lapisan sensitif) | ada (VI-A Tabel IV, VI-C Tabel V, Gambar 9) | |
| *Friction points* E1: fbgemm vs qnnpack; INT8 GPU tanpa TensorRT | GPU ada (VI-D); qnnpack hanya di Tabel X lampiran | lihat M17 |
| 5. *AI audit*: alat, 2–3 tugas, ≥ 1 bug AI + diagnosis + perbaikan | ada (VII) | lihat M18 |
| Perintah reproduksi persis | ada (Lampiran A) | rusak saat disalin karena S10 |

### S12 (sedang): versi PyTorch/CUDA dan akselerator hanya lengkap di lampiran
- Bukti: butir 2 tugas meminta "accelerator, PyTorch/CUDA versions" di laporan 4–6 halaman. Badan utama (IV) hanya
  merujuk Tabel X di lampiran. CUDA 12.4 dan RTX 3060 Laptop 6 GB tidak muncul di halaman 1–6.
- Perbaikan, kalimat pertama IV: `Replikasi berjalan pada \envCPU{} (AVX2, tanpa VNNI) untuk inferensi dan GPU \envGPU{}
  (\envVRAM{}~GB) untuk pelatihan, dengan PyTorch \envTorch, CUDA \envCUDA, dan ORT \envORT; Tabel~\ref{tab:gap} di
  lampiran merangkum ...`

### M17 (minor): *friction point* fbgemm vs qnnpack tidak ada di badan utama
- Tambahkan di IV-A atau IV-B: `\emph{Engine} qnnpack (bawaan ARM, paling dekat dengan lingkungan makalah) tidak
  tersedia di \emph{wheel} PyTorch Windows ini, sehingga semua model INT8 PyTorch memakai fbgemm (x86).`

### M18 (minor): audit AI belum menyatakan bug (a) sebagai bug buatan AI dan belum menjelaskan cara diagnosisnya
- Lokasi: main.tex 582–586. Tugas meminta bug "introduced by the AI tool". Audit butir 22 berlabel [AI], tetapi laporan
  tidak menyebutnya. Butir (b) adalah [LIB].
- Perbaikan untuk (a): `(a) Bug buatan agen AI: pada uji alur bertahap, log tahap QAT menampilkan ``resumed ... at epoch
  3'', yang berarti QAT memuat \emph{checkpoint} \texttt{*\_last.pth} dari run sebelumnya, padahal bobot FP32 asalnya
  sudah diganti, karena \texttt{run\_all} meneruskan \texttt{-{}-resume} ke QAT.` Untuk (b), tambahkan bahwa asumsi
  awal agen ("\emph{fake-quant} menjadi QDQ saat ekspor") salah (audit butir 1, [LIB][AI]).

### Kelengkapan lain
- **M19 (minor)**, Tabel IV (keterangan 495–499): pada baris PTQ-pc/PTQ-pt, kolom ORT berasal dari `quantize_static`
  ORT, sedangkan kolom PyTorch berasal dari PTQ PyTorch (dua model berbeda). Keterangan Tabel II menjelaskan hal ini,
  tetapi keterangan Tabel IV tidak. Tambahkan: `Pada baris PTQ-pc dan PTQ-pt, kolom ORT = \texttt{quantize\_static} ORT
  dan kolom PyTorch = PTQ PyTorch (\emph{quantizer} berbeda).`
- **M20 (minor)**, VI-A: ResNet-18 PTQ-pt dan PTQ-mk di ORT terbedakan dari FP32 (p = 0,0184; `rnMcOMK` 0,0222 sudah
  ada tetapi tidak dipakai), meskipun hanya −0,28 pp. Sebutkan satu kalimat agar tidak terkesan memilih p yang
  menguntungkan.
- **M21 (minor)**, II-D (177–180): tambahkan `Dengan kriteria asli (QAT-pt, Sp$_\text{kons}$), vonis H1 dan H3 tidak
  berubah.` dan sebutkan *commit* `29de1f1` sebagai bukti waktu perubahan kriteria.
- **M22 (minor, alat bantu, bukan teks laporan)**: `sanity.json` memberi WARN untuk `fc` ResNet-18 PTQ-pt (98,75%),
  tetapi tidak untuk `features.2.conv.1.0` MobileNetV2 PTQ-mk (98,79%). Tampaknya `sanity_check.py` belum memeriksa
  skema `paper`. Docstring `report/scripts/extra_mcnemar.py` juga sudah usang karena pasangan itu kini ada di
  `stats.json`.

---

## 8. Daftar perbaikan berurutan

1. **K1** Hapus atau isi `\TBD{nama/tanggal pencocokan manual}` (581). Mahasiswa yang mencocokkan; jangan dikarang.
2. **K2** Tulis ulang abstrak 79–83: pisahkan saturasi PyTorch (derau) dari penurunan PTQ-pc ORT (terbedakan), dan
   pecah kalimat 62 kata.
3. **S7** Buat makro dari `stats.json` untuk PTQ-pc vs PTQ-pc-rr, H4-ii, dan saturasi. Hapus "belum tersedia" (512)
   dan rujukan `extra_mcnemar.py` (302–303, 451).
4. **S10** Perbaiki `--` di `\texttt` (585, 615, 630, 661–662) agar perintah dapat disalin.
5. **S1** Ganti label H4 "sebagian" menjadi "tidak terpenuhi secara formal" di Tabel I, V-C, Abstrak, dan Kesimpulan,
   atau setidaknya beri tanda "di luar prereg" di Tabel I.
6. **S2/S3/S4** Batasi cakupan klaim saturasi (306–308), tandai temuan platform sebagai dugaan (595–597), dan batasi
   "PTQ sudah cukup" ke PyTorch (505–506).
7. **S6** Perbaiki "varian tercepat" (424–426) dengan PTQ-pc-rr dan IK95.
8. **S5** Koreksi kesetaraan penundaan kuantisasi (240–241, 872–873): makalah hanya menunda aktivasi.
9. **S12 + M17** Tambahkan versi PyTorch/CUDA/GPU dan catatan qnnpack ke badan utama IV.
10. **S11** Tambahkan `\clearpage` sebelum Lampiran C (841) untuk mengisi kolom kosong di halaman 10.
11. **S8** Ganti "perkiraan README 4,5–5,5 jam" dengan durasi terukur 2,7 jam dari `run_all_timing.json`.
12. **S9** Pecah kalimat panjang (232–235, 245–248, 264–269, 283–286, 681–684).
13. **M18** Nyatakan bug (a) sebagai buatan AI beserta cara diagnosisnya (baris log "resumed ... at epoch 3").
14. **M6/M7** Jadikan 0,56 GMAC, 3,3×, 210× (dan sebaiknya konstanta 2.000/8/512/2 citra) sebagai makro.
15. **M10–M13** Perbaikan bahasa: menguantisasi, menyimulasikan, bukan nol, *sweep*, interval dengan titik koma,
    kalimat "memuat 0 dan 0", "keempat hipotesis", serta "PTQ gagal" vs "PTQ turun".
16. **M1–M5, M8, M9, M14–M16, M19–M22** Perbaikan minor sisanya.
