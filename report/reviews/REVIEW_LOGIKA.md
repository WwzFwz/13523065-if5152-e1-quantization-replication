# Review Logika & Argumen: `report/main.tex`

Peninjau: validator logika & argumen (agen). Tanggal: 6 Des 2026. Objek: `report/main.tex` (draf dengan placeholder),
dibaca bersama `IF5152/IF5152-Project-Assignment.md`, `docs/PAPER_NOTES_E1.md`, `report/PLACEHOLDERS.md`, dan cek
singkat ke `src/sensitivity.py`, `src/intarith_check.py`, `src/benchmark.py`, `src/qat.py`. `main.tex` tidak diubah.

Skala keparahan: **kritis** (argumen bisa tidak sah atau angka bisa salah makna), **sedang** (melemahkan nilai
root-cause/ablasi), **minor** (kejelasan/gaya). Nomor baris merujuk ke `main.tex` per 6 Des 2026.

---

## 0. Ringkasan eksekutif

Kerangka draf sudah kuat: klaim paper dipetakan ke eksperimen (Tabel I), gap lingkungan dianalisis, dan ablasinya
kaya (granularitas, observer, reduce range, kalibrasi, sensitivitas, uji bit demi bit). Kelemahan logisnya ada di
empat titik:

1. **Tidak ada hipotesis eksplisit dan aturan keputusan yang dapat difalsifikasi.** Kriteria di Tabel I terlalu
   longgar (klaim a dan c) atau tanpa besaran (klaim b). Beberapa paragraf kondisional menafsirkan *kedua*
   kemungkinan hasil sebagai dukungan (l.466–468), sehingga klaim (b) praktis tidak bisa gagal.
2. **Beberapa penjelasan sebab belum terikat ke pengukuran**, dan dua di antaranya bertentangan dengan kode yang
   sudah ada: penyebab selisih 1 LSB (l.412–414) dan definisi rasio rentang bobot (l.476–479).
3. **Pasangan angka di abstrak dan kesimpulan tidak konsisten.** Akurasi diambil dari QAT-pt, sedangkan *speedup*
   diambil dari PTQ-pc (l.67–69, l.594–596). Kalimat terakhir abstrak (l.70–71) dan kesimpulan (l.596–597) menyatakan
   hasil sebagai fakta sebelum ada datanya.
4. **Anggaran halaman.** Badan utama sudah sekitar 6 halaman (Referensi mulai di halaman 7 pada PDF saat ini). Blok
   hipotesis dan interpretasi angka nyata perlu ruang, jadi harus ada yang dipangkas (lihat §4).

---

## 1. Alur naratif dan hipotesis

### 1.1 Temuan

| # | Lokasi | Masalah | Keparahan |
|---|---|---|---|
| N1 | Pendahuluan l.89–91; Tabel I l.188–199 | Ada empat "tujuan" di Pendahuluan (urutan a, c, b, e) dan empat "klaim" di Tabel I (a, b, c, e), tetapi tidak ada pertanyaan riset atau hipotesis yang diberi nomor. Label (d) hilang karena diwarisi dari PAPER_NOTES (klaim ReLU6), sehingga pembaca mengira ada yang terlewat. | kritis |
| N2 | Kesimpulan l.594–600 | Kesimpulan hanya mengulang angka. Tidak ada vonis per klaim ("tereplikasi / tereplikasi sebagian / tidak tereplikasi"), padahal rubrik menilai jawaban "why it worked or failed". | kritis |
| N3 | Seluruh Bag. V–VI | Urutan hasil → diagnosis tidak mengikuti klaim. Klaim (b) tersebar di V-A (Tabel III hanya berisi PTQ-pc, tanpa PTQ-pt), VI-A (l.466–473), dan VI-B (l.476–483). Pembaca harus merakit sendiri bukti untuk satu klaim. | sedang |
| N4 | Tabel III l.344–350 | Baris PTQ-pt, yang menjadi inti klaim (b) dan dikutip di abstrak (`\mbOPTDlt`), tidak ada di tabel perbandingan utama. Yang ada hanya PTQ-pc "surrogate". | sedang |
| N5 | l.230–231 | "Memulai dari model float terlatih adalah padanan praktis penundaan kuantisasi 500.000 step" ditulis sebagai fakta, padahal ini asumsi desain. | minor |

### 1.2 Usulan: hipotesis H1–H5 dan pemetaannya

Ganti label (a), (b), (c), (e) dengan H1–H5 di **semua** tempat (abstrak, Tabel I, Bag. V–VIII). Pemetaannya:

| H | Klaim paper | Besaran uji (makro) | Tabel/Gambar | Status |
|---|---|---|---|---|
| H1 | INT8 (QAT) hampir setara float, T4.1 | `\rnOQPTDlt`, `\mbOQPTDlt` (+ galat relatif) | Tabel III, Tabel V | konfirmatori |
| H2a | PTQ turun signifikan pada model kecil, Sec. 3 (efek) | `\mbOPTDlt`, `\rnOPTDlt`, celah $G=\Delta_\text{QAT-pt}-\Delta_\text{PTQ-pt}$ | Tabel III (tambah baris PTQ-pt), Tabel V | konfirmatori |
| H2b | Penyebabnya rentang bobot antar-channel, Sec. 3 (mekanisme) | `\mbTPCDlt` vs `\mbTPTHDlt`; level per channel; korelasi dengan pemulihan | Tabel V, Tabel VI, Gambar 3 | konfirmatori (mekanisme) |
| H3 | INT8 lebih cepat di CPU, T4.4/4.6 | `\rnOQPTSpA`, `\mbOQPTSpA` (+ PTQ-pc sebagai pembanding) | Tabel IV, Gambar 2 | konfirmatori |
| H4 | Jalur integer Pers. 1–11 setara jalur *dequantize* | bit-exact vs PyTorch dan vs requant float; `\rnQATfqPT` vs `\rnOQPTTop` | V-C | verifikasi tambahan |
| E1 (eksploratif) | Letak layer sensitif dan pengaruh kalibrasi (bukan klaim paper) | Tabel VI, Tabel VII | VI-C, VI-D | eksploratif, tanpa kriteria |

Catatan H4: `qat.py` sudah mencatat `test_top1_fakequant` (`\rnQATfqPC/PT`, `\mbQATfqPC/PT`), tetapi makro ini
**tidak dipakai** di teks. Selisih akurasi graph *fake-quant* dan graph INT8 terkonversi adalah uji tingkat jaringan
yang paling langsung untuk klaim "training mensimulasikan inferensi" (PAPER_NOTES §6, klaim e). Pakai makro itu.

Blok LaTeX siap tempel ada di §7.

---

## 2. Penalaran sebab-akibat (root cause)

| # | Lokasi | Pernyataan di draf | Masalah | Pengukuran minimal yang menutupnya | Keparahan |
|---|---|---|---|---|---|
| C1 | l.466–468 | "Jika celah PTQ-pc terhadap QAT kecil … tidak membantah klaim (b) … justru menunjukkan bahwa bobot per-channel … sudah menghapus mode kegagalan" | **Tidak dapat difalsifikasi.** Celah besar maupun kecil sama-sama dibaca sebagai dukungan. Celah PTQ-pc kecil hanya mendukung penjelasan per-channel jika PTQ-pt *juga* turun besar dan perpindahan granularitas saja (pt-hist → pc) memulihkannya. Jika PTQ-pt pun turun kecil, klaim (b) **tidak tereplikasi** pada skala ini. | Sudah ada (`TPTH` vs `TPC`). Cukup tambahkan aturan keputusan H2a/H2b (§7). | kritis |
| C2 | l.412–414 | "Selisih 1 LSB paling mungkin berasal dari pembulatan seri (ties) … RSHL pada NEON …" | **Bertentangan dengan kode.** Docstring `src/intarith_check.py` menyatakan fbgemm melakukan requantisasi dalam **float** dengan *round-half-even*, bukan dengan pengali *fixed-point* $M_0$. Penyebab selisih 1 LSB adalah *metode requantisasi* (fixed-point vs float), dan skrip sudah mengukurnya: `floatreq_vs_pytorch_exact_frac`. RSHL/NEON tidak relevan di x86. | Sudah dihitung: laporkan `intonly_vs_pytorch_exact_frac`, `floatreq_vs_pytorch_exact_frac`, `intonly_vs_floatreq_exact_frac`, `acc_fits_int32`. | kritis |
| C3 | l.252, l.476–479, `\rnRangeRatio` | "Rasio rentang bobot maksimum/minimum antar-channel … Paper menyebut lebih dari 100×" | **Besaran yang ditulis tidak dihitung kode.** `sensitivity.py` menghitung `w_range_ratio_tensor_over_median_ch` (rentang tensor / median rentang channel), `levels_median_ch_pertensor`, dan `frac_ch_below_8_levels_pertensor`. Tidak ada kunci `max_channel_range_ratio` atau `depthwise_median_channel_range_ratio`. Kalau angka kode dibandingkan dengan "100×" paper, perbandingannya tidak sebanding. | Tambahkan satu kolom `ch_rng.max()/ch_rng.min()` per layer (sama dengan definisi paper), atau ganti teks agar memakai "level kuantisasi efektif channel median" (lebih mekanistik; lihat rewrite R3). | kritis |
| C4 | l.356–360 | QAT MobileNetV2 melampaui ambang → "depthwise conv … 9 bobot per channel … akumulasinya pendek … ReLU tanpa batas" | Tiga mekanisme dicampur (heterogenitas rentang bobot, panjang akumulasi, rentang aktivasi), dan tidak ada yang dikaitkan ke pengukuran. Selain itu, setelah QAT, heterogenitas rentang seharusnya sudah sebagian dikompensasi; argumennya lebih cocok untuk PTQ. | (i) `mean_by_kind` di `sensitivity_*.json` (SQNR bobot pt vs pc per jenis layer: depthwise vs pointwise vs conv biasa). (ii) Opsional, murah: MobileNetV2 `--act relu6` hanya untuk PTQ-pt (kode sudah mendukung `act="relu6"`). Tanpa (ii), tulis faktor ReLU sebagai dugaan. | sedang |
| C5 | l.399–402 | "Jika speedup ResNet-18 > MobileNetV2, sejalan dengan pola paper (DM 100% vs 25%) … karena depthwise/pointwise kecil lebih dibatasi memori" | **Non-sequitur parsial.** Paper membandingkan arsitektur yang sama dengan lebar berbeda, sedangkan ResNet-18 vs MobileNetV2 berbeda arsitektur, aktivasi, jumlah Add, dan ukuran GEMM. Penjelasan "dibatasi memori/overhead" belum diukur. | Profil ORT (`SessionOptions.enable_profiling=True`, satu run b1 1T untuk FP32 dan INT8), lalu agregasi waktu per jenis operator: porsi `QuantizeLinear/DequantizeLinear`, depthwise `QLinearConv`, dan `QLinearAdd`. Cukup satu tabel kecil atau satu kalimat. | sedang |
| C6 | l.510–511 | "Jika akurasi jenuh pada 4–16 batch, galat PTQ didominasi bobot, bukan aktivasi" | **Non-sequitur.** Kejenuhan terhadap ukuran kalibrasi hanya berarti *estimasi rentang* aktivasi sudah konvergen. Galat kuantisasi aktivasi pada rentang yang sudah konvergen masih bisa dominan. Kaitan ke Tabel 4.7 (sensitivitas lebar bit) juga menjawab pertanyaan lain. | Dekomposisi: PTQ-pt *weight-only* (aktivasi float) vs *activation-only* (bobot float) pada kedua model. Masing-masing satu evaluasi (qconfig dengan `activation=PlaceholderObserver/float` atau `weight=` float). Bila tidak sempat, hapus kalimat sebab itu. | sedang |
| C7 | l.551–552 | "Bila SQNR rendah tetapi pemulihannya kecil, galat layer itu tidak diteruskan ke keputusan kelas" | **Terkonfon.** `activation_sqnr` di kode adalah SQNR **kumulatif** (galat semua layer sebelumnya ikut terbawa, lihat docstring). Layer dalam bisa ber-SQNR rendah karena galat hulu, dan membiarkan layer itu FP32 memang tidak menghapus galat hulu. Jadi "pemulihan kecil" tidak membuktikan galat "tidak diteruskan". SQNR juga diukur pada satu batch kalibrasi (in-sample). | Pakai prediktor terisolasi yang sudah ada: `w_sqnr_pertensor_db` (per layer, tidak kumulatif). Laporkan korelasi Spearman antara SQNR bobot pt dan `recovery_pp`. Sebut eksplisit bahwa SQNR aktivasi bersifat kumulatif. | sedang |
| C8 | l.481–483 | "BN folding memperburuk hal ini karena γ/σ per channel ikut memperlebar sebaran rentang" | Masuk akal, tetapi tidak diukur. | Hitung statistik yang sama pada bobot conv **sebelum** fusi (model FP32 belum di-fuse) vs sesudah. Ini perubahan beberapa baris di `weight_stats`. Kalau tidak dikerjakan, ubah menjadi "diduga". | minor |
| C9 | l.236–237 vs l.472–473, l.274–275 | PTQ-pc-rr disebut "diagnostik saturasi AVX2" (l.237) sekaligus "mengukur harga reduce range" (l.472) | Dua tafsiran berlawanan arah tanpa aturan keputusan. Pada CPU tanpa VNNI, jika saturasi terjadi, **PTQ-pc lebih buruk** daripada PTQ-pc-rr. Jika tidak terjadi, PTQ-pc-rr lebih buruk (harga 7 bit). | Tulis aturannya: $\Delta_\text{pc}-\Delta_\text{pc-rr}<-\delta$ → bukti saturasi; $>+\delta$ → harga 7 bit; $|\cdot|\le\delta$ → tak terbedakan ($\delta$ dari uji McNemar, §3). | sedang |
| C10 | Bag. III-B, Tabel I, l.226 | "Skema per-tensor paling dekat dengan paper" | Pada engine x86 semua observer aktivasi PyTorch memakai `reduce_range` (7 bit, l.226), sehingga QAT-pt/PTQ-pt PyTorch memakai **aktivasi 7 bit**, sedangkan paper 8 bit. Tabel 4.3 paper menunjukkan biaya tambahan 0,4–0,5 pp. Ini memengaruhi H1 secara langsung tetapi tidak disebut di Tabel I maupun kesimpulan. | Tidak perlu eksperimen. Tambahkan kalimat ke Tabel I atau keterbatasan; jadikan ini alasan memakai ambang −2,1 pp alih-alih −1,5 pp. | sedang |
| C11 | Klaim (b), desain | QAT-pt mendapat 5 epoch training tambahan, PTQ-pt tidak. | Celah QAT − PTQ menggabungkan dua efek: "sadar kuantisasi" dan "training tambahan". Pada CIFAR-10, checkpoint 30 epoch kosinus sudah konvergen, jadi efek kedua kemungkinan kecil, tetapi rubrik root-cause memberi nilai untuk kontrol ini. | Opsional (sekitar 5 epoch FP32): *fine-tune* FP32 5 epoch dengan LR 1e-3, lalu PTQ-pt. Bila tidak dikerjakan, sebut di keterbatasan. | minor |
| C12 | l.548–549 | Layer pertama sensitif karena "hanya 3 channel, sehingga akumulasinya pendek" | Akumulasi layer pertama 3×3×3 = 27 suku, lebih panjang daripada depthwise (9). Argumen "akumulasi pendek" lebih tepat untuk depthwise. Untuk layer pertama, alasan yang lebih kuat adalah input ternormalisasi dengan sebaran lebar dan satu `QuantizeLinear` tambahan. | Tidak perlu eksperimen; perbaiki kalimatnya. | minor |

### 2.1 Rewrite yang disarankan (bahasa Indonesia)

**R1, pengganti l.466–468 (C1):**
> Klaim H2a dinilai dari PTQ per-tensor, bukan dari PTQ per-channel. Jika $\Delta_\text{PTQ-pt}$ MobileNetV2 tidak
> melewati $-2{,}1$\pp, H2a tidak tereplikasi pada skala ini: untuk CIFAR-10, PTQ 8-bit sudah cukup tanpa QAT, dan
> hasil ini kami laporkan apa adanya. Jika $\Delta_\text{PTQ-pt}$ melewati ambang, H2b menguji penyebabnya: PTQ-pt-hist
> dan PTQ-pc hanya berbeda pada granularitas bobot, sehingga pemulihan $\Delta_\text{PTQ-pc}-\Delta_\text{PTQ-pt-hist}$
> mengukur seberapa besar kegagalan itu berasal dari rentang antar-channel.

**R2, pengganti l.412–414 (C2):**
> Selisih yang tersisa berasal dari metode requantisasi, bukan dari derivasi. fbgemm menskalakan ulang akumulator dalam
> float dengan pembulatan *half-even*, sedangkan Pers.~(6) memakai pengali *fixed-point* $M_0$ dan geser bulat. Referensi
> requantisasi float di numpy identik \iaFloatExact\% dengan PyTorch, dan jalur integer identik \TBD{...}\% dengan
> referensi float. Jadi derivasi Pers.~(1)--(11) benar, dan selisih 1 LSB hanya muncul pada elemen yang nilainya tepat
> di batas pembulatan. Akumulator int32 tidak pernah *overflow* (maksimum \TBD{acc\_abs\_max\_frac\_of\_int32} dari batas
> int32), sebuah analisis yang tidak dilakukan paper.

**R3, pengganti l.476–479 (C3), jika kolom max/min tidak ditambahkan:**
> Paper tidak mengukur akurasi PTQ, tetapi menyebut mekanismenya: dengan satu skala per layer, channel bertentang sempit
> hanya memakai sebagian kecil dari 255 level. Kami mengukurnya langsung. Pada bobot ter-*fold*, channel median memakai
> \TBD{levels\_median\_ch\_pertensor} level di ResNet-18, \TBD{...} level di MobileNetV2, dan \TBD{...} level pada
> \emph{depthwise conv}. Sebanyak \TBD{frac\_ch\_below\_8\_levels}\% channel \emph{depthwise} memakai kurang dari 8 level.

**R4, pengganti l.510–511 (C6), tanpa eksperimen tambahan:**
> Kejenuhan akurasi pada 4--16 batch berarti estimasi rentang aktivasi sudah stabil, sehingga ukuran kalibrasi bukan
> penyebab utama galat PTQ. Data ini tidak memisahkan galat bobot dari galat aktivasi.

**R5, pengganti l.551–552 (C7):**
> SQNR aktivasi di Gambar~\ref{fig:sens} bersifat kumulatif: galat semua layer sebelumnya ikut terhitung. Karena itu
> SQNR rendah di layer dalam tidak berarti layer itu sendiri sensitif. Sebagai prediktor per layer kami memakai SQNR
> bobot per-tensor; korelasi Spearman dengan pemulihan akurasi adalah $\rho=$~\TBD{...}.

---

## 3. Paragraf kondisional (`% REVISI-SETELAH-RUN`) dan kriteria keberhasilan

### 3.1 Evaluasi kriteria di Tabel I

| Klaim | Kriteria draf | Masalah | Keparahan |
|---|---|---|---|
| (a) | $\lvert\Delta_\text{QAT}\rvert\le2{,}1$ pp | (i) Nilai mutlak tidak tepat: kenaikan akurasi seharusnya tidak "gagal". Gunakan sisi satu: $\Delta\ge-2{,}1$. (ii) Draf sendiri mengakui efek plafon (l.356–357: "syarat minimum, bukan bukti kuat"). Kriteria yang hampir pasti lolos tidak informatif. Perlu kriteria kedua yang disesuaikan skala. (iii) Ambang 2,1 harus dijelaskan sebagai pilihan yang disengaja: paper menulis "within 2%" tetapi ResNet-150 turun 2,1 pp, jadi kami memakai kasus terburuk tabel, bukan teks. | kritis |
| (b) | "lebih negatif daripada $\Delta_\text{QAT}$ dan daripada ResNet-18" | Tanpa besaran: selisih 0,1 pp (di bawah derau) sudah "lolos". Perbandingan dengan ResNet-18 juga terkonfon arsitektur, aktivasi, dan jumlah parameter. | kritis |
| (c) | *Speedup* > 1× pada b1 1T | Tanpa margin derau. Rasio 1,02× pada laptop dengan *turbo boost* tidak bermakna. Varian yang dinilai juga tidak ditetapkan (abstrak memakai PTQ-pc). | kritis |
| (e) | ≥99% identik dan ≤1 LSB | Wajar. Tambahkan atribusi (requant float) dan uji tingkat jaringan (*fake-quant* vs INT8). | minor |

### 3.2 Derau dan "tak terbedakan"

- Kesimpulan l.598 menulis "selisih di bawah sekitar 0,3 pp tidak dapat dibedakan dari variasi antar-run". **Angka ini
  tidak berasal dari pengukuran mana pun** (aturan "jangan mengarang angka"). Ganti dengan salah satu:
  (a) galat baku binomial untuk 10.000 citra uji, $\sqrt{p(1-p)/10^4}\approx0{,}22$–$0{,}26$ pp pada $p=0{,}93$–$0{,}95$
  (ini derau *sampling* set uji, bukan antar-seed); atau
  (b) **uji McNemar** berpasangan pada prediksi per citra FP32 vs INT8 (prediksinya sudah dihitung saat evaluasi, jadi
  hanya perlu disimpan). Ini cara yang benar untuk membandingkan dua model pada set uji yang sama; atau
  (c) variasi antar-seed terukur: ulang **hanya QAT-pt** (5 epoch, murah) dengan 2 seed tambahan.
- Latensi: `benchmark.py` hanya menyimpan median/p90/mean/std. Untuk CI rasio median, simpan semua waktu per iterasi
  lalu lakukan *bootstrap* (1.000 resample). Alternatif yang lebih murah: jalankan benchmark 3 kali dengan urutan varian
  diacak atau bergantian, lalu laporkan rentang min–maks *speedup*. FP32 diukur di awal dan di akhir untuk membatasi
  *drift* termal.

### 3.3 Paragraf kondisional satu per satu

| Lokasi | Cabang yang ditulis | Cabang yang hilang / aturan keputusan |
|---|---|---|
| Abstrak l.58–71 | Mengasumsikan hasil (kalimat terakhir menyatakan per-channel "menghilangkan" mode kegagalan) | Tulis ulang setelah run. Kalimat terakhir hanya boleh muncul jika H2b lolos. |
| l.355–360 (akurasi) | Hanya "QAT MBv2 melampaui ambang, ResNet tidak" | Tambahkan: keduanya lolos (kasus paling mungkin) → vonis H1 "tereplikasi", disertai catatan plafon dan kriteria galat relatif. Keduanya gagal → curigai pipeline dulu (bandingkan dengan `\rnQATfqPT`, kesepakatan ONNX, BN beku), baru gap skema (7 bit, ReLU). |
| l.398–405 (latensi) | > ResNet/MBv2 dan ≤1× | Tambahkan cabang "1 < S < 1,13" (parsial) dan aturan CI. Terapkan pemeriksaan histogram operator ke **semua** model, bukan hanya PTQ-pc ResNet-18. |
| l.408–416 (intarith) | Hanya kasus 1 LSB | Tambahkan cabang: >1 LSB atau <99% → bug implementasi (zero-point padding, bias, pembulatan M0); laporkan per layer (conv, depthwise, linear; per-tensor dan per-channel; kode sudah menghasilkannya). |
| l.465–473 (ablasi) | Lihat C1/C9 | Aturan H2a/H2b dan aturan rr (C9). |
| l.480–483 (rentang) | Hanya "depthwise >100×, ResNet <100×" | Tambahkan: keduanya di bawah 100× tetapi PTQ-pt MBv2 tetap turun → mekanisme lain (aktivasi/ReLU, C4). Keduanya di atas 100× → ambang 100× bukan pembeda pada skala ini. |
| l.506–512 (kalibrasi) | Hanya "jenuh" | Tambahkan: tidak jenuh hingga 64 batch → rentang MinMax didominasi *outlier*; bandingkan dengan observer histogram (pt-hist). |
| l.545–552 (sensitivitas) | Dua cabang (satu-dua layer dominan; SQNR vs pemulihan) | Tetapkan ambang "dominan", misalnya satu layer memulihkan ≥50% dari total penurunan PTQ-pt. Perbaiki tafsiran SQNR (C7). |
| l.562–567 (GPU) | Satu cabang | Sudah cukup (hasil probe tercatat). Pangkas panjangnya (§4). |
| l.593–600 (kesimpulan) | Mengasumsikan H2 | Ganti dengan vonis per hipotesis (§7, blok 2). |

### 3.4 Pra-registrasi

Tabel I menyebut kriteria "ditetapkan sebelum eksperimen dijalankan" (l.179). Agar klaim ini jujur dan dapat
diperiksa: (1) tetapkan blok §7 **sekarang**, sebelum `results/` final ada; (2) simpan salinan bertanggal
(misalnya `report/PREREG_2026-12-06.md` atau hash file) dan rujuk di Lampiran A; (3) jika ada kriteria yang diubah
setelah melihat hasil, tulis begitu.

---

## 4. Urutan bagian, redundansi, dan anggaran halaman

PDF saat ini (placeholder pendek, gambar berupa kotak dengan tinggi mirip versi final): Bag. I–VIII berakhir di
halaman 6, Referensi di halaman 7, Lampiran di halaman 8. Blok H1–H5 menambah sekitar 0,3 halaman, dan interpretasi
angka nyata biasanya sedikit lebih panjang daripada paragraf kondisional. **Target pemangkasan sekitar 0,5–0,7
halaman.**

| Prioritas | Pangkas / gabung | Perkiraan hemat |
|---|---|---|
| 1 | **Tabel V (ablasi, `table*`, 24 baris × 11 kolom).** Pindahkan blok PyTorch ke lampiran (runtime target adalah ORT; PyTorch hanya perlu kolom Top-1/Δ untuk isolasi pt-hist), atau buang kolom p90 dan b1-4T dari badan utama. | 0,2–0,25 hlm |
| 2 | **Tabel IV vs kolom *Sp.* Tabel V:** angka *speedup* yang sama muncul dua kali. Pertahankan Tabel IV (paper vs kami) dan buang kolom *Sp.* dari Tabel V, atau sebaliknya. | 0,05 hlm |
| 3 | **Bag. IV:** paragraf pembuka, baris terakhir Tabel II ("Dependensi dan ekspor"), dan Subbag. IV-A mengulang isi yang sama (onnxscript, fused fake-quant). Hapus baris tabel itu dan cukup rujuk IV-A. | 0,1 hlm |
| 4 | **VI-E qnnpack:** satu paragraf tentang hal yang *tidak diukur*. Cukup dua kalimat (bawaan berbeda: per-tensor 8-bit vs per-channel 7-bit; tidak tersedia di wheel). Pertahankan paragraf GPU karena berisi bukti probe. | 0,1 hlm |
| 5 | **Gambar 1(b) (graph QAT)** bersifat generik dan tidak dirujuk oleh hasil apa pun. Pindahkan ke lampiran, atau jadikan Gambar 1 satu kolom berisi panel (a) saja (panel a dirujuk oleh uji bit demi bit). | 0,1–0,15 hlm |
| 6 | **II-A:** kurangi detail Pers. 7–10 menjadi satu kalimat (Gambar 1a sudah memvisualkannya). | 0,05 hlm |
| 7 | **Pendahuluan l.91–94** (daftar kontribusi) tumpang-tindih dengan abstrak dan Tabel I. Ganti dengan satu kalimat yang merujuk ke H1–H5. | 0,05 hlm |
| 8 | l.414–416 (selisih logit ekspor ONNX) adalah validasi pipeline, bukan uji klaim. Pindahkan ke III-C. | netral (memperjelas) |

**Gambar dan tabel yang dirujuk tetapi tidak ditafsirkan:**
- Gambar 2 (`fig:acclat`, l.364) hanya dirujuk sebagai "angka absolut ada di …". Tambahkan satu kalimat tafsir: model
  INT8 mana yang mendominasi Pareto, dan apakah ada titik INT8 yang lebih lambat sekaligus kurang akurat.
- `fig:curves` dan `fig:size` (lampiran) **tidak pernah dirujuk**. Rujuk keduanya (kurva QAT relevan untuk memilih epoch
  QAT dan membekukan BN; ukuran relevan untuk klaim "≈4× lebih kecil" di l.81) atau hapus.
- Makro yang didefinisikan tetapi tidak dipakai, padahal bernilai argumen: `\rnQATfqPT/PC` dan `\mbQATfqPT/PC` (H4),
  `\rnTrainMin` (rigor), `\rnQATbestPT` (apakah epoch terbaik terjadi setelah observer dibekukan).
- l.81 menyebut ukuran "sekitar empat kali" lebih kecil. Klaim ini harus dicek dengan kolom Ukuran Tabel V dan
  `fig:size`.

**Kesimpulan menambah klaim baru:** l.596–597 ("bobot per-channel bawaan x86 menghapus mode kegagalan …") adalah
klaim kausal yang belum dibuktikan di Bag. VI. Hal yang sama berlaku untuk abstrak l.70–71. Kalimat ini harus
bersyarat pada H2b.

---

## 5. Konsistensi

| # | Lokasi | Masalah | Perbaikan | Keparahan |
|---|---|---|---|---|
| K1 | Abstrak l.66–69; Kesimpulan l.594–596 | H1 memakai **QAT-pt**, sedangkan H3 memakai **PTQ-pc** (`\rnOPCSpA`). Klaim paper adalah bahwa *model integer yang sama* akurat sekaligus cepat. | Laporkan *speedup* QAT-pt (`\rnOQPTSpA`, `\mbOQPTSpA`) sebagai angka utama H3; PTQ-pc boleh di kurung. | kritis |
| K2 | Tabel VI caption l.526 dan Gambar 3 | "pemulihan akurasi **uji**", padahal `sensitivity.py` mengevaluasi pada **subset validasi** 2.000 citra yang terpisah dari kalibrasi. | Ganti dengan "akurasi validasi (subset 2.000 citra, terpisah dari kalibrasi)". Pada n = 2.000, pemulihan < sekitar 0,5 pp berada di batas derau; sebutkan. | kritis |
| K3 | `\rnRangeRatio`, `\mbDwRangeRatio`, `\iaExact`, `\rnSqnrMed`, `\rnSensARec` | Kunci di PLACEHOLDERS (asumsi 2) tidak cocok dengan JSON yang dihasilkan kode sekarang: `sensitivity_<arch>.json` menyimpan `schemes/<scheme>/top5_sensitive[i]/recovery_pp`, tidak ada `sqnr_median_db` / `max_channel_range_ratio`; `intarith_check.py` menulis `intarith_check.json` dengan `schemes/<scheme>/…/intonly_vs_pytorch_exact_frac`. Komentar l.255 dan l.610 ("skrip belum ada") sudah usang. | Petakan ulang makro ke kunci nyata. Jika besaran yang dilaporkan berubah (C3), ubah juga teksnya. | sedang |
| K4 | Seluruh dokumen | Tanda Δ: tabel memakai Δ = INT8 − FP32 (negatif = turun), abstrak menulis "turun 1,4–2,1 poin persen" (positif), Tabel I menulis $\lvert\Delta\rvert$. Kode memakai `drop_vs_fp32 = FP32 − INT8` (tanda terbalik, PLACEHOLDERS l.10). | Satu konvensi: Δ bertanda (negatif = turun) di mana pun ada simbol Δ; kata "turun X pp" hanya dengan X positif. Definisikan sekali di III-B. Definisikan juga celah $G$. | sedang |
| K5 | Tabel IV | Kolom "*Speedup*" berisi "a / b" dengan makna berbeda per baris: paper = big/LITTLE (latensi 1T); kami = b1-1T latensi / b32-4T **throughput**. | Pisahkan menjadi dua kolom ("b1, 1T" dan "b32, 4T thr.") dan tulis "–" untuk paper. Baris paper big/LITTLE bisa dijadikan dua baris atau satu kolom "inti". | sedang |
| K6 | Nama varian | Label varian ditulis dalam banyak bentuk: "QAT per-tensor" / "QAT-pt" / "skema per-tensor" / "per-tensor-hist" / "PTQ-pt-hist"; "Surr. PTQ-pc"; label ORT vs PyTorch tidak dibedakan di Tabel III. | Definisikan label sekali di III-B (misalnya `PTQ-pt`, `PTQ-pt-hist`, `PTQ-pc`, `PTQ-pc-rr`, `QAT-pt`, `QAT-pc`; awalan "ORT/PT" untuk runtime) dan pakai label yang sama di semua tempat. | minor |
| K7 | l.226 vs Tabel II | PTQ-pt ORT memakai MinMax **8 bit**, sedangkan PTQ-pt PyTorch memakai **7 bit** + MinMax. Dua faktor berbeda sekaligus. l.471 menyebutnya, tetapi Tabel III/abstrak memakai angka ORT tanpa catatan. | Satu klausa di caption Tabel III. | minor |
| K8 | Klaim (d) | Label "d" hilang (lihat N1). | Ganti dengan H1–H5. | minor |

**Kejujuran batasan cakupan (l.597–600).** Yang sudah disebut: satu seed, turbo/suhu, tanpa ARM, T4.3/4.7–4.8 tidak
direplikasi. **Yang belum disebut di kesimpulan** (sebagian ada di Tabel II, tetapi kesimpulan harus berdiri sendiri):
- CIFAR-10 32×32 vs ImageNet 224: efek plafon pada akurasi, dan GEMM kecil yang memperbesar porsi *overhead* Q/DQ pada
  latensi.
- ResNet-18 vs ResNet-50/100/150: Tabel 4.1 paper menunjukkan penurunan cenderung bertambah dengan kedalaman.
- x86 (AVX2, kemungkinan tanpa VNNI) + ORT/MLAS vs ARM NEON + TFLite/gemmlowp (paper juga memakai Eigen untuk float).
- Aktivasi 7 bit (reduce range) pada semua varian PyTorch, termasuk QAT-pt (C10).
- MobileNetV2 memakai ReLU, bukan ReLU6.
- QAT berupa *fine-tune* 5 epoch dari checkpoint FP32, bukan training penuh dengan delay 500k step.
- Ablasi kalibrasi dievaluasi pada set **uji** (PLACEHOLDERS asumsi 5). Lebih bersih jika memakai `--ablation-eval val`;
  jika tetap uji, nyatakan bahwa tidak ada keputusan yang diambil dari angka itu.
- `max_memory_allocated` belum dicatat kode (`\rnPeakMem`), padahal disebut eksplisit di brief tugas.

---

## 6. Kecocokan dengan rubrik (draf saat ini, dengan asumsi placeholder diisi jujur)

| Komponen (bobot) | Skor 1–5 | Alasan | Yang menaikkan skor |
|---|---|---|---|
| Experimental Execution & Rigor (30%) | **4** | Seed tetap, perintah reproduksi, versi lingkungan lengkap, split val/test bersih, verifikasi ONNX (kesepakatan top-1, histogram operator). Kurang: satu seed tanpa analisis derau, angka "0,3 pp" tanpa dasar, `max_memory_allocated` belum dicatat, ablasi kalibrasi di set uji, perintah sensitivitas/intarith masih placeholder. | McNemar atau CI *bootstrap*; 2 seed tambahan untuk QAT-pt; catat memori puncak; benchmark diulang dengan urutan bergantian; perbarui Lampiran A dengan skrip yang sekarang sudah ada. |
| Root-Cause Analysis (30%) | **3** | Analisis gap (reduce range ↔ [−127,127], fbgemm vs qnnpack, ReLU vs ReLU6) bagus. Namun sebagian besar penjelasan sebab masih kondisional dan tidak terikat ke pengukuran (C4–C7), dua bertentangan dengan kode (C2, C3), dan klaim (b) tidak dapat difalsifikasi (C1). | Terapkan R1–R5; pakai metrik level per channel dan SQNR bobot yang sudah dihitung; profil ORT per operator; dekomposisi bobot vs aktivasi; atribusi requant float pada uji integer. Dengan itu skor bisa 4–5. |
| Diagnostic & Ablation (20%) | **4** | Ablasi wajib E1 lengkap, ditambah isolasi granularitas (pt-hist), observer, reduce range, kalibrasi, dan sensitivitas per layer dengan *leave-one-FP32*. Kurang: aturan keputusan, visual (hanya 2 gambar di badan), kontrol "training tambahan" untuk QAT. | Aturan H2b; satu gambar mekanistik (level per channel per jenis layer, atau Pareto akurasi–latensi yang ditafsirkan); kontrol FP32+5 epoch → PTQ (opsional). |
| AI Coding Tool Reflection (10%) | **2** (sekarang) → 4–5 bila log diisi | Alat dan dua tugas yang dipercepat sudah jelas, tetapi entri bug/halusinasi masih placeholder. Rubrik mewajibkan satu kasus nyata. | Isi dari `docs/AI_AUDIT_LOG.md`: gejala → diagnosis (log, uji kesetaraan) → perbaikan → pelajaran. **Kandidat yang bisa diverifikasi:** draf laporan (ditulis AI) menjelaskan selisih 1 LSB dengan "pembulatan seri / RSHL NEON", padahal kode (juga AI) menyatakan fbgemm melakukan requantisasi float. Jika mahasiswa mengonfirmasi bahwa teks itu dihasilkan AI, ini contoh halusinasi penjelasan yang ditangkap lewat uji referensi float. Jangan dipakai tanpa konfirmasi. |
| Report Clarity & Presentation (10%) | **3** | Struktur IEEE rapi, tabel padat, Gambar 1 informatif. Kurang: halaman di batas atas, Tabel V terlalu lebar, dua gambar lampiran tidak dirujuk, label varian dan tanda Δ tidak seragam, terlalu banyak paragraf "jika … maka …". | Pangkasan §4, konvensi §5, vonis per hipotesis di kesimpulan, satu kalimat tafsir untuk setiap tabel/gambar. |

Perkiraan nilai tertimbang sekarang sekitar 3,4/5 (≈ 68/100). Setelah perbaikan prioritas 1–8 di bawah, realistis
4,2–4,5/5.

---

## 7. Blok hipotesis dan kriteria keberhasilan (siap tempel ke LaTeX)

### Blok 1: menggantikan kalimat terakhir II-C (l.178–179) dan kolom "Kriteria" Tabel I

Tempel setelah paragraf II-C. Blok ini memakai `\pp` dan `\x` yang sudah didefinisikan di preamble.

```latex
\subsection{Hipotesis dan Kriteria Keberhasilan}\label{sec:hyp}
Notasi: $\Delta_v=\mathrm{Acc}(v)-\mathrm{Acc}(\text{FP32})$ dalam poin persen pada \emph{runtime} yang sama
(negatif = turun); $G=\Delta_\text{QAT-pt}-\Delta_\text{PTQ-pt}$ adalah akurasi yang dipulihkan QAT;
$E=100-\mathrm{Acc}$ adalah laju galat; \emph{speedup} $\mathit{Sp}$ adalah median latensi FP32 dibagi median
latensi INT8 (batch 1, satu \emph{thread}, ONNX Runtime). Selisih akurasi dua model pada set uji yang sama dinyatakan
\emph{terbedakan} bila uji McNemar berpasangan memberi $p<0{,}05$. Kriteria berikut ditetapkan pada \reportdate,
sebelum hasil akhir tersedia.
\begin{itemize}
\item \textbf{H1} (Tabel~4.1, INT8 hampir setara float). Untuk QAT-pt pada kedua model:
  (i) $\Delta_\text{QAT-pt}\ge-2{,}1$\pp, yaitu penurunan terbesar di Tabel~4.1. Kami sengaja tidak memakai
  ``\emph{within 2\%}'' dari teks paper karena ResNet-150 sendiri turun 2,1\pp. (ii) Karena akurasi CIFAR-10 mendekati
  plafon, kenaikan galat relatif $(E_\text{INT8}-E_\text{FP32})/E_\text{FP32}$ harus $\le10\%$; nilai ini setara
  Tabel~4.1, yang memberi 6,4/6,4/9,9\% untuk ResNet-50/100/150.
  \emph{Tereplikasi} bila (i) dan (ii) terpenuhi, \emph{tereplikasi lemah} bila hanya (i), \emph{tidak tereplikasi}
  bila (i) gagal.
\item \textbf{H2a} (Sec.~3, PTQ turun signifikan pada model kecil). Pada MobileNetV2: $\Delta_\text{PTQ-pt}<-2{,}1$\pp,
  yaitu di luar toleransi H1, dan $G\ge\max(1\pp,\;0{,}5\,|\Delta_\text{PTQ-pt}|)$, artinya QAT memulihkan
  setidaknya separuh penurunan. Selain itu $G_\text{MobileNetV2}>G_\text{ResNet-18}$ secara terbedakan.
  Jika $\Delta_\text{PTQ-pt}\ge-2{,}1$\pp, H2a \emph{tidak tereplikasi} pada skala ini.
\item \textbf{H2b} (Sec.~3, mekanisme rentang antar-channel). Hanya dinilai bila H2a terpenuhi:
  (i) mengganti granularitas bobot saja memulihkan setidaknya separuh penurunan,
  $\Delta_\text{PTQ-pc}-\Delta_\text{PTQ-pt-hist}\ge0{,}5\,|\Delta_\text{PTQ-pt-hist}|$; dan
  (ii) setidaknya dua dari tiga layer dengan pemulihan terbesar (Tabel~\ref{tab:sens}) adalah layer yang channel
  mediannya memakai kurang dari 16 dari 255 level pada kuantisasi bobot per-tensor.
\item \textbf{H3} (Tabel~4.4/4.6, INT8 lebih cepat di CPU). Dinilai pada model yang dipakai untuk H1 (QAT-pt), dengan
  syarat histogram operator tidak memuat \texttt{Conv} float. \emph{Tereplikasi} bila $\mathit{Sp}\ge1{,}13$\x, yaitu
  batas bawah rentang satu \emph{thread} paper, dan interval kepercayaan 95\% (\emph{bootstrap}) tidak memuat 1.
  \emph{Tereplikasi sebagian} bila $1<\mathit{Sp}<1{,}13$\x{} dengan interval yang tidak memuat 1.
  \emph{Tidak tereplikasi} bila interval memuat 1 atau $\mathit{Sp}<1$\x.
\item \textbf{H4} (Pers.~1--11, jalur integer setara jalur \emph{dequantize}; verifikasi tambahan).
  (i) Pada setiap layer yang diuji (conv, \emph{depthwise}, linear; per-tensor dan per-channel), $\ge99\%$ keluaran
  integer identik dengan PyTorch INT8, selisih maksimum $\le1$~LSB, dan akumulator tidak melampaui int32.
  (ii) Pada tingkat jaringan, akurasi graph \emph{fake-quant} QAT dan akurasinya setelah dikonversi ke INT8 berselisih
  $\le0{,}2$\pp{} tanpa beda terbedakan.
\end{itemize}
Analisis layer sensitif dan ukuran kalibrasi (Subbagian~VI-C--D) bersifat \emph{eksploratif} dan tidak memakai
kriteria lulus/gagal.
```

Isi kolom "Kriteria" Tabel I (ringkas, merujuk blok di atas):

```latex
H1 & ... & ... & $\Delta_\text{QAT-pt}\ge-2{,}1$\pp{} dan kenaikan galat relatif $\le10\%$ (Subbag.~\ref{sec:hyp}) \\
H2a/b & ... & ... & $\Delta_\text{PTQ-pt}^{\text{MBv2}}<-2{,}1$\pp, QAT memulihkan $\ge$50\%; granularitas memulihkan $\ge$50\% \\
H3 & ... & ... & $\mathit{Sp}\ge1{,}13$\x{} (QAT-pt, b1, 1T), CI 95\% tidak memuat 1 \\
H4 & ... & ... & $\ge$99\% identik, $\le$1 LSB, tanpa \emph{overflow}; \emph{fake-quant} vs INT8 $\le0{,}2$\pp \\
```

### Blok 2: kerangka kesimpulan (menggantikan l.594–597)

```latex
% REVISI-SETELAH-RUN: pilih satu vonis per baris sesuai kriteria Subbag.~\ref{sec:hyp}.
\textbf{H1} \TBD{tereplikasi / tereplikasi lemah / tidak}: QAT-pt mengubah akurasi \rnOQPTDlt\pp{} (ResNet-18)
dan \mbOQPTDlt\pp{} (MobileNetV2), dengan kenaikan galat relatif \TBD{...}\% dan \TBD{...}\%.
\textbf{H2a} \TBD{...}: PTQ-pt MobileNetV2 \mbOPTDlt\pp; QAT memulihkan \TBD{G}\pp.
\textbf{H2b} \TBD{...}: granularitas per-channel saja memulihkan \TBD{...}\% dari penurunan PTQ-pt-hist.
% Hanya jika H2b lolos: "Dengan demikian, bobot per-channel bawaan x86 menghilangkan sebagian besar mode kegagalan
% yang menjadi motivasi QAT di paper."
\textbf{H3} \TBD{...}: \emph{speedup} QAT-pt \rnOQPTSpA\x{} dan \mbOQPTSpA\x{} (CI 95\% \TBD{...}), dibandingkan
1,13--2,19\x{} di ARM.
\textbf{H4} terpenuhi/tidak: \TBD{...}\% keluaran identik; sisanya disebabkan requantisasi float di fbgemm.
```

---

## 8. Daftar perbaikan berprioritas

| Prio | Tindakan | Temuan | Biaya |
|---|---|---|---|
| 1 | Tambahkan blok H1–H5 dan kriteria pra-registrasi (§7), ganti label (a)–(e) di semua tempat, simpan salinan bertanggal. | N1, §3.1, §3.4 | teks, 0,3 hlm |
| 2 | Perbaiki penjelasan 1 LSB dengan atribusi requant float (R2) dan laporkan kunci `intarith_check.json` yang benar per layer. | C2, K3 | teks |
| 3 | Selaraskan metrik rentang bobot dengan kode: tambah kolom max/min channel, atau pakai "level per channel" (R3). Petakan ulang makro sensitivitas. | C3, K3 | kecil (kode) |
| 4 | Pakai *speedup* QAT-pt untuk H3 di abstrak dan kesimpulan; buat kalimat terakhir abstrak dan l.596–597 bersyarat pada H2b; tulis vonis per hipotesis. | K1, N2, §4 | teks |
| 5 | Hapus sifat "tidak dapat difalsifikasi" pada l.466–468 (R1); tambahkan baris PTQ-pt ke Tabel III. | C1, N4 | teks |
| 6 | Ganti "0,3 pp" dengan uji McNemar (simpan prediksi per citra) atau galat baku binomial; CI *bootstrap* atau 3 ulangan untuk latensi. | §3.2 | kecil (kode) |
| 7 | Perbaiki tafsiran sensitivitas: SQNR kumulatif → pakai SQNR bobot + Spearman (R5); caption "validasi", bukan "uji". | C7, K2 | teks + 1 baris analisis |
| 8 | Pangkas halaman: blok PyTorch Tabel V ke lampiran, gabung Bag. IV dengan IV-A, ringkas qnnpack, Gambar 1(b) ke lampiran. | §4 | teks |
| 9 | Tulis aturan keputusan untuk PTQ-pc vs PTQ-pc-rr (saturasi vs harga 7 bit); sebut aktivasi 7 bit pada QAT-pt sebagai gap H1. | C9, C10 | teks |
| 10 | Ganti l.510–511 dengan R4, atau jalankan dekomposisi bobot-saja/aktivasi-saja. | C6 | teks / kecil |
| 11 | Profil ORT per operator untuk menjelaskan *speedup* (Q/DQ, depthwise, Add). | C5 | kecil |
| 12 | Lengkapi keterbatasan (resolusi, kedalaman ResNet, ORT vs TFLite, ReLU, 7 bit, QAT *fine-tune*, kalibrasi di set uji, memori puncak). Rujuk atau hapus `fig:curves`/`fig:size`. Pakai `\rnQATfqPT` untuk H4. | §5, §4 | teks |
| 13 | Isi Audit AI dari log nyata (minimal satu kasus dengan diagnosis). | §6 | teks |
| 14 | Opsional: MobileNetV2 ReLU6 PTQ-pt; FP32 + 5 epoch → PTQ (kontrol QAT); statistik rentang sebelum dan sesudah BN folding. | C4, C11, C8 | 1–3 run singkat |
