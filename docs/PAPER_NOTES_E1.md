# Catatan Paper E1: Quantization & ONNX

Paper target: Jacob dkk., *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only
Inference*, CVPR 2018 (arXiv 1712.05877).

Sumber bacaan: rendering HTML ar5iv (https://ar5iv.labs.arxiv.org/html/1712.05877) dan halaman abstrak arXiv.
Penomoran bagian, persamaan, tabel, dan gambar mengikuti versi arXiv v1 (penomoran versi prosiding CVPR bisa
berbeda). File PDF tidak diunduh.

**Konvensi penandaan di dokumen ini**
- **[Paper]**: fakta yang dibaca langsung dari paper (angka disalin dari tabel/teks).
- **[Turunan]**: angka yang kami hitung sendiri dari angka paper (misalnya rasio *speedup*). Bukan angka paper.
- **[Umum]**: pengetahuan umum penulis catatan ini (dokumentasi PyTorch/ONNX Runtime/TFLite, literatur lain).
  Harus diverifikasi ke dokumentasi resmi sebelum dikutip di laporan.
- **[tidak terbaca]**: nilai yang hanya ada di plot dan tidak dapat dibaca sebagai angka.

---

## 1. Identitas paper

| Butir | Isi |
|---|---|
| Judul | Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference |
| Penulis | Benoit Jacob, Skirmantas Kligys, Bo Chen, Menglong Zhu, Matthew Tang, Andrew Howard, Hartwig Adam, Dmitry Kalenichenko |
| Afiliasi | Google Inc. (semua penulis) [Paper] |
| Venue | IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) 2018 |
| arXiv | 1712.05877, hanya satu versi (v1), diunggah 15 Desember 2017; 14 halaman, 12 gambar; subjek cs.LG (utama), stat.ML |
| Halaman prosiding | 2704–2713 [Umum, belum diverifikasi dari paper] |
| gemmlowp | https://github.com/google/gemmlowp ; dokumen kuantisasi (footnote 2): https://github.com/google/gemmlowp/blob/fcf32e7a0a4d2af46e63eccf0c8fa4d83d0311c5/doc/quantization.md [Paper] |
| TensorFlow Lite | https://www.tensorflow.org/mobile/tflite (URL lama, sebagaimana ditulis di paper) [Paper] |
| Kode quantized training (TensorFlow) | https://github.com/tensorflow/tensorflow/tree/master/tensorflow/contrib/quantize (`tf.contrib` sudah dihapus di TF 2.x [Umum]) [Paper] |

## 2. Ringkasan dan kontribusi

**Ringkasan.** Paper ini mengusulkan skema kuantisasi afin $r = S(q - Z)$ yang memungkinkan inferensi jaringan
saraf hanya dengan aritmetika integer: bobot dan aktivasi disimpan sebagai integer 8-bit (uint8), bias sebagai
int32, akumulasi perkalian dilakukan di int32, dan penskalaan ulang ke 8-bit memakai pengali *fixed-point*
$M_0$ ditambah *bit shift*. Agar akurasi tidak turun, penulis merancang bersama (*co-design*) prosedur training
yang mensimulasikan kuantisasi pada *forward pass* (node *fake quantization*), termasuk *folding* batch
normalization ke bobot. Skema ini diterapkan pada ResNet dan Inception v3 (ImageNet) sebagai pembanding dengan
literatur, lalu pada MobileNet untuk klasifikasi ImageNet, deteksi objek COCO (SSD), deteksi wajah, dan atribut
wajah. Latensi diukur pada CPU ARM ponsel (Qualcomm Snapdragon 835 dan 821). Hasil utamanya: tradeoff
latensi-akurasi model integer lebih baik daripada model float pada latensi yang sama, bahkan untuk MobileNet yang
memang sudah efisien.

**Kontribusi yang diklaim penulis** (Sec. 1, parafrase dekat) [Paper]:
1. Skema kuantisasi yang mengkuantisasi bobot dan aktivasi menjadi integer 8-bit, dan sebagian kecil parameter
   (vektor bias) menjadi integer 32-bit.
2. Kerangka inferensi terkuantisasi yang dapat berjalan pada perangkat keras integer-only (contoh: Qualcomm
   Hexagon), beserta implementasi efisien pada ARM NEON (Appendix B).
3. Kerangka training terkuantisasi yang dirancang bersama dengan inferensinya untuk meminimalkan kehilangan
   akurasi akibat kuantisasi.
4. Penerapan pada klasifikasi dan deteksi berbasis MobileNet, di-*benchmark* pada CPU ARM populer, yang
   menunjukkan tradeoff latensi-akurasi lebih baik pada ImageNet, COCO, dan tugas lain.

**Kritik terhadap karya sebelumnya** (Sec. 1) [Paper]: (i) metode kompresi sebelumnya diuji pada arsitektur yang
*over-parameterized* (AlexNet, VGG, GoogLeNet), sehingga mudah dikompresi dan hasilnya hanya *proof of concept*;
(ii) jarang ada pengukuran di perangkat nyata untuk membuktikan klaim percepatan; metode *weight-only* lebih
berfokus pada penyimpanan daripada komputasi; (iii) jaringan *bit-shift* memberi sedikit manfaat pada perangkat
keras yang sudah punya instruksi *multiply-add*; (iv) jaringan 1-bit sering menurunkan kinerja secara substansial.

## 3. Skema kuantisasi (Sec. 2)

### 3.1 Pemetaan afin (Sec. 2.1)
- Persamaan (1): $r = S(q - Z)$. [Paper]
  - $r$: nilai real; $q$: nilai terkuantisasi (integer); $S$ (*scale*): bilangan real positif (disimpan sebagai
    float); $Z$ (*zero-point*): integer dengan tipe yang sama dengan $q$, yaitu nilai terkuantisasi yang mewakili
    real 0.
  - Satu pasang $(S, Z)$ dipakai untuk **seluruh** nilai dalam satu array aktivasi dan satu array bobot
    ("a single set of quantization parameters", Sec. 2.1). Ini setara kuantisasi *per-tensor/per-layer*. Istilah
    "per-layer" dan "per-channel" tidak muncul di paper.
- **Mengapa real 0 harus eksak.** Implementasi operator yang efisien sering memerlukan *zero-padding* di tepi
  array; jika 0 tidak eksak, padding menyuntikkan galat sistematis. Karena itu $Z$ harus dipetakan tepat ke 0.
  (Sec. 2.1) [Paper]
- Persamaan (2), bentuk per elemen matriks $\alpha$: $r_\alpha^{(i,j)} = S_\alpha\,(q_\alpha^{(i,j)} - Z_\alpha)$.

### 3.2 Perkalian matriks integer-only (Sec. 2.2)
Untuk $r_3 = r_1 r_2$ dengan matriks $N \times N$:
- Persamaan (3): $S_3(q_3^{(i,k)} - Z_3) = \sum_{j=1}^{N} S_1(q_1^{(i,j)} - Z_1)\,S_2(q_2^{(j,k)} - Z_2)$
- Persamaan (4): $q_3^{(i,k)} = Z_3 + M \sum_{j=1}^{N} (q_1^{(i,j)} - Z_1)(q_2^{(j,k)} - Z_2)$
- Persamaan (5): $M := \dfrac{S_1 S_2}{S_3}$
- Satu-satunya besaran non-integer adalah $M$. Penulis menemukan secara empiris bahwa $M$ selalu berada di
  interval $(0, 1)$, sehingga dapat dinormalisasi:
- Persamaan (6): $M = 2^{-n} M_0$, dengan $M_0 \in [0.5, 1)$ dan $n$ integer non-negatif.
- $M_0$ disimpan sebagai integer *fixed-point*, misalnya int32 terdekat ke $2^{31} M_0$. Karena $M_0 \ge 0.5$,
  representasi ini punya akurasi relatif sedikitnya 30 bit. Perkalian dengan $M$ = perkalian *fixed-point* dengan
  $M_0$ lalu *rounding right shift* sebanyak $n$ bit. int16 disebut sebagai alternatif tergantung perangkat keras.
  [Paper]

### 3.3 Penanganan zero-point secara efisien (Sec. 2.3)
- Persamaan (7): $q_3^{(i,k)} = Z_3 + M\Big(N Z_1 Z_2 - Z_1 a_2^{(k)} - Z_2 \bar{a}_1^{(i)} + \sum_{j=1}^{N} q_1^{(i,j)} q_2^{(j,k)}\Big)$
- Persamaan (8): $a_2^{(k)} := \sum_{j=1}^{N} q_2^{(j,k)}$, $\quad \bar{a}_1^{(i)} := \sum_{j=1}^{N} q_1^{(i,j)}$
- Persamaan (9), inti komputasi: $\sum_{j=1}^{N} q_1^{(i,j)} q_2^{(j,k)}$
- Biaya: setiap $a_2^{(k)}$ atau $\bar{a}_1^{(i)}$ butuh $N$ penjumlahan, total $2N^2$; inti (9) butuh $2N^3$ operasi.
  Sisa komputasi $O(N^2)$ dengan konstanta kecil, sehingga overhead zero-point kecil kecuali untuk $N$ sangat kecil.
  Inti (9) adalah GEMM integer murni tanpa pengurangan per elemen (yang akan memaksa pelebaran ke 16-bit). [Paper]

### 3.4 Implementasi *fused layer* (Sec. 2.4)
- Bobot dan aktivasi bertipe **uint8**; paper menyebut int8 juga bisa dipakai "with suitably modified
  zero-points". Paper tidak memberi alasan lain untuk memilih uint8. [Paper]
- Persamaan (10), akumulasi: $\texttt{int32 += uint8 * uint8}$. Penulis memilih akumulator bertipe *signed*;
  alasannya baru dijelaskan di Appendix B (operand dikonversi ke int8 untuk NEON). [Paper]
- Persamaan (11), bias: $S_{\mathrm{bias}} = S_1 S_2$, $Z_{\mathrm{bias}} = 0$, bias disimpan int32 sehingga bisa
  langsung ditambahkan ke akumulator int32. Alasan memakai 32-bit: bias hanya sebagian kecil parameter, dan galat
  kuantisasi bias cenderung menjadi *offset* sistematis pada banyak keluaran (bertindak seperti bias galat
  keseluruhan). [Paper]
- Alur keluaran: akumulator int32 → kali $M_0$ (*fixed-point*) → *rounding right shift* $n$ bit → *saturating
  cast* ke uint8 $[0, 255]$ → *clamp* tambahan untuk aktivasi yang di-*fuse* (ReLU, ReLU6) → simpan uint8. Fungsi
  matematika lain (tanh, logistic) tidak di-*fuse*. [Paper]
- Paper mencatat bahwa training cenderung belajar memakai seluruh interval uint8 $[0, 255]$, sehingga *clamp*
  aktivasi sering tidak lagi berpengaruh. [Paper]
- **Overflow int32**: paper tidak menganalisis overflow akumulator int32 secara formal. Yang dibahas hanya batas
  hasil kali int8 $< 2^{14}$ di Appendix B (untuk akumulasi lokal int16). [Paper]

### 3.5 Simetri vs asimetri
- Paper **tidak** memakai istilah "symmetric/asymmetric". Skemanya afin umum dengan zero-point bebas, yaitu
  **asimetrik**, per-tensor, uint8. [Paper]
- Satu-satunya batasan mirip simetri: rentang bobot di-"tweak" agar nilai int8 bobot berada di $[-127, 127]$ dan
  tidak pernah $-128$ (Sec. 3.1). Alasannya optimasi NEON (Appendix B): hasil kali dua int8 tidak pernah
  $(-128)\times(-128)$, sehingga nilai absolutnya $< 2^{14}$ dan dua hasil kali bisa dijumlahkan dulu di akumulator
  int16 sebelum masuk int32 (instruksi SMULL/SMLAL/SADALP). [Paper]

### 3.6 Appendix A dan B (ringkas)
- **Addition** (Appendix A): input harus di-*rescale* ke skala bersama sebelum penjumlahan integer, lalu hasilnya
  di-*rescale* ke skala keluaran; karena itu layer Addition lebih mahal pada inferensi terkuantisasi. [Paper]
- **Concatenation** (Appendix A): semua input dan output wajib berbagi parameter kuantisasi yang sama, sehingga
  concat bersifat *lossless* dan tanpa aritmetika. [Paper]
- **Fungsi matematika** (tanh, logistic, softmax): diimplementasikan dengan aritmetika *fixed-point* murni; detail
  aproksimasi merujuk ke kode gemmlowp. [Paper]
- **Appendix B (ARM NEON)**: perkalian *fixed-point* harus memakai instruksi yang membulatkan dengan benar,
  `SQRDMULH` (bukan `SQDMULH`); *right shift* memakai `RSHL`, yang memutus seri (*ties*) ke atas, bukan menjauhi
  nol, sehingga perlu koreksi kecil agar *round-to-nearest* benar. Akumulasi int8 memakai `SMULL`, `SMLAL`,
  `SADALP`. [Paper]

## 4. Training dengan *simulated quantization* (Sec. 3)

### 4.1 Motivasi: mengapa tidak cukup kuantisasi pasca-training
Sec. 3 menyebut pendekatan umum: latih model float, lalu kuantisasi bobotnya (sering dengan kuantisasi ulang dan
*fine-tuning*). Pendekatan ini disebut bekerja baik untuk model besar, tetapi "leads to significant accuracy drops
for small models" (Sec. 3). Dua mode kegagalan yang disebut [Paper]:
1. Perbedaan rentang bobot yang besar (lebih dari 100×) antar-*output channel* dalam satu layer. Skema mewajibkan
   semua channel satu layer dikuantisasi dengan resolusi yang sama, sehingga channel dengan rentang kecil kehilangan
   presisi.
2. Bobot *outlier* yang membuat presisi bobot lain menurun.

**Penting:** paper **tidak** melaporkan eksperimen kuantitatif PTQ vs QAT. Argumen di atas hanya kualitatif.

### 4.2 Algoritma 1 (Sec. 3.1) [Paper]
1. Buat *training graph* float.
2. Sisipkan operasi *fake quantization* di tempat tensor akan diturunkan presisinya saat inferensi.
3. Latih dalam mode kuantisasi tersimulasi sampai konvergen.
4. Buat dan optimalkan *inference graph* untuk inferensi bit rendah.
5. Jalankan inferensi dengan graph terkuantisasi.

### 4.3 Fungsi *fake quantization* (Persamaan 12)
Untuk rentang $[a, b]$ dan jumlah level $n$ [Paper]:
- $\mathrm{clamp}(r; a, b) := \min(\max(r, a), b)$ (paper menulis $x$ di dalam min/max, tampaknya salah ketik untuk $r$)
- $s(a, b, n) := \dfrac{b - a}{n - 1}$
- $q(r; a, b, n) := \Big\lfloor \dfrac{\mathrm{clamp}(r; a, b) - a}{s(a, b, n)} \Big\rceil \, s(a, b, n) + a$, dengan
  $\lfloor\cdot\rceil$ pembulatan ke integer terdekat.
- $n$ tetap untuk semua layer: $n = 2^8 = 256$ untuk 8-bit; $n = 2^7$ untuk eksperimen 7-bit Inception v3.
- Batas $[a, b]$ di-*nudge* agar 0.0 dapat direpresentasikan eksak sebagai integer $z(a, b, n)$. Persamaan (13):
  $S = s(a, b, n)$, $Z = z(a, b, n)$. Rumus $z$ tidak dituliskan eksplisit di paper. [Paper]
- Bias **tidak** dikuantisasi saat training karena saat inferensi direpresentasikan sebagai int32; parameternya
  diturunkan dari parameter bobot dan aktivasi. [Paper]
- Bobot dan bias tetap disimpan dalam float; *backpropagation* berjalan "as usual". [Paper]

### 4.4 Gradien melalui pembulatan
Paper **tidak menyebut** *straight-through estimator* (STE) secara eksplisit dan tidak menjelaskan bagaimana
gradien melewati operasi pembulatan. [Paper] Implementasi `tf.contrib.quantize` dan `torch.ao.quantization`
memperlakukan pembulatan sebagai identitas di dalam $[a, b]$ dan gradien nol di luarnya (STE dengan *clipping*;
Bengio dkk., 2013). [Umum]

### 4.5 Rentang bobot vs aktivasi (Sec. 3.1) [Paper]
- **Bobot**: $a := \min w$, $b := \max w$, lalu disesuaikan agar int8 berada di $[-127, 127]$ (lihat 3.5).
- **Aktivasi**: rentang dikumpulkan selama training dan diagregasi dengan *exponential moving average* (EMA) dengan
  "smoothing parameter being close to 1" sehingga rentang dihaluskan selama ribuan step. Nilai pasti parameter EMA
  **tidak dilaporkan**.
- **Penundaan kuantisasi aktivasi**: kuantisasi aktivasi dimatikan di awal training "for 50 thousand to 2 million
  steps" agar jaringan mencapai keadaan lebih stabil. Delay yang dilaporkan per eksperimen: ResNet 500.000 step,
  COCO 500.000 step, deteksi wajah 500.000 step (Appendix D). Inception v3 dan atribut wajah: **tidak dilaporkan**.
- Paper tidak menyebut apakah rentang aktivasi tetap dikumpulkan selama masa delay.

### 4.6 Penempatan *fake-quant* dalam graph (Sec. 3.1) [Paper]
- Bobot dikuantisasi **sebelum** dikonvolusikan dengan input; jika ada batch norm, setelah di-*fold* (lihat 4.7).
- Aktivasi dikuantisasi di titik yang sama dengan saat inferensi: setelah fungsi aktivasi yang diterapkan pada
  keluaran conv/FC (atau setelah penambahan bias jika tidak ada aktivasi), dan setelah *bypass connection* yang
  menjumlahkan atau meng-*concat* keluaran beberapa layer (seperti pada ResNet).
- Figure 1.1(b) dan Figure C.1–C.8 (Appendix C) menggambarkan graph-graph ini.

### 4.7 *Batch-norm folding* (Sec. 3.2, Persamaan 14)
- Persamaan (14): $w_{\mathrm{fold}} := \dfrac{\gamma\, w}{\sqrt{\mathrm{EMA}(\sigma_B^2) + \varepsilon}}$, dengan $\gamma$
  parameter skala BN, $\mathrm{EMA}(\sigma_B^2)$ estimasi *moving average* varians hasil konvolusi pada batch, dan
  $\varepsilon$ konstanta kecil untuk stabilitas numerik. [Paper]
- Saat inferensi, BN di-*fold* ke bobot dan bias, sehingga training harus mensimulasikan graph yang sudah di-*fold*:
  bobot dikuantisasi **setelah** diskalakan dengan parameter BN. [Paper]
- Isi Appendix C [Paper]:
  - C.1–C.4: graph sederhana dan graph dengan *bypass* (asli dan terkuantisasi).
  - C.5: graph training dengan BN memakai momen batch dan *moving average* $\mu,\sigma$, keluaran $\gamma(x-\mu)/\sigma + \beta$.
  - C.6: graph inferensi dengan bobot $w\gamma/\sigma$ dan bias $\beta - \gamma\mu/\sigma$.
  - C.7: graph training setelah *folding*.
  - C.8: graph training setelah *folding* dengan kuantisasi bobot dan kuantisasi aktivasi setelah ReLU6.
- **Tidak dibahas di paper**: bagaimana menangani perbedaan statistik batch vs *moving average* selama training,
  faktor koreksi, atau pembekuan statistik BN setelah sejumlah step. [Paper: tidak ada] Teknik ini (koreksi
  $\sigma_B/\sigma$, *freeze BN stats*, *freeze observer*) dijelaskan di Krishnamoorthi (2018) dan diimplementasikan
  di PyTorch (`freeze_bn_stats`, `disable_observer`). [Umum]

## 5. Eksperimen (Sec. 4)

Pustaka inferensi yang dipakai untuk pengukuran latensi: **gemmlowp** untuk 8-bit dan **Eigen** untuk float 32-bit
(Sec. 4). [Paper] Tidak ada pengukuran latensi untuk ResNet maupun Inception v3; latensi hanya dilaporkan untuk
model berbasis MobileNet.

### 5.1 ResNet pada ImageNet (Sec. 4.1.1)

**Table 4.1** (disalin) [Paper]. Caption: "ResNet on ImageNet: Floating-point vs quantized network accuracy for
various network depths."

| ResNet depth | 50 | 100 | 150 |
|---|---|---|---|
| Floating-point accuracy | 76.4% | 78.0% | 78.8% |
| Integer-quantized accuracy | 74.9% | 76.6% | 76.7% |

Selisih [Turunan]: 1,5 pp (50), 1,4 pp (100), 2,1 pp (150). Teks paper: "within 2% of their floating-point
counterparts". Catatan: ResNet-150 sebenarnya turun 2,1 pp, sedikit di atas 2 pp jika diartikan absolut; jika
diartikan relatif (2,1/78,8 = 2,7%) juga di atas 2%. Inkonsistensi kecil ini milik paper. Tabel hanya menulis
"accuracy", tidak eksplisit "top-1" (kemungkinan besar top-1 [Umum]).

**Table 4.2** (disalin) [Paper]. Caption diawali "ResNet on ImageNet: Accuracy under various quantization
schemes, including binary weight networks"; sisa caption menjabarkan singkatan BWN, TWN, INQ, FGQ beserta sitasinya
(susunan kata persisnya tidak kami salin).

| Scheme | BWN | TWN | INQ | FGQ | Ours |
|---|---|---|---|---|---|
| Weight bits | 1 | 2 | 5 | 2 | 8 |
| Activation bits | float32 | float32 | float32 | 8 | 8 |
| Accuracy | 68.7% | 72.5% | 74.8% | 70.8% | 74.9% |

Nilai "Ours" (74,9%) sama dengan ResNet-50 di Table 4.1; kedalaman ResNet untuk kolom lain tidak dinyatakan
eksplisit di caption. Teks: metode ini mengungguli FGQ; INQ mencapai akurasi serupa, tetapi metode ini juga
memberi peningkatan *run-time*. Angka metode lain diambil dari paper masing-masing (bukan dilatih ulang dengan
setup yang sama) [interpretasi kami; paper tidak menyatakan sebaliknya].

**Setup ResNet (Appendix D.1)** [Paper]

| Hyperparameter | Nilai |
|---|---|
| Dataset | ImageNet (ILSVRC) |
| Preprocessing | resize sisi terpendek ke 256, *center crop* 224×224, kurangi rata-rata per channel |
| Optimizer | momentum, 0,9 |
| Batch size | 32 (per worker atau global: **tidak jelas**) |
| Learning rate | awal $10^{-5}$, *staircase decay* ×0,1 setiap 30 epoch |
| Delay kuantisasi | 500.000 step |
| Worker | 50 worker asinkron |
| Lama training | sampai akurasi validasi *plateau*, biasanya sekitar 100 epoch |

**Tidak dilaporkan** untuk ResNet: weight decay; apakah dilatih dari nol atau di-*fine-tune* dari checkpoint float
(LR awal $10^{-5}$ yang sangat kecil mengisyaratkan *fine-tuning*, tetapi ini interpretasi kami); varian ResNet
(v1/v2); augmentasi selain crop; jumlah run/seed; perangkat keras training (GPU/CPU); latensi inferensi; protokol
training model float pembanding.

### 5.2 Inception v3 pada ImageNet: ReLU vs ReLU6 dan bit depth (Sec. 4.1.2)

**Table 4.3** (disalin) [Paper]. Caption: "Inception v3 on ImageNet: Accuracy and recall 5 comparison of floating
point and quantized models."

| Act. type | accuracy mean | accuracy std. dev. | recall 5 mean | recall 5 std. dev. |
|---|---|---|---|---|
| ReLU6 floats | 78.4% | 0.1% | 94.1% | 0.1% |
| ReLU6 8 bits | 75.4% | 0.1% | 92.5% | 0.1% |
| ReLU6 7 bits | 75.0% | 0.3% | 92.4% | 0.2% |
| ReLU floats | 78.3% | 0.1% | 94.2% | 0.1% |
| ReLU 8 bits | 74.2% | 0.2% | 92.2% | 0.1% |
| ReLU 7 bits | 73.7% | 0.3% | 92.0% | 0.1% |

Selisih top-1 terhadap float [Turunan]: ReLU6 8-bit −3,0 pp, 7-bit −3,4 pp; ReLU 8-bit −4,1 pp, 7-bit −4,6 pp.
Alasan dari paper: "ReLU6 introduces the interval [0,6] as a natural range for activations", dan nilai dalam
rentang tetap lebih mudah dikuantisasi dengan presisi tinggi. [Paper]

**Setup Inception v3 (Appendix D.2)** [Paper]: ImageNet 2012 pada 299×299; augmentasi *random crop*, *horizontal
flip*, distorsi warna; optimizer RMSProp (momentum 0,9, decay 0,9, epsilon 1,0); LR awal 0,045 dengan *exponential
stepwise decay* ×0,94 setiap 2 epoch; batch 32; 50 worker terdistribusi asinkron; sekitar 10 juta step; parameter
dirata-rata EMA dengan decay 0,9999.
**Tidak dilaporkan**: delay kuantisasi, jumlah run untuk standar deviasi, weight decay, inisialisasi (dari nol atau
dari float), perangkat keras.

### 5.3 MobileNet: klasifikasi ImageNet, latensi vs akurasi (Sec. 4.2.1)

Hardware [Paper]: Snapdragon 835 LITTLE core (*power-efficient*, di Google Pixel 2), Snapdragon 835 big core
(*high-performance*, Pixel 2), Snapdragon 821 big core (Pixel 1). Model float dan integer di-*sweep* pada
beberapa *depth multiplier* (DM) dan resolusi input, tetapi **nilai DM dan resolusi spesifik tidak dicantumkan**
di teks maupun caption.

| Figure | Isi | Hardware | Nilai numerik |
|---|---|---|---|
| Figure 1.1 | (a) inferensi integer-only satu layer conv: input/output uint8, akumulator int32, bias int32; (b) training dengan kuantisasi tersimulasi dalam float32 dengan node kuantisasi bobot dan aktivasi; (c) tradeoff latensi vs akurasi top-1 ImageNet, MobileNet integer vs float | (c): Snapdragon 835 LITTLE | [tidak terbaca] (plot) |
| Figure 4.1 | Klasifikasi ImageNet: latensi vs akurasi, MobileNet float vs integer-only | Snapdragon 835 big | [tidak terbaca] (plot) |
| Figure 4.2 | Sama seperti 4.1 | Snapdragon 821 (big) | [tidak terbaca] (plot) |
| Figure 4.3 | Klasifikasi atribut wajah: latensi vs *average precision* | Snapdragon 821 | [tidak terbaca] (plot) |

Klaim teks [Paper]: pada Snapdragon 835 LITTLE, pada latensi 33 ms (*real-time* 30 fps), selisih akurasi antara
model integer dan float sekitar 10% ("The accuracy gap is quite substantial"). Pada Snapdragon 821 pengurangan
latensi kurang terlihat karena "Floating-point computation is better optimized in the Snapdragon 821".
Jumlah *thread* untuk eksperimen klasifikasi: **tidak dinyatakan**.
**Protokol training MobileNet-ImageNet: tidak dilaporkan** (Appendix D tidak memuatnya).

### 5.4 Deteksi objek COCO, MobileNet-SSD (Sec. 4.2.2)

Setup [Paper]: konvolusi prediksi SSD biasa diganti *separable convolution*; input 320×320; DM 100% dan 50%;
kuantisasi ditunda 500.000 step; latensi diukur *single thread* pada Snapdragon 835 big dan LITTLE.

**Table 4.4** (disalin) [Paper]. Caption: "Object detection speed and accuracy on COCO dataset of floating point
and integer-only quantized models. Latency (ms) is measured on Qualcomm Snapdragon 835 big and LITTLE cores."

| DM | Type | mAP | LITTLE (ms) | big (ms) |
|---|---|---|---|---|
| 100% | floats | 22.1 | 778 | 370 |
|  | 8 bits | 21.7 | 687 | 272 |
| 50% | floats | 16.7 | 270 | 121 |
|  | 8 bits | 16.6 | 146 | 61 |

(Sel DM kosong pada baris "8 bits" sesuai sumber; artinya DM sama dengan baris di atasnya.)

Teks: "up to a 50% reduction in running time, with a minimal loss in accuracy (−1.8% relative)". [Paper]
[Turunan]: penurunan mAP relatif 1,8% (100%) dan 0,6% (50%); pengurangan latensi big 26,5% (100%) dan 49,6% (50%),
LITTLE 11,7% (100%) dan 45,9% (50%); *speedup* big 1,36× dan 1,98×, LITTLE 1,13× dan 1,85×.

**Setup COCO (Appendix D.3)** [Paper]: training *random crop* lalu resize ke 320×320, evaluasi resize langsung;
input dinormalisasi ke $[-1, 1]$; RMSprop; batch 32; LR awal $4\times10^{-3}$, *staircase decay* ×0,1 setiap
100 epoch; delay kuantisasi 500.000 step; 20 worker asinkron; berhenti saat *plateau*, sekitar 6 juta step;
metrik COCO AP pada IoU .50:.05:.95.
**Tidak dilaporkan**: parameter RMSprop, weight decay, inisialisasi/pretraining backbone, *anchor*/konfigurasi SSD
lengkap, jumlah run.

### 5.5 Deteksi wajah (Sec. 4.2.3)

Setup [Paper]: MobileNet-SSD untuk wajah, input 320×320, DM 100%, 50%, 25%.

**Table 4.5** (disalin) [Paper]. Caption: "Face detection accuracy of floating point and integer-only quantized
models." Caption melanjutkan bahwa *precision/recall* dirata-rata pada ambang IoU 0,5 sampai 0,95.

| DM | type | Precision | Recall |
|---|---|---|---|
| 100% | floats | 68% | 76% |
|  | 8 bits | 66% | 75% |
| 50% | floats | 65% | 70% |
|  | 8 bits | 62% | 70% |
| 25% | floats | 56% | 64% |
|  | 8 bits | 54% | 63% |

**Table 4.6** (disalin) [Paper]. Caption: "Face detection: latency of floating point and quantized models on
Qualcomm Snapdragon 835 cores." Satuan tidak ditulis di caption; konsisten dengan milidetik (teks menghitung
"1K/28 ≈ 36 fps"). "–" = tidak ada nilai (model float hanya diukur 1 core).

| DM | type | LITTLE 1 core | LITTLE 2 cores | LITTLE 4 cores | big 1 core | big 2 cores | big 4 cores |
|---|---|---|---|---|---|---|---|
| 100% | floats | 711 | – | – | 337 | – | – |
|  | 8 bits | 372 | 238 | 167 | 154 | 100 | 69 |
| 50% | floats | 233 | – | – | 106 | – | – |
|  | 8 bits | 134 | 96 | 74 | 56 | 40 | 30 |
| 25% | floats | 100 | – | – | 44 | – | – |
|  | 8 bits | 67 | 52 | 43 | 28 | 22 | 18 |

Klaim teks [Paper]: "close to a 2× latency reduction" dengan penurunan *average precision* sekitar 2%; model 25%
terkuantisasi berjalan sekitar 36 fps pada satu big core (float sekitar 23 fps); *speedup* 4 core 1,5×–2,2×,
lebih besar untuk model lebih besar.
[Turunan] *speedup* 1 core float→8-bit: LITTLE 1,91× / 1,74× / 1,49×, big 2,19× / 1,89× / 1,57× (DM 100/50/25%).

**Setup (Appendix D.4)** [Paper]: crop acak rasio 1:1, resize 320×320, *horizontal flip* 50%, RGB ke $[-1, 1]$;
RMSprop; batch 32; LR awal $4\times10^{-3}$ decay ×0,1 setiap 100 epoch; delay kuantisasi 500.000 step;
20 worker asinkron; sekitar 3 juta step. **Tidak dilaporkan**: dataset wajah (nama/ukuran), weight decay,
inisialisasi.

### 5.6 Atribut wajah dan ablation bit depth (Sec. 4.2.4)

Setup [Paper]: MobileNet, input 128×128; Figure 4.3 (Snapdragon 821) tanpa angka di teks.

**Table 4.7** (disalin) [Paper]. Caption: "Face attributes: relative average category precision of
integer-quantized MobileNets (varying weight and activation bit depths) compared with floating point."
Baris = bit bobot, kolom = bit aktivasi.

| wt. \ act. | 8 | 7 | 6 | 5 | 4 |
|---|---|---|---|---|---|
| 8 | -0.9% | -0.3% | -0.4% | -1.3% | -3.5% |
| 7 | -1.3% | -0.5% | -1.2% | -1.0% | -2.6% |
| 6 | -1.1% | -1.2% | -1.6% | -1.6% | -3.1% |
| 5 | -3.1% | -3.7% | -3.4% | -3.4% | -4.8% |
| 4 | -11.4% | -13.6% | -10.8% | -13.1% | -14.0% |

**Table 4.8** (disalin) [Paper]. Caption: "Face attributes: Age precision at difference of 5 years for quantized
model (varying weight and activation bit depths) compared with floating point."

| wt. \ act. | 8 | 7 | 6 | 5 | 4 |
|---|---|---|---|---|---|
| 8 | -1.3% | -1.6% | -3.2% | -6.0% | -9.8% |
| 7 | -1.8% | -1.2% | -4.6% | -7.0% | -9.9% |
| 6 | -2.1% | -4.9% | -2.6% | -7.3% | -9.6% |
| 5 | -3.1% | -6.1% | -7.8% | -4.4% | -10.0% |
| 4 | -10.6% | -20.8% | -17.9% | -19.0% | -19.5% |

Kesimpulan paper [Paper]: "weights are more sensitive to reduced quantization bit depth than activations"; model
8-bit dan 7-bit setara dengan float; untuk total bit yang sama, lebih baik bit bobot dan aktivasi dibuat sama.

**Setup (Appendix D.4)** [Paper]: preprocessing sama dengan deteksi wajah tetapi resize 128×128; Adagrad; batch 32;
LR konstan 0,1 (mengikuti protokol MobileNets); 12 worker asinkron; 20 juta step.
**Tidak dilaporkan**: delay kuantisasi, dataset, definisi kategori atribut secara lengkap, weight decay.

### 5.7 Rangkuman yang tidak dilaporkan di seluruh paper
- Weight decay (semua eksperimen).
- Apakah model dilatih dari nol atau di-*fine-tune* dari checkpoint float (semua eksperimen).
- Jumlah run/seed (kecuali Inception v3 memberi std. dev. tanpa jumlah run).
- Perangkat keras training.
- Nilai pasti *smoothing parameter* EMA aktivasi ("close to 1").
- Penanganan statistik BN selama QAT (batch vs *moving*, *freeze*).
- Protokol training MobileNet-ImageNet (Figure 1.1c, 4.1, 4.2) serta nilai DM/resolusi yang di-*sweep*.
- Jumlah *thread* untuk klasifikasi MobileNet (COCO dinyatakan *single thread*).
- Eksperimen kuantisasi pasca-training (PTQ) sebagai pembanding.
- Latensi ResNet/Inception, ukuran model (MB), dan konsumsi energi.

## 6. Klaim kunci dan pemetaannya ke eksperimen kita

Setup kita: ResNet-18 atau MobileNetV2, CIFAR-10 32×32, training di RTX 3060 Laptop, inferensi INT8 di CPU x86 lewat
ONNX Runtime, PyTorch 2.6.

| Klaim | Lokasi di paper | Status di paper | Target pembanding realistis untuk replikasi skala kecil |
|---|---|---|---|
| (a) INT8 QAT hanya kehilangan sedikit akurasi dibanding float | Table 4.1 (ResNet: turun 1,4–2,1 pp; teks "within 2%"), Table 4.3 (Inception v3 ReLU6 8-bit: −3,0 pp), Table 4.4 (COCO mAP relatif −1,8%), Table 4.5, Table 4.7 (−0,9% relatif pada 8/8) | Didukung data | QAT INT8 dalam ≤ 2 pp dari FP32 pada akurasi uji CIFAR-10. Pada CIFAR-10 (10 kelas, akurasi tinggi) selisihnya diharapkan lebih kecil daripada ImageNet [Umum, perkiraan], jadi ambang 2 pp adalah batas atas yang wajar, bukan target pasti. |
| (b) QAT lebih baik daripada PTQ, terutama untuk model kecil | Sec. 3 (teks kualitatif: PTQ "leads to significant accuracy drops for small models"; dua mode kegagalan) | **Tidak ada eksperimen PTQ di paper.** Table 4.2 membandingkan dengan BWN/TWN/INQ/FGQ, bukan PTQ 8-bit | Jangan mengutip angka paper untuk klaim ini. Uji sebagai hipotesis: selisih (QAT − PTQ) seharusnya lebih besar pada MobileNetV2 (depthwise, rentang bobot antar-channel lebar) daripada ResNet-18, terutama jika PTQ memakai bobot per-tensor. Dengan bobot per-channel (default fbgemm/x86) mode kegagalan #1 sebagian besar hilang [Umum], sehingga celah PTQ–QAT mungkin kecil. |
| (c) Inferensi integer-only lebih cepat di CPU | Table 4.4 (COCO: 1,13×–1,98×), Table 4.6 (deteksi wajah 1 core: 1,49×–2,19×), Figure 1.1c/4.1/4.2 (plot), teks Sec. 4.2.1 | Didukung data, **hanya CPU ARM** (Snapdragon 835/821), gemmlowp vs Eigen | Target: *speedup* INT8/FP32 sekitar 1,1×–2× di CPU x86 ONNX Runtime, batch 1, jumlah thread dikunci. Perlu dicatat bahwa paper juga menunjukkan *speedup* bergantung pada seberapa teroptimasi jalur float (Snapdragon 821). Di GPU tanpa TensorRT, *speedup* tidak diharapkan [Umum]. |
| (d) ReLU6 lebih ramah kuantisasi daripada ReLU | Table 4.3, Sec. 4.1.2 | Didukung data (selisih 8-bit: ReLU6 −3,0 pp vs ReLU −4,1 pp; selisih antar-aktivasi pada model float hanya 0,1 pp) | Opsional: MobileNetV2 sudah memakai ReLU6; ResNet-18 memakai ReLU. Bisa diuji dengan mengganti ReLU→ReLU6 pada ResNet-18 dan membandingkan penurunan PTQ. Harapan: perbedaan kecil; tidak wajib ada efek. |
| (e) Aritmetika integer-only setara dengan perhitungan float yang di-*dequantize* | Sec. 2.2–2.4 (derivasi Pers. 3–11), Sec. 3 (training mensimulasikan inferensi) | **Klaim desain/derivasi matematis; tidak ada eksperimen numerik** yang membandingkan keluaran integer vs *fake-quant* float | Uji kecil: bandingkan logits/akurasi model *fake-quant* PyTorch dengan model INT8 hasil konversi (PyTorch `convert`) dan ONNX Runtime QDQ. Target: akurasi hampir sama (selisih ≤ ~0,1–0,3 pp) dan selisih logits kecil; perbedaan berasal dari pembulatan pengali $M_0$, mode pembulatan, dan *reduce_range* [Umum]. |
| (f) Bobot lebih sensitif terhadap bit depth daripada aktivasi | Table 4.7, 4.8, Sec. 4.2.4 | Didukung data (atribut wajah) | Relevan untuk diagnosis layer sensitif: lakukan analisis sensitivitas per layer (kuantisasi satu layer saja, atau biarkan satu layer FP32) dan bandingkan efek kuantisasi bobot vs aktivasi. |

**Target paper yang disarankan untuk disebut di laporan** ("exact table/figure targeted"):
- **Akurasi**: Table 4.1 (ResNet-50 ImageNet: 76,4% float → 74,9% INT8), karena ResNet-18 adalah kerabat terdekat.
  Pendukung: Table 4.3 (ReLU vs ReLU6).
- **Latensi**: Table 4.4 dan Table 4.6 (rasio latensi float/INT8 pada CPU, *single thread*), bukan angka absolut ms.
- Hardware paper: Qualcomm Snapdragon 835 (big dan LITTLE), Snapdragon 821; inferensi gemmlowp (8-bit) vs Eigen
  (float). Dataset: ImageNet 224×224 (ResNet), 299×299 (Inception v3), COCO 320×320. Hyperparameter: lihat 5.1–5.6.

## 7. Analisis gap awal: paper vs implementasi modern

| Aspek | Paper (2017) [Paper] | Implementasi kita / modern [Umum, verifikasi ke dokumentasi] | Dampak yang diperkirakan |
|---|---|---|---|
| Granularitas bobot | satu $(S,Z)$ per array bobot (per-tensor) | PyTorch backend `fbgemm`/`x86`: bobot `qint8` **simetris per-channel** secara default (`per_channel_symmetric`); ORT `quantize_static(per_channel=True)` juga tersedia | Per-channel mengatasi mode kegagalan #1 di Sec. 3 (rentang >100× antar-channel), sehingga PTQ modern bisa jauh lebih baik daripada PTQ yang dibayangkan paper. Celah PTQ–QAT bisa lebih kecil daripada yang diisyaratkan paper. |
| Tipe dan simetri | bobot dan aktivasi uint8 asimetrik; bobot dibatasi ke int8 $[-127,127]$ | PyTorch: aktivasi `quint8` asimetrik, bobot `qint8` simetris; ORT di x86 merekomendasikan U8S8 (aktivasi uint8, bobot int8); TFLite modern (spesifikasi 2019+) memakai int8 dengan bobot simetris per-channel | Skema berbeda, tetapi prinsip $r = S(q - Z)$, akumulasi int32, dan bias int32 dengan $S_1S_2$ tetap sama. |
| *Reduce range* | tidak ada | fbgemm memakai `reduce_range=True` (aktivasi efektif 7-bit) untuk menghindari *saturation* pada instruksi AVX2 `VPMADDUBSW` (akumulasi int16); ORT punya opsi `reduce_range` | Analog dengan trik $[-127,127]$ di Appendix B: keduanya menyesuaikan rentang demi instruksi SIMD. Bisa menurunkan akurasi sedikit. |
| Perangkat keras inferensi | CPU ARM (NEON), Snapdragon 835/821, gemmlowp vs Eigen | CPU x86 laptop (AVX2/AVX-512, mungkin VNNI); ONNX Runtime MLAS; FP32 ORT sudah sangat teroptimasi | Mirip kasus Snapdragon 821 di paper: jika jalur float sudah teroptimasi, *speedup* INT8 lebih kecil. Ada/tidaknya VNNI sangat memengaruhi *speedup* [Umum]. |
| Runtime/format | TensorFlow (`contrib/quantize`) + TFLite | PyTorch `torch.ao.quantization` (FX/eager) → ekspor ONNX format QDQ (QuantizeLinear/DequantizeLinear) → ORT melakukan *fusion* ke QLinearConv/QLinearMatMul atau ConvInteger | Ekspor ONNX dari model PyTorch yang sudah terkuantisasi bisa rapuh; jalur alternatif: ekspor FP32 lalu PTQ dengan `onnxruntime.quantization`. QAT tetap perlu ekspor dengan node *fake-quant* menjadi QDQ. |
| BN folding saat QAT | Pers. 14, tanpa detail statistik batch vs *moving* | PyTorch QAT: modul `ConvBnReLU2d` dengan koreksi skala dan opsi `freeze_bn_stats`, `disable_observer` (mengikuti Krishnamoorthi 2018) | Kita mengikuti praktik yang lebih lengkap daripada paper; perlu dicatat sebagai perbedaan metodologi. |
| Kalibrasi aktivasi | EMA min/max selama training; PTQ tidak dijelaskan | PTQ: observer MinMax/Histogram (PyTorch) atau MinMax/Entropy/Percentile (ORT) pada beberapa batch kalibrasi | Pilihan metode kalibrasi memengaruhi akurasi PTQ; paper tidak memberi pedoman. |
| Dataset dan resolusi | ImageNet 224/299, COCO 320, wajah 320/128 | CIFAR-10 32×32 (50k train / 10k test) | Peta fitur sangat kecil: GEMM kecil, overhead *quantize/dequantize* dan zero-point relatif besar (Sec. 2.3 menyebut overhead hanya kecil "for all but very small N"). *Speedup* bisa lebih kecil, bahkan < 1×, pada model kecil batch 1 [Umum]. |
| Skala training | 20–50 worker asinkron, jutaan step, batch 32 | 1 GPU laptop, puluhan epoch; QAT kemungkinan *fine-tuning* singkat dari checkpoint FP32 | Delay kuantisasi paper (500k step) tidak bisa ditiru secara harfiah; padanannya: mulai QAT dari model FP32 terlatih, atau aktifkan *fake-quant* aktivasi setelah beberapa epoch. |
| Model | ResNet-50/100/150, Inception v3, MobileNet v1 | ResNet-18 (versi CIFAR) atau MobileNetV2 (*inverted residual*, depthwise, ReLU6, *linear bottleneck*) | MobileNetV2 memiliki penjumlahan residual (Addition, Appendix A: mahal) dan depthwise conv yang dikenal sensitif terhadap kuantisasi per-tensor [Umum]. |
| GPU | tidak dibahas | RTX 3060: kuantisasi INT8 PyTorch eager tidak berjalan di CUDA; ORT CUDA EP tidak menjamin kernel INT8 cepat; perlu TensorRT EP [Umum] | Sesuai *friction point* di brief: benchmark INT8 dilakukan di CPU. |

## 8. Panduan membaca untuk mahasiswa

### 8.1 Urutan baca yang disarankan
1. Abstrak dan Sec. 1 (motivasi dan kontribusi), lalu Figure 1.1 (tiga panel memberi gambaran utuh).
2. Sec. 2.1–2.2: Persamaan (1)–(6). Coba turunkan sendiri (4) dari (3).
3. Sec. 2.3–2.4: Persamaan (7)–(11), cara zero-point dan bias ditangani.
4. Sec. 3 dan 3.1: Algoritma 1, Persamaan (12)–(13), aturan rentang bobot/aktivasi dan delay.
5. Sec. 3.2 dan Appendix C (Figure C.5–C.8): *batch-norm folding*.
6. Sec. 4.1 (Table 4.1–4.3), lalu Sec. 4.2 (Figure 4.1–4.3, Table 4.4–4.8).
7. Appendix D (hyperparameter) untuk menyusun bagian "setup paper" di laporan.
8. Appendix A dan B bila ingin memahami operasi Addition/Concat dan detail SIMD.

### 8.2 Sepuluh pertanyaan pemahaman
1. **Apa arti $S$ dan $Z$ pada $r = S(q - Z)$?** $S$ adalah skala real positif; $Z$ adalah integer yang mewakili
   real 0. (Sec. 2.1, Pers. 1)
2. **Mengapa real 0 harus terwakili eksak?** Karena *zero-padding* dipakai luas; jika 0 tidak eksak, padding
   menghasilkan galat sistematis. (Sec. 2.1)
3. **Bagaimana pengali real $M$ dihitung tanpa float?** $M = S_1S_2/S_3$ diperkirakan offline, ditulis sebagai
   $2^{-n}M_0$ dengan $M_0 \in [0.5, 1)$ disimpan sebagai int32 *fixed-point*; inferensi memakai perkalian
   *fixed-point* + *rounding right shift*. (Sec. 2.2, Pers. 5–6)
4. **Mengapa zero-point tidak membuat GEMM jadi mahal?** Dengan ekspansi Pers. (7), suku zero-point hanya butuh
   jumlah baris/kolom ($O(N^2)$), sedangkan inti tetap GEMM integer $O(N^3)$. (Sec. 2.3)
5. **Bagaimana bias dikuantisasi dan mengapa 32-bit?** int32, $S_{\text{bias}} = S_1S_2$, $Z_{\text{bias}} = 0$,
   agar bisa langsung ditambahkan ke akumulator; galat bias akan menjadi *offset* sistematis. (Sec. 2.4, Pers. 11)
6. **Apa yang dilakukan node *fake-quant*?** *Clamp* ke $[a,b]$, bulatkan ke salah satu $n$ level, lalu kembalikan
   ke float, sehingga *forward pass* merasakan galat kuantisasi sementara bobot tetap float. (Sec. 3, Pers. 12)
7. **Bagaimana rentang bobot dan aktivasi ditentukan?** Bobot: min/max langsung (lalu disesuaikan ke $[-127,127]$);
   aktivasi: EMA dari min/max selama training, dengan kuantisasi aktivasi ditunda di awal. (Sec. 3.1)
8. **Mengapa BN harus di-*fold* sebelum kuantisasi bobot?** Saat inferensi BN digabung ke bobot, jadi yang
   dikuantisasi adalah $w_{\text{fold}}$; training harus mensimulasikan bobot yang sama. (Sec. 3.2, Pers. 14)
9. **Mengapa ReLU6 lebih baik untuk kuantisasi?** Memberi rentang tetap $[0,6]$ sehingga lebih mudah dikuantisasi
   dengan presisi tinggi; Table 4.3 menunjukkan penurunan 8-bit lebih kecil (−3,0 vs −4,1 pp). (Sec. 4.1.2)
10. **Apakah paper membuktikan QAT > PTQ secara eksperimental?** Tidak. Paper hanya memberi argumen kualitatif di
    Sec. 3; Table 4.2 membandingkan dengan metode bit rendah lain, bukan PTQ 8-bit. (Sec. 3, Table 4.2)

### 8.3 Glosarium
| Istilah | Penjelasan singkat |
|---|---|
| *Affine quantization* | Pemetaan $r = S(q - Z)$; disebut asimetrik bila $Z$ bebas. |
| *Scale* ($S$) | Lebar satu langkah kuantisasi dalam satuan real. |
| *Zero-point* ($Z$) | Integer yang mewakili real 0 secara eksak. |
| Per-tensor / per-layer | Satu $(S,Z)$ untuk seluruh tensor (skema paper). |
| Per-channel | Satu $(S,Z)$ per *output channel* bobot (tidak dibahas paper; standar modern) [Umum]. |
| PTQ (*post-training quantization*) | Kuantisasi model float terlatih tanpa training ulang, memakai data kalibrasi. |
| QAT (*quantization-aware training*) | Training dengan *fake-quant* agar bobot beradaptasi terhadap galat kuantisasi (istilah paper: *simulated quantization* / *quantized training*). |
| *Fake quantization* | Operasi *quantize-dequantize* dalam float pada *forward pass*. |
| STE (*straight-through estimator*) | Aproksimasi gradien pembulatan sebagai identitas; tidak disebut eksplisit di paper. |
| EMA | *Exponential moving average*, dipakai untuk rentang aktivasi dan statistik BN. |
| *Quantization delay* | Jumlah step awal sebelum kuantisasi aktivasi diaktifkan (500.000 step pada ResNet/COCO/wajah). |
| *Batch-norm folding* | Menggabungkan $\gamma, \beta, \mu, \sigma$ BN ke bobot dan bias conv (Pers. 14). |
| $M_0$, $n$ | Pengali *fixed-point* ternormalisasi dan jumlah *right shift* untuk menerapkan $M = 2^{-n}M_0$. |
| *Saturating cast* | Konversi ke uint8 dengan memotong nilai di luar $[0,255]$. |
| gemmlowp | Pustaka GEMM presisi rendah Google yang dipakai paper untuk inferensi 8-bit. |
| Eigen | Pustaka aljabar linear C++ yang dipakai paper untuk baseline float. |
| *Depth multiplier* (DM) | Pengali lebar channel MobileNet (100%, 50%, 25% di paper). |
| big.LITTLE | Arsitektur ARM dengan core performa tinggi (big) dan hemat daya (LITTLE). |
| QDQ | Format ONNX yang menyisipkan pasangan QuantizeLinear/DequantizeLinear; ORT mem-*fuse*-nya menjadi operator integer [Umum]. |
| QLinearConv | Operator ONNX konvolusi terkuantisasi dengan input, bobot, output terkuantisasi [Umum]. |
| fbgemm / qnnpack / x86 | *Backend* kuantisasi PyTorch untuk server x86 / ARM mobile / x86 (gabungan fbgemm+oneDNN di PyTorch 2.x) [Umum]. |

## 9. Rujukan BibTeX

Paper utama (data bibliografis CVPR dari pengetahuan umum; judul/penulis diverifikasi dari arXiv):

```bibtex
@inproceedings{jacob2018quantization,
  title     = {Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference},
  author    = {Jacob, Benoit and Kligys, Skirmantas and Chen, Bo and Zhu, Menglong and Tang, Matthew and
               Howard, Andrew and Adam, Hartwig and Kalenichenko, Dmitry},
  booktitle = {Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {2704--2713},  % [Umum] verifikasi halaman
  year      = {2018}
}

@article{jacob2017quantization_arxiv,
  title   = {Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference},
  author  = {Jacob, Benoit and Kligys, Skirmantas and Chen, Bo and Zhu, Menglong and Tang, Matthew and
             Howard, Andrew and Adam, Hartwig and Kalenichenko, Dmitry},
  journal = {arXiv preprint arXiv:1712.05877},
  year    = {2017}
}
```

Rujukan yang disebut/digunakan paper (URL gemmlowp/TFLite dari paper; metadata lain dari pengetahuan umum, tingkat
keyakinan ditandai):

```bibtex
@misc{gemmlowp,
  title        = {gemmlowp: a small self-contained low-precision GEMM library},
  howpublished = {\url{https://github.com/google/gemmlowp}},
  note         = {Judul sesuai sitasi di Jacob et al.; penulis entri tidak diverifikasi}
}

@misc{tflite,
  title        = {TensorFlow Lite},
  howpublished = {\url{https://www.tensorflow.org/mobile/tflite}},  % URL sesuai paper; kini https://www.tensorflow.org/lite
  note         = {URL as cited in Jacob et al. (2018)}
}

@article{howard2017mobilenets,
  title   = {MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications},
  author  = {Howard, Andrew G. and Zhu, Menglong and Chen, Bo and Kalenichenko, Dmitry and Wang, Weijun and
             Weyand, Tobias and Andreetto, Marco and Adam, Hartwig},
  journal = {arXiv preprint arXiv:1704.04861},
  year    = {2017}
}

@inproceedings{he2016deep,
  title     = {Deep Residual Learning for Image Recognition},
  author    = {He, Kaiming and Zhang, Xiangyu and Ren, Shaoqing and Sun, Jian},
  booktitle = {CVPR},
  year      = {2016}
}

@inproceedings{szegedy2016rethinking,
  title     = {Rethinking the Inception Architecture for Computer Vision},
  author    = {Szegedy, Christian and Vanhoucke, Vincent and Ioffe, Sergey and Shlens, Jon and Wojna, Zbigniew},
  booktitle = {CVPR},
  year      = {2016}
}

@inproceedings{liu2016ssd,
  title     = {{SSD}: Single Shot MultiBox Detector},
  author    = {Liu, Wei and Anguelov, Dragomir and Erhan, Dumitru and Szegedy, Christian and Reed, Scott and
               Fu, Cheng-Yang and Berg, Alexander C.},
  booktitle = {ECCV},
  year      = {2016}
}

@inproceedings{lin2014coco,
  title     = {Microsoft {COCO}: Common Objects in Context},
  author    = {Lin, Tsung-Yi and Maire, Michael and Belongie, Serge and Hays, James and Perona, Pietro and
               Ramanan, Deva and Doll{\'a}r, Piotr and Zitnick, C. Lawrence},
  booktitle = {ECCV},
  year      = {2014}
}

@inproceedings{rastegari2016xnor,   % BWN di Table 4.2 [cukup yakin sumber sitasinya]
  title     = {{XNOR-Net}: ImageNet Classification Using Binary Convolutional Neural Networks},
  author    = {Rastegari, Mohammad and Ordonez, Vicente and Redmon, Joseph and Farhadi, Ali},
  booktitle = {ECCV},
  year      = {2016}
}

@article{li2016ternary,             % TWN di Table 4.2
  title   = {Ternary Weight Networks},
  author  = {Li, Fengfu and Zhang, Bo and Liu, Bin},
  journal = {arXiv preprint arXiv:1605.04711},
  year    = {2016}
}

@inproceedings{zhou2017incremental, % INQ di Table 4.2
  title     = {Incremental Network Quantization: Towards Lossless {CNN}s with Low-Precision Weights},
  author    = {Zhou, Aojun and Yao, Anbang and Guo, Yiwen and Xu, Lin and Chen, Yurong},
  booktitle = {ICLR},
  year      = {2017}
}

@article{mellempudi2017ternary,     % FGQ di Table 4.2
  title   = {Ternary Neural Networks with Fine-Grained Quantization},
  author  = {Mellempudi, Naveen and Kundu, Abhisek and Mudigere, Dheevatsa and Das, Dipankar and
             Kaul, Bharat and Dubey, Pradeep},
  journal = {arXiv preprint arXiv:1705.01462},
  year    = {2017}
}
```

Rujukan relevan yang **tidak** disitasi paper (untuk laporan kita; [Umum]):

```bibtex
@article{krishnamoorthi2018whitepaper,  % sesudah Jacob dkk.; detail BN folding saat QAT, per-channel, PTQ vs QAT
  title   = {Quantizing Deep Convolutional Networks for Efficient Inference: A Whitepaper},
  author  = {Krishnamoorthi, Raghuraman},
  journal = {arXiv preprint arXiv:1806.08342},
  year    = {2018}
}

@article{bengio2013estimating,          % STE; [tidak yakin] apakah disitasi Jacob dkk.
  title   = {Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation},
  author  = {Bengio, Yoshua and L{\'e}onard, Nicholas and Courville, Aaron},
  journal = {arXiv preprint arXiv:1308.3432},
  year    = {2013}
}

@inproceedings{sandler2018mobilenetv2,
  title     = {{MobileNetV2}: Inverted Residuals and Linear Bottlenecks},
  author    = {Sandler, Mark and Howard, Andrew and Zhu, Menglong and Zhmoginov, Andrey and Chen, Liang-Chieh},
  booktitle = {CVPR},
  year      = {2018}
}

@misc{onnxruntime_quant,
  title        = {Quantize ONNX Models},
  author       = {{ONNX Runtime developers}},
  howpublished = {\url{https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html}}
}

@misc{pytorch_quant,
  title        = {Quantization -- PyTorch documentation},
  author       = {{PyTorch Contributors}},
  howpublished = {\url{https://pytorch.org/docs/stable/quantization.html}}
}
```
