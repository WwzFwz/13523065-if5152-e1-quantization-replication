# Review Kebahasaan `report/main.tex` (EYD Edisi V, KBBI VI, gaya akademik)

Peninjau: validator bahasa (AI). Berkas yang ditinjau: `report/main.tex` (662 baris, versi 6 Desember 2026).
`main.tex` tidak diubah.

**Cara memakai tabel.** Kolom "Teks asli" dan "Perbaikan" ditulis di dalam tanda backtick; backtick-nya bukan bagian
dari teks. Setiap "Teks asli" disalin karakter demi karakter dari `main.tex` dan muncul tepat satu kali, sehingga dapat
dipakai untuk cari-dan-ganti. Beberapa temuan pada baris yang sama dipecah menjadi potongan yang tidak saling tumpang
tindih. **Terapkan tabel lebih dulu, lalu aturan global di Bagian B** (aturan global seperti `paper` → `makalah` dan
`layer` → `lapisan` sengaja tidak dimasukkan ke tabel agar potongan teks tetap cocok). Teks di dalam `\TBD{...}`,
nama makro, identifier kode, dan nomor versi (PyTorch 2.6, Claude Opus 5.5) dikecualikan.

## A. Temuan per baris

| No | Baris | Teks asli | Masalah | Perbaikan | Kaidah |
|---|---|---|---|---|---|
| 1 | 54 | `Proyek Akhir Track E1: \emph{Quantization}` | Kata asing "Track" tidak dimiringkan, padahal "Quantization" di sebelahnya dimiringkan. | `Proyek Akhir \emph{Track} E1: \emph{Quantization}` | EYD V, huruf miring untuk kata asing |
| 2 | 61 | `dijalankan dengan aritmetika integer 8-bit dengan penurunan akurasi kecil dan latensi lebih rendah.` | "dengan ... dengan" berulang dalam satu frasa sehingga kalimat kurang efektif. | `dijalankan dengan aritmetika integer 8-bit disertai penurunan akurasi yang kecil dan latensi yang lebih rendah.` | Kalimat efektif (penghematan, kejelasan) |
| 3 | 63 | `1,4--2,1~poin persen)` | Di abstrak ditulis "poin persen", di badan teks "pp" (makro `\pp`) tanpa definisi. Istilah yang tepat untuk *percentage point* adalah "poin persentase". | `1,4--2,1~poin persentase atau pp)` | Konsistensi istilah; singkatan didefinisikan pada pemakaian pertama |
| 4 | 64 | `dilatih di GPU RTX 3060 Laptop, lalu FP32, \emph{post-training` | Kalimat 64--66 panjangnya sekitar 40 kata dengan subjek "FP32, PTQ, dan QAT ..." yang panjang dan terletak jauh dari predikat "dibandingkan". | `dilatih di GPU RTX 3060 Laptop. Selanjutnya, FP32, \emph{post-training` | Kalimat efektif (panjang kalimat > 35 kata) |
| 5 | 68 | `INT8 ONNX Runtime memberi \emph{speedup}` | Baris 90 dan 566 memakai "percepatan", sedangkan bagian lain memakai *speedup*. Padanannya perlu dikenalkan sekali. "Memberi" kurang tepat untuk hasil pengukuran. | `INT8 ONNX Runtime menghasilkan percepatan (\emph{speedup})` | Konsistensi istilah; pilihan kata |
| 6 | 71 | `di paper, sehingga varian per-tensor` | Ada koma sebelum "sehingga". Anak kalimat yang mengikuti induk kalimat tidak didahului koma. | `di paper sehingga varian per-tensor` | EYD V, tanda koma (anak kalimat setelah induk) |
| 7 | 75 | `kuantisasi INT8, quantization-aware training, post-training quantization, ONNX Runtime` | Istilah asing di kata kunci tidak dimiringkan, padahal di abstrak dimiringkan. | `kuantisasi INT8, \emph{quantization-aware training}, \emph{post-training quantization}, ONNX Runtime` | EYD V, huruf miring; konsistensi |
| 8 | 81 | `mengurangi ukuran bobot sekitar empat kali` | Terjemahan harfiah dari "4x smaller" dan bermakna ganda (berkurang empat kali?). | `memperkecil ukuran bobot menjadi sekitar seperempatnya` | Hindari anglisisme; kejelasan makna |
| 9 | 83 | `prosedur training dengan kuantisasi tersimulasi agar akurasi tidak` | "training" adalah kata asing yang tidak dimiringkan dan punya padanan baku. | `prosedur pelatihan dengan kuantisasi tersimulasi agar akurasi tidak` | KBBI VI (pelatihan); padanan istilah |
| 10 | 84 | `turun banyak. Skema ini` | Urutan "tidak turun banyak" terasa lisan. | `banyak menurun. Skema ini` | Ragam baku/akademik |
| 11 | 88 | `ONNX Runtime di CPU x86 laptop` | Singkatan ORT dipakai mulai baris 275 dan di tabel tanpa pernah didefinisikan. | `ONNX Runtime (ORT) di CPU x86 laptop` | Singkatan didefinisikan pada pemakaian pertama |
| 12 | 89 | `dataset dan model yang lebih kecil.` | "dataset" tidak dimiringkan dan punya padanan. | `set data dan model yang lebih kecil.` | Padanan istilah; huruf miring |
| 13 | 91 | `Kontribusinya adalah \emph{pipeline}` | Kalimat 91--94 panjangnya sekitar 50 kata dan berisi daftar bersarang ("ablasi granularitas, reduce range, kalibrasi, dan sensitivitas" di dalam daftar kontribusi) sehingga batas butirnya ambigu. Butir perlu dinomori dan dipisahkan dengan titik koma (No. 13--16 satu paket). | `Kontribusinya adalah (1) \emph{pipeline}` | Kalimat efektif; tanda titik koma untuk rincian yang mengandung koma |
| 14 | 92 | `terverifikasi, analisis gap lingkungan paper` | Lanjutan No. 13. "gap" adalah kata asing yang tidak dimiringkan. | `terverifikasi; (2) analisis kesenjangan lingkungan paper` | EYD V, titik koma; padanan istilah |
| 15 | 93 | `fbgemm), ablasi granularitas` | Lanjutan No. 13. | `fbgemm); (3) ablasi granularitas` | EYD V, titik koma |
| 16 | 94 | `layer, uji bit demi bit aritmetika integer, serta audit` | Lanjutan No. 13. | `layer; (4) uji bit demi bit aritmetika integer; serta (5) audit` | EYD V, titik koma |
| 17 | 98 | `\subsection{Skema Kuantisasi Integer-Only}` | Istilah asing di judul subbagian tidak dimiringkan, sedangkan di judul laporan dimiringkan. | `\subsection{Skema Kuantisasi \emph{Integer-Only}}` | EYD V, huruf miring; konsistensi judul |
| 18 | 99 | `dengan real 0 terwakili` | "real 0" tanpa nomina inti sehingga frasanya janggal. | `dengan nilai real 0 terwakili` | Kalimat efektif (kelengkapan frasa) |
| 19 | 100 | `eksak agar \emph{zero-padding} tidak menyuntikkan galat.` | "menyuntikkan galat" adalah terjemahan harfiah dari "inject error". Adverbia "eksak" perlu "secara". | `secara eksak agar \emph{zero-padding} tidak menimbulkan galat.` | Hindari anglisisme; bentuk adverbial |
| 20 | 104 | `Secara empiris paper mendapati $M\in(0,1)$, sehingga $M$ dapat ditulis` | (a) Koma sebelum "sehingga". (b) Dengan koma desimal, interval "(0,1)" dapat terbaca "0,1". Baris 105 sudah memakai titik koma `[0{,}5;1)`. (c) Koma setelah keterangan pembuka memperjelas batas kalimat. | `Secara empiris, paper mendapati $M\in(0;1)$ sehingga $M$ dapat ditulis` | EYD V, tanda koma; konsistensi notasi desimal |
| 21 | 105 | `dan $n$ berupa geser kanan dengan pembulatan (Pers.~6)` | "$n$ berupa geser kanan" tidak logis karena $n$ adalah banyaknya bit geseran, bukan operasinya. | `dan $n$ menyatakan banyaknya bit geser kanan dengan pembulatan (Pers.~6)` | Kejelasan makna |
| 22 | 106 | `(Pers.~7--8), sehingga inti komputasi tetap GEMM integer` | Koma sebelum "sehingga". Singkatan GEMM juga belum didefinisikan. | `(Pers.~7--8) sehingga inti komputasi tetap GEMM (perkalian matriks umum) integer` | EYD V, tanda koma; definisi singkatan |
| 23 | 110 | `asimetrik per tensor; paper tidak memakai istilah per-channel maupun simetrik.` | Bentuk baku KBBI adalah "asimetris" dan "simetris". "per tensor" juga tidak konsisten dengan label skema "per-tensor" (lihat B.2). | `asimetris per-tensor; paper tidak memakai istilah per-channel maupun simetris.` | KBBI VI (simetris, asimetris); konsistensi istilah |
| 24 | 111 | `demi optimasi NEON (Appendix~B).` | Kata asing "Appendix" di tengah teks Indonesia. Preambul sudah memakai "Lampiran". | `demi optimasi NEON (Lampiran~B).` | Padanan istilah; konsistensi |
| 25 | 113 | `\subsection{Training dengan Kuantisasi Tersimulasi}` | "Training" adalah kata asing tak bercetak miring di judul. | `\subsection{Pelatihan dengan Kuantisasi Tersimulasi}` | KBBI VI; padanan istilah |
| 26 | 114 | `Node \emph{fake quantization} menerapkan` | "Node" tidak dimiringkan. Istilah *fake quantization* juga perlu dikaitkan dengan "kuantisasi tersimulasi" yang dipakai di abstrak dan pendahuluan. | `Simpul kuantisasi tersimulasi (\emph{fake quantization}) menerapkan` | Padanan istilah; konsistensi |
| 27 | 118 | `step. Batch normalization di-\emph{fold}` | "step" tidak dimiringkan dan punya padanan. "Batch normalization" tidak dimiringkan, dan singkatan BN dipakai sesudahnya tanpa definisi. | `langkah. \emph{Batch normalization} (BN) di-\emph{fold}` | Huruf miring; definisi singkatan |
| 28 | 141 | `(a) inferensi integer-only satu` | Istilah asing di label TikZ tidak dimiringkan. | `(a) inferensi \emph{integer-only} satu` | EYD V, huruf miring |
| 29 | 150 | `(akt.\ \emph{fake-q.})` | Singkatan "fake-q." berbeda dengan "fake-quant" di baris 148 dan 153. | `(akt.\ \emph{fake-quant})` | Konsistensi istilah |
| 30 | 158 | `{(b) graph training QAT dengan BN folding (Gambar C.8 paper)}` | "graph" → "graf" (KBBI). "training" → "pelatihan". "BN folding" perlu dimiringkan. | `{(b) graf pelatihan QAT dengan \emph{BN folding} (Gambar C.8 paper)}` | KBBI VI (graf); huruf miring |
| 31 | 161 | `digambar ulang dari Sec.~2--3` | Singkatan Inggris "Sec." dipakai. Rujukan bagian makalah sebaiknya memakai "Bagian". | `digambar ulang dari Bagian~2--3` | Padanan istilah; konsistensi rujukan |
| 32 | 162 | `(b) Training dengan kuantisasi tersimulasi.` | Kata asing tak bercetak miring. | `(b) Pelatihan dengan kuantisasi tersimulasi.` | KBBI VI |
| 33 | 163 | `dan tidak dinyatakan eksplisit di paper.` | Adverbia memerlukan "secara", sama seperti baris 120 dan 170. | `dan tidak dinyatakan secara eksplisit di paper.` | Bentuk adverbial; konsistensi |
| 34 | 167 | `\subsection{Target Replikasi dan Setup Paper}` | "Setup" adalah kata asing tak bercetak miring di judul. | `\subsection{Target Replikasi dan Pengaturan Eksperimen Paper}` | Padanan istilah |
| 35 | 169 | `74,9/76,6/76,7\%, atau turun` | "atau" dapat dibaca sebagai pilihan. Yang dimaksud adalah penjelasan. | `74,9/76,6/76,7\%, yakni turun` | Kejelasan konjungsi |
| 36 | 170 | `Setup Appendix~D.1 adalah ImageNet` | Kata asing "Setup" dan "Appendix" dipakai. | `Pengaturan eksperimen pada Lampiran~D.1 adalah ImageNet` | Padanan istilah |
| 37 | 171 | `batch 32, LR awal $10^{-5}$` | Singkatan LR belum didefinisikan (pemakaian pertama). | `batch 32, laju pembelajaran (LR) awal $10^{-5}$` | Definisi singkatan |
| 38 | 172 | `kuantisasi 500.000 step, 50` | Kata asing "step" tidak dimiringkan. | `kuantisasi 500.000 langkah, 50` | Padanan istilah |
| 39 | 174 | `Karena itu target latensi kami` | Ungkapan penghubung antarkalimat harus diikuti koma. | `Karena itu, target latensi kami` | EYD V, tanda koma setelah ungkapan penghubung antarkalimat |
| 40 | 175 | `satu core: 1,49` | Kata asing "core" tidak dimiringkan. | `satu inti: 1,49` | Padanan istilah |
| 41 | 176 | `Tabel~4.2 membandingkan dengan BWN` | Objek "membandingkan" hilang: apa yang dibandingkan? | `Tabel~4.2 membandingkan metodenya dengan BWN` | Kelengkapan unsur kalimat (objek) |
| 42 | 177 | `diargumentasikan di Sec.~3:` | Singkatan Inggris "Sec." dipakai. | `diargumentasikan di Bagian~3:` | Padanan istilah |
| 43 | 193 | `(b) PTQ turun signifikan pada model kecil & Sec.~3, kualitatif` | Subjek tidak logis karena yang turun adalah akurasi, bukan PTQ. "Sec." juga dipakai. | `(b) Akurasi PTQ turun signifikan pada model kecil & Bagian~3, kualitatif` | Logika subjek-predikat; padanan |
| 44 | 194 | `rasio rentang bobot antar-channel &` | Bentuk terikat "antar" ditulis serangkai. Di sini dipadankan menjadi "kanal". | `rasio rentang bobot antarkanal &` | EYD V, bentuk terikat ditulis serangkai |
| 45 | 196 | `ARM, 1 thread) &` | "thread" tidak dimiringkan, padahal di baris 68, 175, dan 289 dimiringkan. | `ARM, 1 \emph{thread}) &` | Konsistensi huruf miring |
| 46 | 197 | `batch 1 dengan 1 dan 4 thread;` | Sama dengan No. 45. | `batch 1 dengan 1 dan 4 \emph{thread};` | Konsistensi huruf miring |
| 47 | 197 | `pada batch 1, 1 thread \\` | Sama dengan No. 45. | `pada batch 1, 1 \emph{thread} \\` | Konsistensi huruf miring |
| 48 | 198 | `Derivasi Pers.~1--11, tanpa uji numerik & Re-implementasi numpy` | (a) Format rujukan persamaan berbeda dengan "Pers.~(1)--(11)" di baris 69, 91, dan 253. (b) Bentuk terikat "re-" ditulis serangkai. | `Derivasi Pers.~(1)--(11), tanpa uji numerik & Reimplementasi numpy` | EYD V, bentuk terikat; konsistensi rujukan |
| 49 | 199 | `selisih $\le$1 LSB \\` | Singkatan LSB belum didefinisikan. | `selisih $\le$1 LSB (\emph{least significant bit}) \\` | Definisi singkatan |
| 50 | 205 | `\section{Metodologi dan Setup Eksperimen}` | Kata asing "Setup" di judul bab. | `\section{Metodologi dan Pengaturan Eksperimen}` | Padanan istilah |
| 51 | 206 | `\subsection{Data, Model, dan Training FP32}` | Kata asing "Training" di judul. | `\subsection{Data, Model, dan Pelatihan FP32}` | Padanan istilah |
| 52 | 208 | `Validasi dipakai untuk kalibrasi dan pemilihan model;` | Subjeknya kabur karena yang dipakai adalah set validasi, bukan proses validasi. | `Set validasi dipakai untuk kalibrasi dan pemilihan model;` | Kejelasan subjek |
| 53 | 209 | `set uji hanya untuk angka akhir.` | Predikat dilesapkan sehingga klausa tidak lengkap. | `set uji hanya dipakai untuk angka akhir.` | Kelengkapan predikat |
| 54 | 210 | `\texttt{fuse\_model()}): ResNet-18 \cite{he2016deep} dengan \emph{stem}` | Kalimat 209--213 panjangnya sekitar 55 kata dan berisi dua deskripsi model. Kalimat perlu dipecah (No. 54--57 satu paket). | `\texttt{fuse\_model()}). ResNet-18 \cite{he2016deep} memakai \emph{stem}` | Kalimat efektif (> 35 kata) |
| 55 | 211 | `(\rnParams{} juta parameter) dan MobileNetV2` | Lanjutan No. 54. | `(\rnParams{} juta parameter). Pada MobileNetV2` | Kalimat efektif |
| 56 | 212 | `\cite{sandler2018mobilenetv2} dengan \emph{stride} konvolusi pertama dan tahap kedua diubah menjadi 1, sehingga peta` | Lanjutan No. 54, ditambah koma sebelum "sehingga". | `\cite{sandler2018mobilenetv2}, \emph{stride} konvolusi pertama dan tahap kedua diubah menjadi 1 sehingga peta` | EYD V, tanda koma |
| 57 | 213 | `fitur terakhir 4$\times$4 (\mbParams{} juta parameter).` | Anak kalimat tidak berpredikat ("peta fitur terakhir 4×4"). | `fitur terakhir berukuran 4$\times$4 (\mbParams{} juta parameter).` | Kelengkapan predikat |
| 58 | 214 | `Conv--BN--ReLU6, sehingga MobileNetV2` | Koma sebelum "sehingga". | `Conv--BN--ReLU6 sehingga MobileNetV2` | EYD V, tanda koma |
| 59 | 215 | `ReLU. Training memakai` | Kata asing tak bercetak miring. | `ReLU. Pelatihan memakai` | Padanan istilah |
| 60 | 216 | `batch 128, AMP,` | Singkatan AMP belum didefinisikan. | `batch 128, \emph{automatic mixed precision} (AMP),` | Definisi singkatan |
| 61 | 217 | `dan \cfgEpochs{} epoch, dengan \emph{checkpoint} berakurasi validasi terbaik.` | Kalimat 215--217 panjangnya sekitar 40 kata, dan frasa penutup "dengan checkpoint berakurasi ..." tidak berpredikat. | `dan \cfgEpochs{} epoch. \emph{Checkpoint} dengan akurasi validasi terbaik disimpan.` | Kalimat efektif; kelengkapan predikat |
| 62 | 223 | `bobot int8 simetrik per \emph{output channel}. Skema \emph{per-tensor} paling dekat dengan paper,` | (a) "simetrik" → "simetris". (b) Perbandingannya tidak setara: skema dibandingkan dengan makalah, padahal seharusnya dengan skema makalah. | `bobot int8 simetris per \emph{output channel}. Skema \emph{per-tensor} paling dekat dengan skema paper,` | KBBI VI; kesejajaran perbandingan |
| 63 | 224 | `MinMax untuk aktivasi dan bobot int8 afin per tensor.` | Tidak konsisten dengan label "per-tensor" (B.2). | `MinMax untuk aktivasi dan bobot int8 afin per-tensor.` | Konsistensi istilah |
| 64 | 225 | `dengan bobot per tensor, sehingga hanya berbeda` | Koma sebelum "sehingga", ditambah konsistensi "per-tensor". | `dengan bobot per-tensor sehingga hanya berbeda` | EYD V, tanda koma; konsistensi |
| 65 | 228 | `mensimulasikan BN folding, lalu` | Istilah asing tidak dimiringkan. | `mensimulasikan \emph{BN folding}, lalu` | Huruf miring |
| 66 | 231 | `penundaan kuantisasi 500.000 step di paper.` | Kata asing "step" dipakai. | `penundaan kuantisasi 500.000 langkah di paper.` | Padanan istilah |
| 67 | 236 | `sebagai diagnostik saturasi AVX2` | "diagnostik" adalah adjektiva (KBBI), tetapi dipakai sebagai nomina. | `untuk mendiagnosis saturasi AVX2` | KBBI VI (kelas kata) |
| 68 | 237 | `dikonversi ke INT8, sehingga rentang` | Koma sebelum "sehingga". | `dikonversi ke INT8 sehingga rentang` | EYD V, tanda koma |
| 69 | 238 | `model ONNX dicatat selisih logit maksimum dan kesepakatan top-1 terhadap` | (a) Koma diperlukan setelah keterangan pembuka "Untuk setiap model ONNX". (b) "kesepakatan" adalah terjemahan harfiah dari *agreement*. Yang dimaksud adalah kecocokan prediksi. | `model ONNX, dicatat selisih logit maksimum dan kecocokan prediksi top-1 terhadap` | EYD V, tanda koma; hindari anglisisme |
| 70 | 239 | `optimasi graph. Keberadaan \texttt{QLinearConv} tanpa \texttt{Conv} float membuktikan` | (a) "graph" → "graf". (b) "membuktikan" terlalu kuat untuk pemeriksaan histogram operator. | `optimasi graf. Keberadaan \texttt{QLinearConv} tanpa \texttt{Conv} float menunjukkan` | KBBI VI; hindari klaim berlebihan |
| 71 | 242 | `\subsection{Protokol Benchmark}` | Kata asing di judul tidak dimiringkan. | `\subsection{Protokol \emph{Benchmark}}` | Huruf miring |
| 72 | 244 | `\texttt{intra\_op}~$\in\{1,4\}$` | Dengan koma desimal, "{1,4}" dapat terbaca sebagai bilangan 1,4. | `\texttt{intra\_op}~$\in\{1; 4\}$` | Konsistensi notasi desimal |
| 73 | 249 | `\subsection{Diagnostik}` | Adjektiva berdiri sendiri sebagai judul. | `\subsection{Analisis Diagnostik}` | KBBI VI (kelas kata) |
| 74 | 252 | `antar-channel menguji mode kegagalan` | (a) Bentuk terikat "antar" ditulis serangkai. (b) Subjek tak bernyawa "rasio" tidak dapat menguji. | `antarkanal dipakai untuk menguji mode kegagalan` | EYD V, bentuk terikat; logika kalimat |
| 75 | 259 | `lebih banyak piksel per citra, sehingga biaya per epoch sekitar 1.400\x{} lebih besar. Dengan waktu step terukur` | Koma sebelum "sehingga". Kata asing "step" juga dipakai. | `lebih banyak piksel per citra sehingga biaya per epoch sekitar 1.400\x{} lebih besar. Dengan waktu per langkah terukur` | EYD V, tanda koma; padanan |
| 76 | 260 | `tidak realistis, sehingga yang dibandingkan` | Koma sebelum "sehingga". | `tidak realistis sehingga yang dibandingkan` | EYD V, tanda koma |
| 77 | 262 | `yang menurut Sec.~3 paling rentan` | Singkatan Inggris "Sec." dipakai. | `yang menurut Bagian~3 paling rentan` | Padanan istilah |
| 78 | 263 | `mode kegagalan rentang antar-channel, sehingga` | Penulisan bentuk terikat dan koma sebelum "sehingga". | `mode kegagalan rentang antarkanal sehingga` | EYD V, bentuk terikat dan tanda koma |
| 79 | 268 | `\section{Analisis Gap Lingkungan dan Implementasi}` | Kata asing "Gap" di judul bab. | `\section{Analisis Kesenjangan Lingkungan dan Implementasi}` | Padanan istilah |
| 80 | 269 | `(uint8 per tensor di paper vs int8` | Konsistensi "per-tensor". | `(uint8 per-tensor di paper vs int8` | Konsistensi istilah |
| 81 | 270 | `simetrik per channel di bawaan x86), gap yang paling halus` | "simetrik" → "simetris". Label skema adalah "per-channel". Preposisi "di" kurang tepat untuk konsep, sebaiknya "pada". "gap" dipadankan. | `simetris per-channel pada bawaan x86), kesenjangan yang paling halus` | KBBI VI; preposisi; padanan |
| 82 | 272 | `di Appendix~B paper, karena keduanya` | Kata asing "Appendix", dan koma sebelum anak kalimat "karena" yang mengikuti induk. | `di Lampiran~B paper karena keduanya` | EYD V, tanda koma; padanan |
| 83 | 275 | `jika tanpa VNNI, varian ORT dengan \texttt{reduce\_range} mengukur harganya. Gap resolusi juga penting: Sec.~2.3 paper` | (a) "jika tanpa VNNI" adalah anak kalimat tanpa subjek dan predikat. (b) "harga" adalah terjemahan harfiah dari *cost*. (c) "Gap" dan "Sec." tidak dipadankan. | `jika CPU tidak memiliki VNNI, varian ORT dengan \texttt{reduce\_range} mengukur biaya akurasinya. Kesenjangan resolusi juga penting: Bagian~2.3 paper` | Kelengkapan klausa; hindari anglisisme |
| 84 | 276 | `sedangkan peta fitur CIFAR-10 hanya` | Klausa tanpa predikat ("peta fitur ... hanya 32×32"). | `sedangkan peta fitur CIFAR-10 hanya berukuran` | Kelengkapan predikat |
| 85 | 281 | `\caption{Analisis gap lingkungan dan implementasi.` | Konsistensi dengan judul bab (No. 79). | `\caption{Analisis kesenjangan lingkungan dan implementasi.` | Konsistensi istilah |
| 86 | 290 | `\envGPU{} hanya untuk training &` | Kata asing dipakai. | `\envGPU{} hanya untuk pelatihan &` | Padanan istilah |
| 87 | 290 | `sangat teroptimasi, sehingga \emph{speedup} bisa lebih kecil,` | Koma sebelum "sehingga". | `sangat teroptimasi sehingga \emph{speedup} bisa lebih kecil,` | EYD V, tanda koma |
| 88 | 291 | `seperti Snapdragon 821 di paper.` | Perbandingannya tidak setara: kondisi dibandingkan dengan perangkat. | `seperti pada Snapdragon 821 di paper.` | Kesejajaran perbandingan |
| 89 | 292 | `uint8 asimetrik per tensor; bobot` | KBBI: asimetris. Label skema: per-tensor. | `uint8 asimetris per-tensor; bobot` | KBBI VI; konsistensi |
| 90 | 292 | `Per-channel: bobot int8 simetrik per` | KBBI: simetris. Kata "per" dipindah ke baris 293 (lihat No. 91). | `Per-channel: bobot int8 simetris` | KBBI VI |
| 91 | 293 | `channel. Per-tensor: bobot int8 afin per tensor.` | Lanjutan No. 90, untuk konsistensi "per-channel/per-tensor". | `per-channel. Per-tensor: bobot int8 afin per-tensor.` | Konsistensi istilah |
| 92 | 294 | `PTQ di Sec.~3, sehingga celah` | "Sec." dan koma sebelum "sehingga". | `PTQ di Bagian~3 sehingga celah` | EYD V, tanda koma; padanan |
| 93 | 296 | `tidak terbatas, sehingga per-tensor` | Koma sebelum "sehingga". "per-tensor" di sini adalah adjektiva tanpa nomina inti. | `tidak terbatas sehingga skema per-tensor` | EYD V, tanda koma; kelengkapan frasa |
| 94 | 297 | `(45k/5k/10k)` | Singkatan "k" (Inggris) tidak sesuai dengan penulisan bilangan Indonesia. Baris 207 sudah memakai "45.000". | `(45.000/5.000/10.000)` | EYD V, penulisan bilangan; konsistensi |
| 95 | 300 | `Hyperparameter & Delay 500k step;` | Kata asing tidak dimiringkan atau tidak dipadankan, dan "500k" ditulis dengan gaya Inggris. | `\emph{Hyperparameter} & Penundaan 500.000 langkah;` | Huruf miring; penulisan bilangan |
| 96 | 301 | `jumlah run, DM/resolusi` | "run" tidak dimiringkan. Singkatan DM belum didefinisikan, padahal dipakai lagi di Tabel IV dan baris 400. | `jumlah \emph{run}, DM (\emph{depth multiplier})/resolusi` | Huruf miring; definisi singkatan |
| 97 | 304 | `praktik \cite{krishnamoorthi2018quantizing}; akurasi` | "diisi dengan praktik [rujukan]" janggal. Yang dimaksud adalah mengikuti praktik dalam rujukan. | `praktik dalam \cite{krishnamoorthi2018quantizing}; akurasi` | Kejelasan makna |
| 98 | 305 | `\texttt{onnxscript} tidak terpasang, sehingga eksportir TorchScript dipakai.` | Koma sebelum "sehingga". Klausa juga diawali identifier berhuruf kecil, jadi perlu nomina penjelas. | `Paket \texttt{onnxscript} tidak terpasang sehingga eksportir TorchScript dipakai.` | EYD V, tanda koma; kapitalisasi awal kalimat |
| 99 | 312 | `\subsection{Friksi Dependensi dan Ekspor}` | "Friksi" (KBBI: perpecahan atau pergeseran pendapat) adalah terjemahan harfiah dari *friction*. | `\subsection{Kendala Dependensi dan Ekspor}` | KBBI VI (makna kata); hindari anglisisme |
| 100 | 313 | `\texttt{onnxscript} tidak terpasang, sehingga ekspor memakai` | Kalimat diawali huruf kecil (identifier) dan ada koma sebelum "sehingga". | `Paket \texttt{onnxscript} tidak terpasang sehingga ekspor memakai` | EYD V, huruf kapital awal kalimat; tanda koma |
| 101 | 316 | `berskala beku; pada jalur kedua skala` | Kalimat 315--317 panjangnya sekitar 45 kata. Pisahkan, dan tambahkan koma setelah keterangan pembuka. | `berskala beku. Pada jalur kedua, skala` | Kalimat efektif; tanda koma |
| 102 | 317 | `harus skalar, karena tensor` | "harus skalar" tidak berverba kopula. Ada juga koma sebelum "karena". | `harus berupa skalar karena tensor` | EYD V, tanda koma; kelengkapan predikat |
| 103 | 356 | `Karena CIFAR-10 hanya punya 10 kelas` | "punya" termasuk ragam cakapan. | `Karena CIFAR-10 hanya memiliki 10 kelas` | Ragam baku |
| 104 | 357 | `daripada di ImageNet; lolos kriteria (a) adalah syarat minimum` | Verba "lolos" dipakai sebagai subjek tanpa nominalisasi, dan ragamnya cakapan. | `daripada di ImageNet; terpenuhinya kriteria (a) merupakan syarat minimum` | Struktur kalimat; ragam baku |
| 105 | 357 | `Jika QAT MobileNetV2 melampaui ambang` | "melampaui ambang sementara ResNet-18 tidak" ambigu karena "sementara" dapat dibaca sebagai "ambang sementara". Subjek juga tidak logis (yang melampaui adalah penurunan akurasinya). Kalimat ditulis ulang bersama No. 106. | `Jika hanya penurunan QAT MobileNetV2 yang melampaui ambang,` | Ambiguitas; logika subjek |
| 106 | 358 | `sementara ResNet-18 tidak, penyebab paling mungkin adalah \emph{depthwise conv} dengan hanya 9 bobot per channel:` | Lanjutan No. 105. "per channel" dipadankan menjadi "per kanal". | `penyebab paling mungkin adalah \emph{depthwise conv} yang hanya memiliki 9 bobot per kanal:` | Ambiguitas; padanan |
| 107 | 359 | `akumulasinya pendek, sehingga galat` | Koma sebelum "sehingga". | `akumulasinya pendek sehingga galat` | EYD V, tanda koma |
| 108 | 368 | `Tabel~4.4/4.6 (1 thread).` | Konsistensi huruf miring "thread". | `Tabel~4.4/4.6 (1 \emph{thread}).` | Konsistensi huruf miring |
| 109 | 369 | `Rasio kami: batch 1 dengan 1 thread / \emph{throughput} batch 32 dengan 4 thread.}` | Sama dengan No. 108. | `Rasio kami: batch 1 dengan 1 \emph{thread} / \emph{throughput} batch 32 dengan 4 \emph{thread}.}` | Konsistensi huruf miring |
| 110 | 393 | `latensi median batch 1 dengan 1 thread (ONNX` | Sama dengan No. 108. | `latensi median batch 1 dengan 1 \emph{thread} (ONNX` | Konsistensi huruf miring |
| 111 | 394 | `kedua model. Analog dengan Gambar~1.1c/4.1 paper.}` | Kalimat tanpa subjek. | `kedua model. Gambar ini analog dengan Gambar~1.1c/4.1 paper.}` | Kelengkapan subjek |
| 112 | 400 | `DM 25\% 1,57\x), karena layer \emph{depthwise} dan` | Kalimat 399--402 panjangnya sekitar 50 kata, dan ada koma sebelum "karena". | `DM 25\% 1,57\x). Hal ini terjadi karena layer \emph{depthwise} dan` | Kalimat efektif; EYD V, tanda koma |
| 113 | 404 | `menurut Appendix~A paper memang mahal` | Kata asing "Appendix" dipakai. | `menurut Lampiran~A paper memang mahal` | Padanan istilah |
| 114 | 407 | `\subsection{Verifikasi Aritmetika Integer-Only}\label{sec:intcheck}` | Istilah asing di judul tidak dimiringkan (bandingkan No. 17). | `\subsection{Verifikasi Aritmetika \emph{Integer-Only}}\label{sec:intcheck}` | Huruf miring; konsistensi judul |
| 115 | 412 | `pembulatan seri (\emph{ties}). Appendix~B paper` | "seri" (KBBI: sama kedudukan dalam pertandingan) janggal untuk nilai yang tepat di tengah. "Appendix" juga dipakai. | `pembulatan nilai tengah (\emph{ties}). Lampiran~B paper` | Pilihan kata; padanan |
| 116 | 413 | `membulatkan seri ke atas` | Sama dengan No. 115. | `membulatkan nilai tengah ke atas` | Pilihan kata |
| 117 | 414 | `model FP32 ONNX berselisih logit maksimum \rnVerFPDiff{} dari` | "berselisih logit" tidak lazim. | `model FP32 ONNX memiliki selisih logit maksimum \rnVerFPDiff{} terhadap` | Kalimat efektif |
| 118 | 415 | `PyTorch (kesepakatan top-1 \rnVerFPAgree\%), dan model QAT-pc ONNX sepakat \rnVerQPCAgree\%` | "kesepakatan" dan "sepakat" adalah terjemahan harfiah dari *agreement*. Kalimat 414--416 juga panjang (sekitar 40 kata). | `PyTorch (kecocokan top-1 \rnVerFPAgree\%). Model QAT-pc ONNX memiliki kecocokan top-1 \rnVerQPCAgree\%` | Hindari anglisisme; kalimat efektif |
| 119 | 421 | `Tabel~\ref{tab:ablation} adalah ablasi wajib E1, yaitu` | Tabel bukan ablasi, melainkan menyajikan hasil ablasi. | `Tabel~\ref{tab:ablation} menyajikan ablasi wajib E1, yaitu` | Logika subjek-predikat |
| 120 | 426 | `ukuran (MB; ONNX: file, PyTorch:` | Bentuk baku "file" adalah "berkas". | `ukuran (MB; ONNX: berkas, PyTorch:` | KBBI VI (berkas) |
| 121 | 427 | `\emph{Sp.} = \emph{speedup} b1 1T terhadap FP32 \emph{runtime} yang sama.` | Singkatan kepala kolom (b1, b32, 1T, 4T, thr, med) tidak didefinisikan. | `\emph{Sp.} = \emph{speedup} b1 1T terhadap FP32 \emph{runtime} yang sama; b1/b32 = batch 1/32; 1T/4T = 1/4 \emph{thread}; med = median; thr = \emph{throughput}.` | Definisi singkatan |
| 122 | 469 | `PTQ-pt-hist vs PTQ-pc mengisolasi` | Subjek berupa label "X vs Y" tanpa nomina inti. | `Perbandingan PTQ-pt-hist dan PTQ-pc mengisolasi` | Kelengkapan subjek |
| 123 | 470 | `sedangkan PTQ-pt-hist vs PTQ-pt mengisolasi` | Sama dengan No. 122. | `sedangkan perbandingan PTQ-pt-hist dan PTQ-pt mengisolasi` | Kelengkapan subjek |
| 124 | 471 | `Selisih PTQ PyTorch dan ONNX Runtime` | Ambigu: dapat dibaca sebagai "selisih PTQ PyTorch" dan "ONNX Runtime". | `Selisih antara PTQ PyTorch dan PTQ ONNX Runtime` | Ambiguitas |
| 125 | 472 | `kesepakatan top-1 keduanya` | Sama dengan No. 69. | `kecocokan top-1 keduanya` | Hindari anglisisme |
| 126 | 473 | `mengukur harga \emph{reduce range}` | "harga" adalah terjemahan harfiah dari *cost*. | `mengukur biaya akurasi \emph{reduce range}` | Hindari anglisisme |
| 127 | 476 | `antar-channel dalam satu layer` | Bentuk terikat "antar" ditulis serangkai, dengan padanan "kanal". | `antarkanal dalam satu layer` | EYD V, bentuk terikat |
| 128 | 481 | `jauh di atas 100\x{} sedangkan ResNet-18 di bawahnya` | Koma wajib sebelum "sedangkan". Perbandingannya juga tidak setara (rasio dibandingkan dengan model). | `jauh di atas 100\x, sedangkan rasio ResNet-18 di bawahnya` | EYD V, tanda koma sebelum "sedangkan" |
| 129 | 482 | `channel bertentang sempit hanya mendapat sedikit level kuantisasi. BN folding memperburuk` | (a) "bertentang" bukan bentuk yang benar (ber- + rentang menjadi "berentang"), dan lebih jelas ditulis "dengan rentang". (b) "level" dipadankan menjadi "tingkat". (c) "BN folding" perlu dimiringkan. | `kanal dengan rentang sempit hanya mendapat sedikit tingkat kuantisasi. \emph{BN folding} memperburuk` | Morfologi (afiks ber-); padanan; huruf miring |
| 130 | 483 | `$\gamma/\sigma$ per channel ikut` | Padanan "kanal". | `$\gamma/\sigma$ per kanal ikut` | Padanan istilah |
| 131 | 501 | `64 (2048)` | Bilangan ribuan memakai titik pemisah, sesuai "45.000" dan "1.400" di bagian lain. | `64 (2.048)` | EYD V, penulisan bilangan |
| 132 | 507 | `menguji ketergantungan PTQ pada data kalibrasi, yang` | (a) Tabel tidak menguji, tetapi menunjukkan. (b) Anteseden "yang" ambigu: data kalibrasi atau ketergantungan? | `menunjukkan ketergantungan PTQ pada data kalibrasi. Aspek ini` | Ambiguitas; logika subjek |
| 133 | 508 | `dengan EMA selama training.` | Kata asing dipakai. | `dengan EMA selama pelatihan.` | Padanan istilah |
| 134 | 509 | `ablasi, sehingga set uji` | Koma sebelum "sehingga". | `ablasi sehingga set uji` | EYD V, tanda koma |
| 135 | 510 | `galat PTQ didominasi bobot, bukan aktivasi, konsisten dengan temuan` | Frasa "konsisten dengan ..." menggantung tanpa subjek. Pelaku pasif juga perlu "oleh" agar jelas. | `galat PTQ didominasi oleh bobot, bukan oleh aktivasi; hal ini konsisten dengan temuan` | Kelengkapan subjek; kejelasan |
| 136 | 526 | `Rec.\ = pemulihan akurasi uji (pp) bila hanya layer itu FP32.` | Singkatan Inggris "Rec." (*recovery*) dipakai di laporan berbahasa Indonesia. Diganti bersama No. 137. | `Kolom pemulihan berisi kenaikan akurasi uji (pp) bila hanya layer itu FP32.` | Padanan istilah |
| 137 | 532 | `Model & Layer & SQNR (dB) & Rec.\ (pp) \\` | Lanjutan No. 136. | `Model & Layer & SQNR (dB) & Pemulihan (pp) \\` | Padanan istilah |
| 138 | 549 | `hanya 3 channel, sehingga akumulasinya pendek)` | Padanan "kanal" dan koma sebelum "sehingga". | `hanya 3 kanal sehingga akumulasinya pendek)` | EYD V, tanda koma; padanan |
| 139 | 551 | `adalah perbaikan murah pembanding QAT.` | Frasa "perbaikan murah pembanding QAT" kabur. | `merupakan alternatif murah bagi QAT.` | Kejelasan makna |
| 140 | 552 | `keputusan kelas, sehingga SQNR` | Koma sebelum "sehingga". | `keputusan kelas sehingga SQNR` | EYD V, tanda koma |
| 141 | 554 | `\subsection{Perbedaan Backend dan INT8 di GPU}` | Kata asing di judul tidak dimiringkan, padahal di baris 317 dan 558 dimiringkan. | `\subsection{Perbedaan \emph{Backend} dan INT8 di GPU}` | Huruf miring; konsistensi |
| 142 | 555 | `skema yang sama dengan bawaan berbeda.` | Nomina "bawaan" tanpa inti, sehingga frasanya kabur. | `skema yang sama dengan pengaturan bawaan yang berbeda.` | Kelengkapan frasa |
| 143 | 556 | `memakai bobot per tensor` | Dalam kalimat yang sama ditulis "per-channel" lalu "per tensor". | `memakai bobot per-tensor` | Konsistensi istilah |
| 144 | 557 | `8 bit penuh, sehingga lebih dekat dengan skema paper` | Koma sebelum "sehingga", subjek "lebih dekat" tidak jelas, dan kalimat 555--557 lebih dari 35 kata. | `8 bit penuh. Dengan demikian, qnnpack lebih dekat dengan skema paper` | Kalimat efektif; EYD V, tanda koma |
| 145 | 558 | `sebelum dipindah, dan akurasi` | Bentuk baku verba pasifnya adalah "dipindahkan". | `sebelum dipindahkan, dan akurasi` | KBBI VI (afiksasi) |
| 146 | 559 | `tidak tersedia di wheel kami` | Kata asing "wheel" tidak dimiringkan dan tidak jelas merujuk ke apa. | `tidak tersedia di \emph{wheel} PyTorch kami` | Huruf miring; kejelasan |
| 147 | 567 | `Karena itu klaim latensi paper` | Ungkapan penghubung antarkalimat harus diikuti koma. | `Karena itu, klaim latensi paper` | EYD V, tanda koma |
| 148 | 575 | `Claude Code (model Claude Opus 5.5) dalam beberapa agen dengan wilayah file terpisah: analis` | Kalimat tidak berpredikat. "file" juga perlu dibakukan menjadi "berkas". | `Claude Code (model Claude Opus 5.5) dijalankan sebagai beberapa agen dengan wilayah berkas terpisah: analis` | Kelengkapan predikat; KBBI VI |
| 149 | 576 | `paper (\texttt{docs/}), kode (\texttt{src/}, \texttt{results/})` | Rincian tidak sejajar: "analis paper", "kode", "penulis laporan". | `paper (\texttt{docs/}), pengembang kode (\texttt{src/}, \texttt{results/})` | Kesejajaran rincian |
| 150 | 577 | `diperiksa dan dijalankan ulang oleh mahasiswa.` | Rujukan diri tidak konsisten: "mahasiswa" di sini, "kami" di bagian lain (lihat B.3). | `diperiksa dan dijalankan ulang oleh penulis.` | Konsistensi sudut pandang |
| 151 | 579 | `dan Appendix~D paper ke JSON` | Kata asing "Appendix" dipakai. | `dan Lampiran~D paper ke JSON` | Padanan istilah |
| 152 | 582 | `dan makro placeholder yang diisi` | Kata asing tidak dimiringkan. | `dan makro \emph{placeholder} yang diisi` | Huruf miring |
| 153 | 587 | `\emph{Bug, halusinasi, atau kegagalan diam.}` | (a) "Bug" adalah kata asing di dalam teks miring, jadi perlu ditegakkan dengan `\emph` bersarang. (b) "kegagalan diam" adalah terjemahan harfiah dari *silent failure*. | `\emph{\emph{Bug}, halusinasi, atau kegagalan senyap.}` | Huruf miring; hindari anglisisme |
| 154 | 594 | `Klaim (a): QAT per-tensor berubah` | Subjek tidak logis karena yang berubah adalah akurasinya. | `Klaim (a): akurasi QAT per-tensor berubah` | Logika subjek-predikat |
| 155 | 596 | `varian per-tensor, karena bobot per-channel` | Koma sebelum "karena" (anak kalimat setelah induk). | `varian per-tensor karena bobot per-channel` | EYD V, tanda koma |
| 156 | 599 | `variasi antar-run)` | Kata asing setelah bentuk terikat harus dimiringkan. | `variasi antar-\emph{run})` | EYD V, tanda hubung + huruf miring |
| 157 | 612 | `Semua \emph{seed} = 42.` | Tanda "=" dipakai di dalam kalimat prosa. | `Semua \emph{seed} bernilai 42.` | Ragam tulis akademik |
| 158 | 613 | `dijalankan dari akar \texttt{final-project-2/}` | Nomina inti hilang ("akar" apa?). | `dijalankan dari direktori akar \texttt{final-project-2/}` | Kelengkapan frasa |
| 159 | 636 | `\textbf{Kompilasi laporan.} Dari \texttt{report/}:` | Kalimat tanpa predikat. | `\textbf{Kompilasi laporan.} Dari \texttt{report/}, jalankan` | Kelengkapan predikat |
| 160 | 637 | `Untuk menampilkan file dan kunci sumber setiap placeholder,` | Kata "file" belum dibakukan, dan kata asing belum dimiringkan. | `Untuk menampilkan berkas dan kunci sumber setiap \emph{placeholder},` | KBBI VI; huruf miring |
| 161 | 638 | `di preamble.` | Kata asing tidak dimiringkan. | `di \emph{preamble}.` | Huruf miring |
| 162 | 650 | `\caption{Kurva training FP32 dan QAT (loss dan akurasi validasi)` | Kata asing "training" dan "loss" belum dipadankan atau dimiringkan. | `\caption{Kurva pelatihan FP32 dan QAT (\emph{loss} dan akurasi validasi)` | Padanan; huruf miring |
| 163 | 657 | `\caption{Ukuran file model FP32` | Bentuk baku "file" adalah "berkas". | `\caption{Ukuran berkas model FP32` | KBBI VI |

## B. Masalah global dan keputusan glosarium

Terapkan setelah Bagian A.

**B.1 "paper" → "makalah" (67 kemunculan kata utuh, termasuk "Paper" di tabel).** "paper" adalah kata asing yang ditulis tegak
di seluruh laporan. Padanan bakunya "makalah". Ganti kata utuh `paper` → `makalah` dan `Paper` → `Makalah` (regex
`\bpaper\b` / `\bPaper\b`). Jangan ubah `a4paper` di baris 1 (tidak kena karena batas kata). Komentar `%` boleh
diabaikan. Alternatif minimal: biarkan "paper", tetapi cetak miring (`\emph{paper}`) secara konsisten. Pilihan pertama
lebih baik.

**B.2 Glosarium istilah (pilih satu bentuk, pakai konsisten).**

| Konsep | Bentuk yang dipakai | Bentuk yang diganti | Catatan |
|---|---|---|---|
| *layer* | **lapisan** | layer, Layer (20 kemunculan, termasuk judul 514, caption 519/526, tabel 532, TikZ 141/154) | Regex `\blayer\b` → `lapisan`, `\bLayer\b` → `Lapisan`. Jangan ubah nama file atau label. |
| *training* | **pelatihan** | training/Training | Sudah ditangani di Bagian A. Jangan ubah `post-training quantization`, `quantization-aware training`, atau nama file `training_curves`. |
| *channel* (umum) | **kanal** | channel, antar-channel | `antarkanal` ditulis serangkai. `\emph{output channel}` boleh tetap ditulis miring. |
| granularitas | **per-channel / per-tensor** (label skema, tegak, bertanda hubung) | per channel, per tensor | Sesuai singkatan pc/pt di tabel. Di baris 222--224, `\emph{per-channel}` dan `\emph{per-tensor}` boleh tetap miring karena berfungsi sebagai penanda definisi. Sesudahnya, tulis tegak. |
| *fake quantization* | **kuantisasi tersimulasi** di prosa; `\emph{fake-quant}` hanya di label gambar | fake quantization, fake-q. | Kenalkan sekali di baris 114 (No. 26). |
| *speedup* | **percepatan (\emph{speedup})** pada kemunculan pertama, lalu `\emph{speedup}` atau "percepatan" | memberi speedup | Jangan bergantian tanpa pola. Label kolom tabel *Speedup* tetap boleh dipakai. |
| *agreement* | **kecocokan (prediksi) top-1** | kesepakatan, sepakat | No. 69, 118, 125 |
| *gap* | **kesenjangan** (lingkungan); **celah/selisih** (akurasi) | gap, Gap | "celah PTQ--QAT" di baris 294 dan 466 sudah sesuai. |
| *step* | **langkah** | step | |
| *setup* | **pengaturan (eksperimen)** | Setup | |
| *Appendix*, *Sec.* (makalah) | **Lampiran**, **Bagian** | Appendix, Sec. | Laporan sendiri sudah memakai "Subbagian~\ref" dan "Lampiran". |
| *file*, *graph* | **berkas**, **graf** | file, graph | |
| *node* | **simpul** | Node/node (baris 114, 403) | Baris 403 ("node kernel INT8", "Node Q/DQ") belum ada di tabel A. Gantilah dengan `simpul`. |
| *thread* | `\emph{thread}` (selalu miring) | thread tegak | Baris 196, 197, 368, 369, dan 393 ditangani di Bagian A. Opsi `--threads` di blok verbatim tidak diubah. |
| simetrik/asimetrik | **simetris/asimetris** | simetrik, asimetrik | KBBI VI |
| poin persentase | "poin persentase (pp)" pada pemakaian pertama, lalu `\pp` | poin persen | No. 3 |
| batch, epoch, float, int8/uint8 | dibiarkan tegak | | Istilah teknis yang sudah lazim atau nama tipe data. Pemakaiannya sudah konsisten, jadi jangan dimiringkan sebagian saja. |

**B.3 Sudut pandang penulis.** Laporan ditulis satu orang, tetapi memakai "kami" (15 kemunculan: "hasil kami", "hitungan
kami", "lingkungan kami", label tabel "Kami, QAT-pt") dan sekali "mahasiswa" (baris 577). Dalam ragam ilmiah Indonesia,
penulis tunggal lazim memakai "penulis" atau kalimat pasif. Ada dua opsi yang sama-sama sah, asalkan konsisten:
(a) pertahankan "kami" di seluruh laporan dan ganti "mahasiswa" di baris 577 dengan "penulis"; atau (b) ganti "kami"
sesuai konteks: "hasil kami" → "hasil replikasi", "hitungan kami" → "hitungan penulis", "lingkungan kami" →
"lingkungan replikasi", "CPU kami" → "CPU yang dipakai", label tabel "Kami, ..." → "Replikasi, ...". Rekomendasi:
opsi (b) untuk prosa. Label tabel "Kami" boleh dipertahankan karena singkat.

**B.4 Koma sebelum "sehingga" dan "karena".** Ini temuan yang paling sering: 20 kemunculan ", sehingga" dan 4
kemunculan ", karena". Semuanya sudah tercakup di Bagian A. Pengecualian yang sah ada di baris 409 ("..., bukan
replikasi tabel, karena ..."), karena komanya menutup keterangan sisipan. Koma sebelum "padahal" dan "sedangkan" tetap
dipakai (konjungsi koordinatif pertentangan). Di baris 481, koma sebelum "sedangkan" justru belum ada (No. 128).

**B.5 Koma sebelum "dan" yang menghubungkan dua klausa** (baris 178, 246, 413, 558, 581, 584). Pola ini dipengaruhi
bahasa Inggris. EYD V tidak mewajibkan koma di posisi itu, dan koma tersebut sebaiknya dihapus kecuali klausanya
panjang. Sifatnya opsional, jadi tidak dimasukkan ke tabel.

**B.6 Rujukan persamaan.** Gunakan satu format, yaitu `Pers.~(n)` sesuai gaya IEEE: baris 69, 91, dan 253 sudah
memakai `Pers.~(1)--(11)`, tetapi baris 99 `(Pers.~1)`, 104 `(Pers.~4--5)`, 105 `(Pers.~6)`, 106--108, 115 `(Pers.~12)`,
119 `(Pers.~14,`, serta label TikZ 133, 134, dan 136 tanpa tanda kurung. Jika dipilih format dengan kurung, tanda
kurung ganda dapat dihindari dengan menulis "(lihat Pers.~(1))" atau memindahkan rujukan ke dalam kalimat. Baris 198
sudah ditangani (No. 48).

**B.7 Rentang bilangan.** Laporan memakai "--" (en dash) untuk rentang, tetapi baris 190 memakai "s.d.". Sebaiknya
seragamkan ke en dash: `$-$1,4 s.d.\ $-$2,1\pp` → `$-$1,4 hingga $-$2,1\pp`, karena en dash di antara dua bilangan
negatif mudah terbaca sebagai tanda minus.

**B.8 Penomoran klaim.** Klaim diberi label (a), (b), (c), lalu langsung (e) (Tabel I dan Kesimpulan), tanpa (d).
Pembaca akan mencari klaim (d). Jika tidak ada alasan khusus, ubah (e) menjadi (d) di baris 198 dan 597. Jika (d)
memang sengaja dilewati, misalnya klaim yang tidak direplikasi, sebutkan hal itu dalam satu kalimat.

**B.9 Singkatan yang perlu definisi pada pemakaian pertama.** ORT (No. 11), BN (No. 27), LR (No. 37), LSB (No. 49),
AMP (No. 60), DM (No. 96), GEMM (No. 22), serta b1/1T/thr di Tabel V (No. 121). Singkatan yang sudah didefinisikan
dengan baik: PTQ, QAT, EMA, STE, SQNR, QDQ.

**B.10 Hal yang sudah baik.** Koma desimal di teks dan tabel sudah konsisten (76,4; 0,9; 2,19×; `2{,}1` di mode
matematika). Pemisah ribuan memakai titik (45.000; 500.000; 1.400), kecuali No. 94, 95, dan 131. Spasi antara bilangan
dan satuan (ms, GB, dB, MB) sudah benar, dan % ditulis rapat. Penulisan di- dan meN- dengan kata asing (di-\emph{fuse},
mem-\emph{fuse}, ter-\emph{fuse}, di-\emph{fine-tune}) sudah sesuai EYD V. Tidak ada "dimana", "yang mana", "adalah
merupakan", "analisa", atau pemakaian "daripada" yang salah. "Tersebut" dan "hal ini" juga tidak berlebihan. "dkk."
sudah benar. Nama caption "Tabel" dan "Gambar" serta rujukan silang `Tabel~\ref{}` dan `Gambar~\ref{}` sudah konsisten.
