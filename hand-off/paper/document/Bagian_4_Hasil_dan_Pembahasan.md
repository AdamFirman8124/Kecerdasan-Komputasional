## 4. Hasil dan Pembahasan

### 4.1 Konfigurasi Model dan Gambaran Umum Hasil Pengujian

Evaluasi eksperimental dijalankan mengikuti alur pada Bagian 3 menggunakan protokol *prequential interleaved test-then-train* berukuran 500 sampel per chunk, dengan chunk pertama sebagai fase *warm-up*. Pengujian melibatkan 300 eksekusi independen yang mencakup 10 model, 10 dataset (6 dataset sintetis MOA dan 4 dataset *real-world*), serta 3 *stream seeds*. Agar perbandingan performa dan efisiensi dapat dibaca secara adil, Tabel 4.1 merangkum konfigurasi inti tiap kelompok model: baseline murni, model hybrid usulan (`+ASP`), dan pembanding *state-of-the-art* (SOTA), termasuk catatan penyelarasan terhadap protokol *chunk-delayed* $S = 500$.

**Tabel 4.1.** Ringkasan Konfigurasi Model Baseline, Hybrid Usulan (`+ASP`), dan SOTA

| Kelompok | Model | Konfigurasi Utama |
|---|---|---|
| **Baseline Murni** | `DT` | *Hoeffding Tree* (*river*), `grace_period = 100`, `delta = 1e-4`, pembaruan per sampel (`learn_one`), tanpa detektor drift dan tanpa pemangkasan cabang. |
| | `SVM` | *Online Linear SVM* (`SGDClassifier` *scikit-learn*, `loss = "hinge"`, `alpha = 1e-4`), pembaruan `partial_fit` sekali per chunk di atas *OnlineScaler*. |
| | `ANN` | *Online MLP* (`MLPClassifier` *scikit-learn*, 1 *hidden layer* 32 neuron, `adam`, `lr = 0,005`, `max_iter = 1`), pembaruan `partial_fit` sekali per chunk di atas *OnlineScaler*. |
| **Proposed Hybrid** | `DT+ASP`, `SVM+ASP`, `ANN+ASP` | Memakai *base classifier* identik dengan baseline di atas, dibungkus detektor *Multivariate Window CUSUM* ($\omega = 4{,}5$, $\delta_0 = 0{,}3$, $W_h = 10$ chunk, $\theta \ge 3{,}0$) dan modul *Adaptive Sample Processing* (*confidence filtering* $\phi$, augmentasi minoritas SMOTE/jitter $\rho_{abrupt} = 0{,}3$ / $\rho_{gradual} = 0{,}6$ dengan SMOTE/jitter $\sigma = 0{,}02$, serta bobot kelas dinamis $w_c$). |
| **SOTA** | `DACD` | PyTorch `DACDNet` (`BatchNorm1d`, *optional embedding layer* `Linear + ReLU` aktif otomatis untuk dataset fitur biner berdimensi tinggi `LED_abrupt`, `LED_gradual`, dan `Covertype`, 128 unit tersembunyi, `ReLU`, `Dropout = 0,2`), `AdamW` (`lr = 0,001`, `weight_decay = 0,01`), *ReduceLROnPlateau* (`min_lr = 1e-4`), *loss* berbobot kelas CBCE/CCE, **`epochs = 50` per chunk** (`batch_size = 256`), *low-confidence filter* $F$ (10 epoch pada $D'_t$), pemetaan kelas di awal, plus CUSUM mandiri (Qi et al., 2026). |
| | `ARF` | *Adaptive Random Forest* (*river*, varian ringan `ARF_fast`: **`n_models = 10` pohon**, $\lambda = 6$, `max_features = "sqrt"`, ADWIN $\delta_w = 0{,}01$ / $\delta_d = 0{,}001$) dengan pohon latar belakang otomatis; dievaluasi *chunk-delayed* $S = 500$ (Gomes et al., 2017). |
| | `HAT` | *Hoeffding Adaptive Tree* (*river*, `HAT-ADWIN`, **`grace_period = 100`, `delta = 1e-4`** diselaraskan dengan baseline `DT` dibanding *default* pustaka `200 / 1e-7`) dengan detektor ADWIN ($\delta = 0{,}002$) pada tiap node; dievaluasi *chunk-delayed* $S = 500$ (Bifet & Gavaldà, 2009). |
| | `BELS` | Kode resmi `sepehrbakhshi/BELS` dengan konfigurasi tetap *BELS2* ($N_1 = 5$, $N_2 = 5$, $N_3 = 50$; *sparse autoencoder* `Enhanced_BLS`, $C = 2^{-30}$, $s = 0{,}8$), ansambel hingga $M_o = 75$ *output layers* + *pool* $M_p = 300$ ($\eta = 0{,}5$), pembaruan mini-chunk tetap $S_c = 50$ di dalam `train_chunk`, seleksi otomatis `preprocess` pada 1.000 sampel awal (tanpa *grid search* penuh `{BELS1..3}` × $S_c \in \{2..50\}$), dan evaluasi *chunk-delayed* $S = 500$ (Bakhshi et al., 2023). |

Rekapitulasi rata-rata dan simpangan baku (*standard deviation*, SD) performa seluruh model lintas 30 run per model disajikan pada Tabel 4.2 dan Gambar 4.1.

**Tabel 4.2.** Rekapitulasi Rata-rata dan Simpangan Baku (SD) Performa 10 Model pada Seluruh 10 Dataset (300 Run)

| Model | Kategori | Akurasi $racc_{eval}$ ± SD (%) | Kappa ± SD | RT ± SD (chunk) | FTDE (%) | Latensi / Chunk (ms) | Peak RAM (MB) | $R_{ALG}$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| DACD | SOTA | 82,95 ± 10,74 | 0,690 ± 0,17 | 0,30 ± 0,24 | 11,6 | 1.216,0 | 389,8 | 13,290 |
| ARF | SOTA | 82,15 ± 12,25 | 0,703 ± 0,17 | 0,39 ± 0,45 | 10,9 | 370,1 | 1.130,1 | 13,190 |
| HAT | SOTA | 81,99 ± 11,72 | 0,704 ± 0,15 | 0,47 ± 0,42 | 12,3 | 96,9 | 1.186,8 | 13,219 |
| **ANN+ASP** | **Proposed Hybrid** | **80,90 ± 13,08** | **0,669 ± 0,16** | **0,50 ± 0,39** | **11,5** | **11,7** | **1.151,1** | **12,959** |
| BELS | SOTA | 80,32 ± 14,53 | 0,651 ± 0,21 | 0,39 ± 0,36 | 12,3 | 1.015,1 | 183,8 | 12,835 |
| ANN | Baseline | 79,91 ± 13,94 | 0,654 ± 0,17 | 0,64 ± 0,53 | 11,8 | 8,2 | 1.082,6 | 12,777 |
| **SVM+ASP** | **Proposed Hybrid** | **78,25 ± 13,13** | **0,622 ± 0,16** | **0,63 ± 0,82** | **14,5** | **11,3** | **1.076,6** | **12,414** |
| DT | Baseline | 77,08 ± 17,65 | 0,637 ± 0,18 | 1,12 ± 1,36 | 11,9 | 53,9 | 1.287,2 | 12,248 |
| **DT+ASP** | **Proposed Hybrid** | **76,79 ± 17,51** | **0,640 ± 0,18** | **1,23 ± 1,43** | **12,9** | **231,2** | **1.383,6** | **12,232** |
| SVM | Baseline | 72,20 ± 18,28 | 0,550 ± 0,25 | 1,86 ± 4,18 | 15,3 | 7,9 | 1.136,4 | 10,908 |

![Gambar 4.1: Ringkasan akurasi, resiliensi drift, Kappa, dan efisiensi komputasi 10 model](../image/accuracy_and_resilience_panel.png)

**Gambar 4.1.** Perbandingan lintas 10 model pada dimensi akurasi prequential, resiliensi drift (RT dan FTDE), Cohen's Kappa, serta profil latensi dan penggunaan memori (`accuracy_and_resilience_panel.png`).

Secara keseluruhan, tiga SOTA teratas—`DACD` (82,95% ± 10,74%), `ARF` (82,15% ± 12,25%), dan `HAT` (81,99% ± 11,72%)—menempati tiga peringkat pertama dengan sebaran akurasi antar-dataset yang paling sempit. Model usulan **`ANN+ASP`** menyusul tepat di posisi keempat (80,90% ± 13,08%; $R_{ALG} = 12{,}959$; FTDE 11,5%), melampaui seluruh baseline murni serta mengungguli implementasi resmi SOTA `BELS` (80,32% ± 14,53%; $R_{ALG} = 12{,}835$) baik dari sisi rata-rata maupun stabilitas SD. Jika dilihat dari irisan rentang simpangan bakunya, selisih akurasi 1,09–2,05 poin antara `ANN+ASP` dan tiga SOTA teratas tergolong jauh lebih kecil dibandingkan variasi kesulitan antar-dataset (±10%–13%).

---

### 4.2 Pengaruh Integrasi *Adaptive Sample Processing* (Baseline vs Baseline + ASP)

Membandingkan tiap model baseline dengan versi `+ASP`-nya menunjukkan bahwa perubahan angka tidak hanya terlihat pada rata-rata akurasi, tetapi juga pada penyusutan simpangan baku (SD) dan kecepatan pemulihan drift (RT).

Perubahan paling besar terjadi pada **`SVM` → `SVM+ASP`**. Akurasi rata-rata melonjak **+6,05 poin persentase** (72,20% menjadi 78,25%), SD akurasi menyusut tajam sebesar 5,15 poin (dari ±18,28% menjadi ±13,13%), Kappa naik dari 0,550 menjadi 0,622, dan RT turun dari 1,86 ± 4,18 menjadi 0,63 ± 0,82 chunk. Penyebab utamanya bersifat arsitektural sekaligus implementatif: `SGDClassifier` mendukung penuh parameter `sample_weight` pada `partial_fit`, sehingga ketiga komponen ASP—penyaringan buffer berkeyakinan tinggi ($\phi$), augmentasi kelas minoritas SMOTE/jitter, dan pembobotan dinamis ($w_c$)—bekerja serempak mendorong bidang pemisah linear menyesuaikan konsep baru. Efeknya paling terasa saat kelas sangat tidak seimbang seperti *Kddcup99* (+48,90 poin: 37,36% menjadi 86,26%) dan *Covertype* (+10,79 poin: 60,64% menjadi 71,43%), yang sekaligus menghilangkan keterpurukan ekstrem dan menekan SD secara drastis.

Pada **`ANN` → `ANN+ASP`**, perubahan berlangsung lebih moderat namun konsisten. Akurasi rata-rata meningkat **+0,99 poin persentase** (79,91% menjadi 80,90%; naik di 9 dari 10 dataset, hanya turun tipis 0,54 poin di *Electricity*), SD akurasi membaik dari ±13,94% menjadi ±13,08%, serta RT memendek dari 0,64 ± 0,53 menjadi 0,50 ± 0,39 chunk. Penambahan sampel historis terfilter dan augmentasi minoritas menjaga bobot MLP lebih cepat menyesuaikan perubahan distribusi, terutama pada *Tree* (+3,05 poin) dan *LED_gradual* (+3,01 poin). Meski demikian, lonjakannya tidak sebesar `SVM+ASP` karena `MLPClassifier.partial_fit` pada *scikit-learn* tidak mendukung parameter `sample_weight`, sehingga komponen pembobotan dinamis $w_c$ belum termanfaatkan pada `ANN+ASP` dan pelatihan tetap terbatas pada `max_iter = 1`.

Sebaliknya, pada **`DT` → `DT+ASP`**, rata-rata akurasi turun tipis sebesar **-0,29 poin persentase** (77,08% menjadi 76,79%) dengan SD lintas dataset yang nyaris tetap (±17,65% vs ±17,51%), RT sedikit memanjang (1,12 menjadi 1,23 chunk), dan latensi melonjak lebih dari 4 kali lipat (53,9 ms menjadi 231,2 ms). Meski ASP sempat menaikkan akurasi di *Tree* (+3,15 poin) dan *Kddcup99* (+1,26 poin), performanya merosot di *Covertype* (-3,36 poin) dan *LED_abrupt* (-1,98 poin). Penyebabnya ada tiga: pertama, SMOTE/jitter kontinu menghasilkan nilai pecahan pada 44 atribut biner *one-hot* di *Covertype* sehingga merusak ambang pemisahan ortogonal *Hoeffding Tree*; kedua, *Hoeffding Tree* murni tidak memiliki pemangkasan cabang otomatis sehingga sampel buffer memperkuat cabang konsep lama; ketiga, pembaruan per sampel (`learn_one`) atas data teraugmentasi menambah beban waktu secara langsung.

---

### 4.3 Performa pada Berbagai Jenis Drift dan Karakteristik Dataset

Rincian rata-rata akurasi prequential pada setiap dataset (rata-rata 3 *stream seeds*) ditampilkan pada Tabel 4.3.

**Tabel 4.3.** Rata-rata Akurasi Prequential ($racc_{eval}$, dalam %) per Dataset

| Dataset | DT | DT+ASP | SVM | SVM+ASP | ANN | ANN+ASP | HAT | ARF | BELS | DACD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LED_abrupt | 58,84 | 56,86 | 68,31 | 68,87 | 68,32 | 69,73 | 67,71 | **71,57** | 69,76 | 71,01 |
| RBFBlips | 91,44 | 90,54 | 97,96 | 97,95 | 94,91 | 95,58 | 95,24 | 97,73 | 98,22 | **98,67** |
| Tree | 45,03 | 48,18 | 55,45 | 55,26 | 55,41 | 58,46 | **74,65** | 64,85 | 54,00 | 65,27 |
| Sea | 84,30 | 84,64 | 81,68 | 80,31 | 87,01 | 87,18 | 86,24 | **88,18** | 87,35 | 87,35 |
| LED_gradual | 56,68 | 55,20 | 66,12 | 66,69 | 63,00 | 66,01 | 65,21 | 68,58 | 66,60 | **69,65** |
| Hyperplane | 86,21 | 85,98 | 86,50 | 87,00 | 90,40 | 90,84 | 85,76 | 83,79 | 90,61 | **92,16** |
| Electricity | 74,63 | 75,33 | 71,41 | 72,90 | 74,27 | 73,73 | 75,72 | 77,88 | 67,86 | **80,51** |
| Weather | **99,07** | 98,66 | 96,54 | 95,82 | 92,32 | 92,75 | 98,49 | 98,32 | 92,51 | 88,24 |
| Kddcup99 | 96,92 | **98,18** | 37,36 | 86,26 | 96,51 | 96,72 | 96,39 | 96,98 | 96,65 | 92,78 |
| Covertype | 77,70 | 74,34 | 60,64 | 71,43 | 76,96 | 78,02 | 74,47 | 73,61 | 79,64 | **83,89** |
| **Rata-rata** | **77,08** | **76,79** | **72,20** | **78,25** | **79,91** | **80,90** | **81,99** | **82,15** | **80,32** | **82,95** |

#### Dataset dengan *Abrupt Drift*

Pada *LED_abrupt*, *RBFBlips*, dan *Tree*, pergantian konsep mendadak memicu penurunan akurasi tajam di titik transisi. Pada *LED_abrupt* (Gambar 4.2), `ANN+ASP` (69,73%) pulih lebih cepat dari `ANN` (68,32%), menempel ketat `BELS` resmi (69,76%), dan mendekati `DACD` (71,01%) serta `ARF` (71,57%), sementara `DT` dan `DT+ASP` sama-sama merangkak lambat. Pada *RBFBlips*, `SVM+ASP` (97,95%) bersaing ketat dengan `ARF` (97,73%), `BELS` (98,22%), dan `DACD` (98,67%). Pada *Tree* (30 fitur dengan batas keputusan pohon), `HAT` unggul jauh (74,65%) diikuti `DACD` (65,27%) dan `ARF` (64,85%), sementara ASP tetap mengangkat `ANN` (+3,05 poin menjadi 58,46%, melampaui `BELS` 54,00%) dan `DT` (+3,15 poin). Dari sisi konsistensi pengulangan pada 6 dataset sintetis, SD antar-seed `ANN+ASP` (0,03%–0,64%) dan `SVM+ASP` (0,10%–0,22%) sangat kecil, setara `DACD` (0,03%–0,50%) dan jauh lebih stabil dibandingkan `HAT` (hingga 2,06% di *LED_gradual*), `BELS` (hingga 1,07% di *LED_gradual*), dan `DT` (hingga 3,32% di *LED_abrupt*, yang menyusut menjadi 0,63% pada `DT+ASP`).

![Gambar 4.2: Perbandingan kurva akurasi prequential pada dataset LED_abrupt](../image/plot_LED_abrupt_s1_hybrid_comparison.png)

**Gambar 4.2.** Perbandingan kurva akurasi *head-to-head* antara baseline murni, model hybrid `+ASP`, dan SOTA pada dataset `LED_abrupt` (`plot_LED_abrupt_s1_hybrid_comparison.png`).

#### Dataset dengan *Gradual* dan *Incremental Drift*

Pada *Sea*, *LED_gradual*, dan *Hyperplane*, model berbasis bobot kontinu dan *broad learning* tampil kuat. Pada *LED_gradual*, `ANN+ASP` naik +3,01 poin atas `ANN` (66,01% berbanding 63,00%) sehingga melampaui `HAT` (65,21%) dan menempel ketat `BELS` resmi (66,60%) di bawah `ARF` (68,58%) dan `DACD` (69,65%). Pada *Sea*, `ANN+ASP` (87,18%) nyaris menyamai `DACD` (87,35%) dan `BELS` (87,35%) serta hanya terpaut satu poin dari `ARF` (88,18%). Pada *Hyperplane*, `ANN+ASP` mencapai 90,84%—tertinggi kedua di bawah `DACD` (92,16%) dan mengungguli `BELS` resmi (90,61%) maupun seluruh keluarga pohon.

#### Dataset *Real-World*

Pada *Electricity*, `DACD` meraih akurasi tertinggi (80,51%) diikuti `ARF` (77,88%), sementara ASP menaikkan `SVM` (+1,49 poin) dan `DT` (+0,70 poin); sebaliknya `BELS` resmi tercatat di 67,86% karena evaluasi *strict prequential* 500 sampel sekaligus membatasi keunggulan mini-chunk ultra-kecil ($S_c = 2$) yang diandalkan `BELS` pada data harga listrik berautokorelasi tinggi (sejalan dengan analisis sensitivitas $S_c$ pada Bakhshi et al., 2023). Pada *Weather* (96.453 sampel, 192 chunk), keluarga pohon mendominasi di kisaran 98%–99% (`DT` 99,07%), melampaui `ANN+ASP` (92,75%), `BELS` (92,51%), dan `DACD` (88,24%). Kontras terbesar tampak pada dua dataset berukuran besar: di *Kddcup99* (Gambar 4.3), `SVM+ASP` bangkit dari 37,36% menjadi 86,26% (+48,90 poin), `DT+ASP` meraih akurasi tertinggi 98,18%, dan `ANN+ASP` (96,72%) mengungguli `BELS` (96,65%) maupun `DACD` (92,78%). Di *Covertype* (Gambar 4.4), aktifnya *embedding layer* `Linear + ReLU` untuk 44 fitur biner *one-hot* dan *filter* $F$ berbasis chunk terkini mengangkat `DACD` menjadi pemimpin telak (**83,89%**, selaras dengan klaim 84,23% pada Qi et al., 2026), diikuti `BELS` resmi (79,64%), sementara `SVM+ASP` melonjak +10,79 poin atas `SVM` (71,43% vs 60,64%), dan `ANN+ASP` (78,02%) tetap lebih stabil dibandingkan `ARF` (73,61%) dan `HAT` (74,47%).

![Gambar 4.3: Perbandingan kurva akurasi prequential pada dataset Kddcup99](../image/plot_Kddcup99_s1_hybrid_comparison.png)

**Gambar 4.3.** Perbandingan kurva akurasi *head-to-head* pada dataset `Kddcup99` (`plot_Kddcup99_s1_hybrid_comparison.png`).

![Gambar 4.4: Perbandingan kurva akurasi prequential pada dataset Covertype](../image/plot_Covertype_s1_hybrid_comparison.png)

**Gambar 4.4.** Perbandingan kurva akurasi *head-to-head* pada dataset `Covertype` (`plot_Covertype_s1_hybrid_comparison.png`).

---

### 4.4 Mengapa SOTA Unggul dan Trade-off Efisiensi Komputasi

Keunggulan rata-rata akurasi dan SD yang lebih kecil pada tiga SOTA teratas (`DACD`, `ARF`, dan `HAT`) berkaitan langsung dengan kompleksitas konfigurasi arsitekturnya (Tabel 4.1). `DACD` (82,95% ± 10,74%) memakai jaringan PyTorch dengan 128 unit tersembunyi, `BatchNorm1d`, *embedding layer* `Linear + ReLU` otomatis untuk fitur biner, `Dropout(0,2)`, *loss* berbobot kelas CBCE/CCE yang aktif penuh, penjadwal *learning rate*, *low-confidence filter* $F$ pada distribusi terkini (10 epoch), serta pelatihan berulang **`50 epoch` per chunk**. Kapasitas dan iterasi ini jauh melampaui `ANN+ASP` yang hanya memakai 32 neuron dan 1 pass (`max_iter = 1`) per chunk. Sementara itu, `ARF` (82,15% ± 12,25%) memadukan 10 pohon dengan pohon latar belakang otomatis, dan `HAT` (81,99% ± 11,72%) memasang detektor ADWIN di tiap node untuk memangkas cabang usang. Sebaliknya, model usulan sengaja hanya menggunakan satu *base classifier* ringan tanpa ansambel dan tanpa *subtree pruning*, sehingga tertinggal terutama pada dataset berbatas pohon kompleks seperti *Tree* dan fitur biner berdimensi tinggi seperti *Covertype*.

Namun, keunggulan 1,09–2,05 poin akurasi pada tiga SOTA teratas harus dibayar dengan biaya komputasi yang jauh lebih mahal (Tabel 4.2 dan Gambar 4.1D). `ANN+ASP` hanya memerlukan **11,7 ms/chunk** (inferensi 0,72 $\mu$s/sampel)—sekitar **31,6× lebih cepat** dibandingkan `ARF` (370,1 ms/chunk; inferensi 90,71 $\mu$s/sampel) dan **8,3× lebih cepat** dibandingkan `HAT` (96,9 ms/chunk). Terhadap `DACD` lengkap (*auto-embedding* + *filter* $F$ + 50 epoch, 1.216,0 ms/chunk pada eksekusi paralel CPU 6 *worker*) dan implementasi resmi `BELS` (1.015,1 ms/chunk pada pemrosesan paralel 10 mini-chunk × 50 dengan hingga 75 *output layers* dan *pool* 300 learner, atau ~149 ms/chunk saat eksekusi tunggal *uncontended*), `ANN+ASP` jauh lebih responsif (**~104×** terhadap `DACD` CPU dan **~87×** terhadap `BELS`) serta lebih akurat dari `BELS` (+0,58 poin). `SVM+ASP` juga sangat ringan (11,3 ms/chunk; inferensi 0,56 $\mu$s/sampel). Sebaliknya, `DT+ASP` (231,2 ms/chunk; 1.383,6 MB) menjadi kurang efisien dibandingkan `HAT` karena pembaruan pohon satu per satu atas sampel teraugmentasi.

---

### 4.5 Keterbatasan Eksperimen dan Catatan Evaluasi

Pembacaan hasil eksperimen ini perlu memperhatikan lima batasan teknis:

1. **Keterbatasan wrapper `ANN+ASP`:** `MLPClassifier.partial_fit` pada *scikit-learn* belum menerima parameter `sample_weight` sehingga bobot dinamis $w_c$ belum bekerja pada pembaruan bobot jaringan, sementara proses *confidence filtering* ($\phi$) di dalam wrapper mengevaluasi buffer historis dalam skala fitur mentah sebelum standardisasi `OnlineScaler`.
2. **Sensitivitas CUSUM & fitur biner pada pohon:** Detektor *Multivariate Window CUSUM* ($\omega = 4{,}5$, $\delta_0 = 0{,}3$, $S = 500$) tergolong sangat sensitif sehingga menandai drift pada mayoritas chunk (917 dari 1.162 chunk pada *Covertype* dan 199 dari 200 chunk pada dataset simulasi), yang ikut membebani latensi `DT+ASP` dan `DACD`. Selain itu, augmentasi SMOTE/jitter kontinu belum ramah atribut biner/kategorikal sehingga menurunkan `DT+ASP` di *Covertype*.
3. **Penyelarasan protokol SOTA terhadap paper asli:** Demi keseragaman protokol *chunk-delayed* $S = 500$ lintas seluruh 10 model dan keterkelolaan waktu komputasi 300 run: (a) `ARF` menggunakan varian ringan 10 pohon (`ARF_fast`, *default* River) alih-alih 100 pohon (`ARF100`/`ARF_moderate`) dan dievaluasi *chunk-delayed* $S = 500$ bukan *per-sample*; (b) `HAT` menyetel `grace_period = 100, delta = 1e-4` (diselaraskan dengan baseline `DT`, lebih responsif dari *default* MOA/River `200 / 1e-7`) serta dievaluasi *chunk-delayed* $S = 500$; (c) `BELS` mengunci topologi `BELS2` dan $S_c = 50$ dengan auto-`preprocess` tanpa *grid search* penuh 15 kombinasi `{BELS1..3}` × $S_c \in \{2..50\}$ seperti Bagian IV-B Bakhshi et al. (2023). Seluruh perbedaan ini membuat skor absolut `ARF`, `HAT`, dan `BELS` pada data berautokorelasi tinggi (*Electricity*, *Covertype*) tidak dapat dibandingkan langsung dengan angka protokol *instance-by-instance* atau *mini-chunk* di paper aslinya.
4. **Cakupan ablasi & uji statistik:** Pengujian belum memisahkan kontribusi tiap sub-modul ASP melalui studi ablasi terpisah (*filtering* vs *augmentasi* vs *weighting*). Analisis difokuskan pada rata-rata dan simpangan baku (SD) deskriptif tanpa uji signifikansi statistik formal; pada 4 dataset *real-world*, urutan aliran tetap menyebabkan SD antar-seed bernilai 0,00%, serta *Kddcup99* dan *Covertype* merupakan data statis yang dialirkan berurutan.
5. **Heterogenitas *runtime* pengukuran Peak RAM & latensi:** *Peak RAM* berbasis RSS proses Python masih mencakup *overhead* pustaka dan rezim eksekusi: 8 model awal (`DT`, `DT+ASP`, `SVM`, `SVM+ASP`, `ANN`, `ANN+ASP`, `HAT`, `ARF`) dijalankan saat *runtime* PyTorch CUDA termuat di memori (~1,08–1,38 GB), 30 run resmi `BELS` dijalankan murni NumPy/SciPy (183,8 MB; paralel 8 *worker* CPU), sedangkan 30 run revisi `DACD` dijalankan pada *runtime* PyTorch CPU-only (389,8 MB; paralel 6 *worker*, 1 *thread*/worker, latensi 1.216,0 ms/chunk—berbeda dari eksekusi GPU CUDA tunggal pada Qi et al., 2026).

Secara keseluruhan, hasil pengujian memperlihatkan bahwa arsitektur *decoupled* berbasis *Adaptive Sample Processing* mampu meningkatkan rata-rata sekaligus menekan simpangan baku model ringan berbasis bobot kontinu (`ANN+ASP` dan `SVM+ASP`) hingga melampaui SOTA resmi `BELS` dan mendekati trio SOTA berat (`DACD`, `ARF`, `HAT`) pada biaya latensi jauh lebih rendah, namun belum efektif pada pohon keputusan tanpa penyesuaian fitur kategorikal. Temuan ini menjadi landasan perumusan kesimpulan pada Bagian 5.
