## 4. Hasil dan Pembahasan

### 4.1 Konfigurasi Model dan Gambaran Umum Hasil Pengujian

Evaluasi eksperimental dijalankan mengikuti alur pada Bagian 3 menggunakan protokol *prequential interleaved test-then-train* berukuran 500 sampel per chunk, dengan chunk pertama sebagai fase *warm-up*. Pengujian melibatkan 300 eksekusi independen yang mencakup 10 model, 10 dataset (6 dataset sintetis MOA dan 4 dataset *real-world*), serta 3 *stream seeds*, seluruhnya dijalankan pada perangkat keras dan lingkungan perangkat lunak CPU paralel yang seragam (proses terisolasi tanpa *overhead* PyTorch pada model non-PyTorch) agar perbandingan akurasi, latensi, dan *Peak RAM* berlangsung *apples-to-apples*. Agar perbandingan performa dan efisiensi dapat dibaca secara adil, Tabel 4.1 merangkum konfigurasi inti tiap kelompok model: baseline murni, model hybrid usulan (`+ASP`), dan pembanding *state-of-the-art* (SOTA), termasuk catatan penyelarasan terhadap protokol *chunk-delayed* $S = 500$.

**Tabel 4.1.** Ringkasan Konfigurasi Model Baseline, Hybrid Usulan (`+ASP`), dan SOTA

| Kelompok | Model | Konfigurasi Utama |
|---|---|---|
| **Baseline Murni** | `DT` | *Hoeffding Tree* (*river* 0.22), `grace_period = 100`, `delta = 1e-4`, pembaruan per sampel (`learn_one`), tanpa detektor drift dan tanpa pemangkasan cabang. |
| | `SVM` | *Online Linear SVM* (`SGDClassifier` *scikit-learn*, `loss = "hinge"`, `alpha = 1e-4`), pembaruan `partial_fit` sekali per chunk di atas *OnlineScaler*. |
| | `ANN` | *Online MLP* (`MLPClassifier` *scikit-learn*, 1 *hidden layer* 32 neuron, `adam`, `lr = 0,005`, `max_iter = 1`), pembaruan `partial_fit` sekali per chunk di atas *OnlineScaler*. |
| **Proposed Hybrid** | `DT+ASP`, `SVM+ASP`, `ANN+ASP` | Memakai *base classifier* identik dengan baseline di atas, dibungkus detektor *Multivariate Window CUSUM* ($\omega = 4{,}5$, $\delta_0 = 0{,}3$, $W_h = 10$ chunk, $\theta \ge 3{,}0$) dan modul *Adaptive Sample Processing* (*confidence filtering* $\phi$, augmentasi minoritas SMOTE/jitter $\rho_{abrupt} = 0{,}3$ / $\rho_{gradual} = 0{,}6$ dengan SMOTE/jitter $\sigma = 0{,}02$, serta bobot kelas dinamis $w_c$). |
| **SOTA** | `DACD` | PyTorch `DACDNet` (`BatchNorm1d`, *optional embedding layer* `Linear + ReLU` aktif otomatis untuk dataset fitur biner berdimensi tinggi `LED_abrupt`, `LED_gradual`, dan `Covertype`, 128 unit tersembunyi, `ReLU`, `Dropout = 0,2`), `AdamW` (`lr = 0,001`, `weight_decay = 0,01`), *ReduceLROnPlateau* (`min_lr = 1e-4`), *loss* berbobot kelas CBCE/CCE, **`epochs = 50` per chunk** (`batch_size = 256`), *low-confidence filter* $F$ (10 epoch pada $D'_t$), pemetaan kelas di awal, plus CUSUM mandiri (Qi et al., 2026). |
| | `ARF` | *Adaptive Random Forest* (*river* 0.22, varian ringan `ARF_fast`: **`n_models = 10` pohon**, $\lambda = 6$, `max_features = "sqrt"`, ADWIN $\delta_w = 0{,}01$ / $\delta_d = 0{,}001$) dengan pohon latar belakang otomatis; dievaluasi *chunk-delayed* $S = 500$ (Gomes et al., 2017). |
| | `HAT` | *Hoeffding Adaptive Tree* (*river* 0.22, `HAT-ADWIN`, **`grace_period = 100`, `delta = 1e-4`** diselaraskan dengan baseline `DT` dibanding *default* pustaka `200 / 1e-7`) dengan detektor ADWIN ($\delta = 0{,}002$) pada tiap node; dievaluasi *chunk-delayed* $S = 500$ (Bifet & Gavaldà, 2009). |
| | `BELS` | Kode resmi `sepehrbakhshi/BELS` dengan konfigurasi tetap *BELS2* ($N_1 = 5$, $N_2 = 5$, $N_3 = 50$; *sparse autoencoder* `Enhanced_BLS`, $C = 2^{-30}$, $s = 0{,}8$), ansambel hingga $M_o = 75$ *output layers* + *pool* $M_p = 300$ ($\eta = 0{,}5$), pembaruan mini-chunk tetap $S_c = 50$ di dalam `train_chunk`, seleksi otomatis `preprocess` pada 1.000 sampel awal (tanpa *grid search* penuh `{BELS1..3}` × $S_c \in \{2..50\}$), dan evaluasi *chunk-delayed* $S = 500$ (Bakhshi et al., 2023). |

Rekapitulasi rata-rata dan simpangan baku (*standard deviation*, SD) performa seluruh model lintas 30 run per model disajikan pada Tabel 4.2 dan Gambar 4.1.

**Tabel 4.2.** Rekapitulasi Rata-rata dan Simpangan Baku (SD) Performa 10 Model pada Seluruh 10 Dataset (300 Run)

| Model | Kategori | Akurasi $racc_{eval}$ ± SD (%) | Kappa ± SD | RT ± SD (chunk) | FTDE (%) | Latensi / Chunk (ms) | Peak RAM (MB) | $R_{ALG}$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| DACD | SOTA | 82,95 ± 10,74 | 0,690 ± 0,17 | 0,30 ± 0,24 | 11,6 | 1.216,0 | 389,8 | 13,343 |
| ARF | SOTA | 82,35 ± 12,01 | 0,706 ± 0,16 | 0,33 ± 0,35 | 10,4 | 3.250,8 | 220,8 | 13,287 |
| **ANN+ASP** | **Proposed Hybrid** | **80,90 ± 13,08** | **0,669 ± 0,16** | **0,51 ± 0,40** | **11,5** | **43,7** | **165,9** | **13,011** |
| BELS | SOTA | 80,32 ± 14,53 | 0,651 ± 0,21 | 0,39 ± 0,36 | 12,3 | 1.015,1 | 183,8 | 12,886 |
| ANN | Baseline | 79,93 ± 13,93 | 0,654 ± 0,17 | 0,64 ± 0,53 | 12,0 | 14,7 | 164,8 | 12,829 |
| HAT | SOTA | 79,19 ± 11,36 | 0,679 ± 0,14 | 1,36 ± 2,74 | 12,2 | 1.246,3 | 169,7 | 12,515 |
| **SVM+ASP** | **Proposed Hybrid** | **77,78 ± 13,46** | **0,615 ± 0,17** | **0,74 ± 1,01** | **14,7** | **42,7** | **164,9** | **12,393** |
| DT | Baseline | 77,11 ± 17,62 | 0,636 ± 0,18 | 1,12 ± 1,34 | 12,1 | 698,0 | 189,4 | 12,290 |
| **DT+ASP** | **Proposed Hybrid** | **76,12 ± 17,94** | **0,631 ± 0,18** | **1,37 ± 1,56** | **13,7** | **1.800,9** | **197,5** | **12,138** |
| SVM | Baseline | 72,38 ± 18,17 | 0,552 ± 0,25 | 2,04 ± 4,25 | 15,4 | 16,0 | 164,7 | 10,997 |

![Gambar 4.1: Ringkasan akurasi, resiliensi drift, Kappa, dan efisiensi komputasi 10 model](../image/accuracy_and_resilience_panel.png)

**Gambar 4.1.** Perbandingan lintas 10 model pada dimensi akurasi prequential, resiliensi drift (RT dan FTDE), Cohen's Kappa, serta profil latensi dan penggunaan memori (`accuracy_and_resilience_panel.png`).

Secara keseluruhan, dua SOTA terberat—`DACD` (82,95% ± 10,74%; $R_{ALG} = 13{,}343$) dan `ARF` (82,35% ± 12,01%; $R_{ALG} = 13{,}287$)—menempati dua peringkat pertama. Model usulan **`ANN+ASP`** langsung menyusul di **peringkat ketiga keseluruhan** (80,90% ± 13,08%; $R_{ALG} = 13{,}011$; FTDE 11,5%), melampaui seluruh tiga baseline murni sekaligus mengungguli dua pembanding SOTA resmi: `BELS` (80,32% ± 14,53%; $R_{ALG} = 12{,}886$) dan `HAT` (79,19% ± 11,36%; $R_{ALG} = 12{,}515$, yang melemah di *Kddcup99*). Jika dilihat dari irisan rentang simpangan bakunya, selisih akurasi 1,45–2,05 poin antara `ANN+ASP` dan duo SOTA teratas tergolong jauh lebih kecil dibandingkan variasi kesulitan antar-dataset (±10%–13%), sementara `ANN+ASP` jauh lebih unggul dalam efisiensi latensi dan memori.

---

### 4.2 Pengaruh Integrasi *Adaptive Sample Processing* (Baseline vs Baseline + ASP)

Membandingkan tiap model baseline dengan versi `+ASP`-nya menunjukkan bahwa perubahan angka tidak hanya terlihat pada rata-rata akurasi, tetapi juga pada penyusutan simpangan baku (SD) dan kecepatan pemulihan drift (RT).

Perubahan paling besar terjadi pada **`SVM` → `SVM+ASP`**. Akurasi rata-rata melonjak **+5,40 poin persentase** (72,38% menjadi 77,78%), SD akurasi menyusut tajam sebesar 4,71 poin (dari ±18,17% menjadi ±13,46%), Kappa naik dari 0,552 menjadi 0,615, dan RT turun **64%** dari 2,04 ± 4,25 menjadi 0,74 ± 1,01 chunk dengan tambahan Peak RAM yang nyaris nol (164,7 MB → 164,9 MB). Penyebab utamanya bersifat arsitektural sekaligus implementatif: `SGDClassifier` mendukung penuh parameter `sample_weight` pada `partial_fit`, sehingga ketiga komponen ASP—penyaringan buffer berkeyakinan tinggi ($\phi$), augmentasi kelas minoritas SMOTE/jitter, dan pembobotan dinamis ($w_c$)—bekerja serempak mendorong bidang pemisah linear menyesuaikan konsep baru. Efeknya paling terasa saat kelas sangat tidak seimbang seperti *Kddcup99* (+48,90 poin: 37,36% menjadi 86,26%) dan *Covertype* (+4,27 poin: 62,44% menjadi 66,71%), yang sekaligus menghilangkan keterpurukan ekstrem dan menekan SD secara drastis.

Pada **`ANN` → `ANN+ASP`**, perubahan berlangsung moderat namun sangat konsisten. Akurasi rata-rata meningkat **+0,97 poin persentase** (79,93% menjadi 80,90%; naik di **9 dari 10 dataset**, hanya turun tipis 0,54 poin di *Electricity*), SD akurasi membaik dari ±13,93% menjadi ±13,08%, serta RT memendek **20,3%** dari 0,64 ± 0,53 menjadi 0,51 ± 0,40 chunk dengan Peak RAM tetap hemat (164,8 MB → 165,9 MB). Penambahan sampel historis terfilter dan augmentasi minoritas menjaga bobot MLP lebih cepat menyesuaikan perubahan distribusi, terutama pada *Tree* (+3,05 poin) dan *LED_gradual* (+3,01 poin). Meski demikian, lonjakannya tidak sebesar `SVM+ASP` karena `MLPClassifier.partial_fit` pada *scikit-learn* tidak mendukung parameter `sample_weight`, sehingga komponen pembobotan dinamis $w_c$ belum termanfaatkan pada `ANN+ASP` dan pelatihan tetap terbatas pada `max_iter = 1`.

Sebaliknya, pada **`DT` → `DT+ASP`**, rata-rata akurasi turun sebesar **-0,99 poin persentase** (77,11% menjadi 76,12%) dengan SD lintas dataset yang sedikit melebar (±17,62% menjadi ±17,94%), RT memanjang (1,12 menjadi 1,37 chunk), dan latensi meningkat 2,58 kali lipat (698,0 ms menjadi 1.800,9 ms). Meski ASP sempat menaikkan akurasi di *Tree* (+3,21 poin), *Sea* (+0,37 poin), dan *Kddcup99* (+0,14 poin hingga menjadi yang tertinggi di dataset tersebut), performanya merosot di *Covertype* (-4,49 poin), *LED_gradual* (-4,01 poin), dan *LED_abrupt* (-3,80 poin). Penyebabnya ada tiga: pertama, SMOTE/jitter kontinu menghasilkan nilai pecahan pada atribut biner (44 kolom *one-hot* di *Covertype* dan 24 fitur biner di *LED*) sehingga merusak ambang pemisahan ortogonal *Hoeffding Tree*; kedua, *Hoeffding Tree* murni tidak memiliki pemangkasan cabang otomatis sehingga sampel buffer memperkuat cabang konsep lama; ketiga, pembaruan per sampel (`learn_one`) atas data teraugmentasi menambah beban waktu secara langsung.

---

### 4.3 Performa pada Berbagai Jenis Drift dan Karakteristik Dataset

Rincian rata-rata akurasi prequential pada setiap dataset (rata-rata 3 *stream seeds*) ditampilkan pada Tabel 4.3.

**Tabel 4.3.** Rata-rata Akurasi Prequential ($racc_{eval}$, dalam %) per Dataset

| Dataset | DT | DT+ASP | SVM | SVM+ASP | ANN | ANN+ASP | HAT | ARF | BELS | DACD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LED_abrupt | 58,97 | 55,17 | 68,31 | 68,87 | 68,32 | 69,73 | 67,19 | **71,67** | 69,76 | 71,01 |
| RBFBlips | 91,43 | 90,73 | 97,96 | 97,95 | 94,91 | 95,58 | 95,24 | 97,70 | 98,22 | **98,67** |
| Tree | 45,00 | 48,21 | 55,45 | 55,26 | 55,41 | 58,46 | **74,88** | 65,73 | 54,00 | 65,27 |
| Sea | 84,24 | 84,61 | 81,68 | 80,31 | 87,01 | 87,18 | 86,51 | **88,14** | 87,35 | 87,35 |
| LED_gradual | 56,74 | 52,73 | 66,12 | 66,69 | 63,00 | 66,01 | 65,54 | 68,87 | 66,60 | **69,65** |
| Hyperplane | 86,22 | 86,05 | 86,50 | 87,00 | 90,40 | 90,84 | 85,98 | 84,04 | 90,61 | **92,16** |
| Electricity | 74,89 | 74,83 | 71,41 | 72,90 | 74,27 | 73,73 | 75,87 | 77,73 | 67,86 | **80,51** |
| Weather | **99,07** | 98,62 | 96,54 | 95,82 | 92,32 | 92,75 | 98,44 | 98,21 | 92,51 | 88,24 |
| Kddcup99 | 96,88 | **97,02** | 37,36 | 86,26 | 96,51 | 96,72 | 67,73 | 97,00 | 96,65 | 92,78 |
| Covertype | 77,66 | 73,17 | 62,44 | 66,71 | 77,14 | 78,02 | 74,57 | 74,44 | 79,64 | **83,89** |
| **Rata-rata** | **77,11** | **76,12** | **72,38** | **77,78** | **79,93** | **80,90** | **79,19** | **82,35** | **80,32** | **82,95** |

#### Dataset dengan *Abrupt Drift*

Pada *LED_abrupt*, *RBFBlips*, dan *Tree*, pergantian konsep mendadak memicu penurunan akurasi tajam di titik transisi. Pada *LED_abrupt* (Gambar 4.2), `ANN+ASP` (69,73%) pulih lebih cepat dari `ANN` (68,32%), menempel ketat `BELS` resmi (69,76%), mengungguli `HAT` (67,19%), serta mendekati `DACD` (71,01%) dan `ARF` (71,67%), sementara `DT` dan `DT+ASP` sama-sama merangkak lambat. Pada *RBFBlips*, `SVM+ASP` (97,95%) bersaing ketat dengan `ARF` (97,70%), `BELS` (98,22%), dan `DACD` (98,67%). Pada *Tree* (30 fitur dengan batas keputusan pohon), `HAT` unggul jauh (74,88%) diikuti `ARF` (65,73%) dan `DACD` (65,27%), sementara ASP tetap mengangkat `ANN` (+3,05 poin menjadi 58,46%, melampaui `BELS` 54,00%) dan `DT` (+3,21 poin). Dari sisi konsistensi pengulangan pada 6 dataset sintetis, SD antar-seed `ANN+ASP` (0,03%–0,64%) dan `SVM+ASP` (0,10%–0,22%) sangat kecil, setara `ARF` (0,02%–0,48%) dan `DACD` (0,03%–0,50%), serta jauh lebih stabil dibandingkan `HAT` (hingga 2,52% di *LED_abrupt*), `BELS` (hingga 1,07% di *LED_gradual*), dan `DT`/`DT+ASP` (hingga 3,26%–3,65% di *LED_abrupt*).

![Gambar 4.2: Perbandingan kurva akurasi prequential pada dataset LED_abrupt](../image/plot_LED_abrupt_s1_hybrid_comparison.png)

**Gambar 4.2.** Perbandingan kurva akurasi *head-to-head* antara baseline murni, model hybrid `+ASP`, dan SOTA pada dataset `LED_abrupt` (`plot_LED_abrupt_s1_hybrid_comparison.png`).

#### Dataset dengan *Gradual* dan *Incremental Drift*

Pada *Sea*, *LED_gradual*, dan *Hyperplane*, model berbasis bobot kontinu dan *broad learning* tampil kuat. Pada *LED_gradual*, `ANN+ASP` naik +3,01 poin atas `ANN` (66,01% berbanding 63,00%) sehingga melampaui `HAT` (65,54%) dan menempel ketat `BELS` resmi (66,60%) di bawah `ARF` (68,87%) dan `DACD` (69,65%). Pada *Sea*, `ANN+ASP` (87,18%) nyaris menyamai `DACD` (87,35%) dan `BELS` (87,35%) serta hanya terpaut kurang dari satu poin dari `ARF` (88,14%). Pada *Hyperplane*, `ANN+ASP` mencapai 90,84%—tertinggi kedua di bawah `DACD` (92,16%) dan mengungguli `BELS` resmi (90,61%) maupun seluruh keluarga pohon.

#### Dataset *Real-World*

Pada *Electricity*, `DACD` meraih akurasi tertinggi (80,51%) diikuti `ARF` (77,73%), sementara ASP menaikkan `SVM` (+1,49 poin); sebaliknya `BELS` resmi tercatat di 67,86% karena evaluasi *strict prequential* 500 sampel sekaligus membatasi keunggulan mini-chunk ultra-kecil ($S_c = 2$) yang diandalkan `BELS` pada data harga listrik berautokorelasi tinggi (sejalan dengan analisis sensitivitas $S_c$ pada Bakhshi et al., 2023). Pada *Weather* (96.453 sampel, 192 chunk), keluarga pohon mendominasi di kisaran 98%–99% (`DT` 99,07%), melampaui `ANN+ASP` (92,75%), `BELS` (92,51%), dan `DACD` (88,24%). Kontras terbesar tampak pada dua dataset berukuran besar: di *Kddcup99* (Gambar 4.3), `SVM+ASP` bangkit dari 37,36% menjadi 86,26% (+48,90 poin), `DT+ASP` meraih akurasi tertinggi 97,02% (menang tipis atas `ARF` 97,00%), dan `ANN+ASP` (96,72%) mengungguli `BELS` (96,65%) maupun `DACD` (92,78%); sebaliknya, `HAT` di *river* 0.22 anjlok ke 67,73% karena detektor ADWIN terlalu agresif memangkas cabang serangan saat melintasi blok `normal.` panjang dan terlambat memecah ulang ketika blok serangan berulang (*smurf.*/*neptune.*) kembali muncul. Di *Covertype* (Gambar 4.4), aktifnya *embedding layer* `Linear + ReLU` untuk 44 fitur biner *one-hot* dan *filter* $F$ berbasis chunk terkini mengangkat `DACD` menjadi pemimpin telak (**83,89%**, selaras dengan klaim 84,23% pada Qi et al., 2026), diikuti `BELS` resmi (79,64%), sementara `SVM+ASP` naik +4,27 poin atas `SVM` (66,71% vs 62,44%), dan `ANN+ASP` (78,02%) tetap jauh lebih stabil dibandingkan `HAT` (74,57%) dan `ARF` (74,44%).

![Gambar 4.3: Perbandingan kurva akurasi prequential pada dataset Kddcup99](../image/plot_Kddcup99_s1_hybrid_comparison.png)

**Gambar 4.3.** Perbandingan kurva akurasi *head-to-head* pada dataset `Kddcup99` (`plot_Kddcup99_s1_hybrid_comparison.png`).

![Gambar 4.4: Perbandingan kurva akurasi prequential pada dataset Covertype](../image/plot_Covertype_s1_hybrid_comparison.png)

**Gambar 4.4.** Perbandingan kurva akurasi *head-to-head* pada dataset `Covertype` (`plot_Covertype_s1_hybrid_comparison.png`).

---

### 4.4 Mengapa SOTA Unggul dan Trade-off Efisiensi Komputasi

Keunggulan rata-rata akurasi pada dua SOTA teratas (`DACD` dan `ARF`) berkaitan langsung dengan kompleksitas kapasitas arsitekturnya (Tabel 4.1). `DACD` (82,95% ± 10,74%) memakai jaringan PyTorch dengan 128 unit tersembunyi, `BatchNorm1d`, *embedding layer* `Linear + ReLU` otomatis untuk fitur biner, `Dropout(0,2)`, *loss* berbobot kelas CBCE/CCE yang aktif penuh, penjadwal *learning rate*, *low-confidence filter* $F$ pada distribusi terkini (10 epoch), serta pelatihan berulang **`50 epoch` per chunk**. Kapasitas dan iterasi ini jauh melampaui `ANN+ASP` yang hanya memakai 32 neuron dan 1 pass (`max_iter = 1`) per chunk. Sementara itu, `ARF` (82,35% ± 12,01%) memadukan 10 pohon dengan pohon latar belakang otomatis (ukuran model rata-rata 31,7 MB di memori River). Sebaliknya, model usulan sengaja hanya menggunakan satu *base classifier* ringan tanpa ansambel dan tanpa *subtree pruning*, sehingga masih mampu mengungguli `BELS` (80,32%) dan `HAT` (79,19%), namun tertinggal tipis 1,45–2,05 poin dari `ARF` dan `DACD` terutama pada *Tree* dan *Covertype*.

Namun, keunggulan 1,45–2,05 poin akurasi pada dua SOTA teratas harus dibayar dengan biaya komputasi dan memori yang jauh lebih mahal (Tabel 4.2 dan Gambar 4.1D). Diukur pada rezim eksekusi paralel CPU terisolasi yang seragam, **`ANN+ASP`** hanya memerlukan **43,7 ms/chunk** (inferensi 2,06 $\mu$s/sampel) dan **Peak RAM 165,9 MB** (memori model hanya 0,004 MB):
- **27,8× lebih cepat** sekaligus **57,5% lebih hemat Peak RAM** dibandingkan `DACD` (1.216,0 ms/chunk; 389,8 MB).
- **74,4× lebih cepat** sekaligus **24,9% lebih hemat Peak RAM** dibandingkan `ARF` (3.250,8 ms/chunk; 220,8 MB; inferensi 960,0 $\mu$s/sampel).
- **28,5× lebih cepat** dari `HAT` (1.246,3 ms/chunk; 169,7 MB) dan **23,2× lebih cepat** sekaligus **9,8% lebih hemat RAM** dari `BELS` (1.015,1 ms/chunk; 183,8 MB), sembari meraih akurasi rata-rata lebih tinggi (+1,71 poin atas `HAT` dan +0,58 poin atas `BELS`).

`SVM+ASP` juga sangat ringan (**42,7 ms/chunk**; **Peak RAM 164,9 MB**; **28,5× lebih cepat** & **57,7% lebih hemat RAM** dari `DACD`). Sebaliknya, `DT+ASP` (1.800,9 ms/chunk; 197,5 MB) menjadi kurang ekonomis dibandingkan `HAT` (1.246,3 ms/chunk; 169,7 MB; akurasi +3,08 poin lebih tinggi) karena pembaruan pohon satu per satu atas sampel teraugmentasi.

---

### 4.5 Keterbatasan Eksperimen dan Catatan Evaluasi

Pembacaan hasil eksperimen ini perlu memperhatikan lima batasan teknis:

1. **Keterbatasan wrapper `ANN+ASP`:** `MLPClassifier.partial_fit` pada *scikit-learn* belum menerima parameter `sample_weight` sehingga bobot dinamis $w_c$ belum bekerja pada pembaruan bobot jaringan, sementara proses *confidence filtering* ($\phi$) di dalam wrapper mengevaluasi buffer historis dalam skala fitur mentah sebelum standardisasi `OnlineScaler`.
2. **Sensitivitas CUSUM & fitur biner pada pohon:** Detektor *Multivariate Window CUSUM* ($\omega = 4{,}5$, $\delta_0 = 0{,}3$, $S = 500$) tergolong sangat sensitif sehingga menandai drift pada mayoritas chunk (917 dari 1.162 chunk pada *Covertype* dan 199 dari 200 chunk pada dataset simulasi), yang ikut membebani latensi `DT+ASP` dan `DACD`. Selain itu, augmentasi SMOTE/jitter kontinu belum ramah atribut biner/kategorikal sehingga menurunkan `DT+ASP` di *Covertype* dan *LED*.
3. **Penyelarasan protokol SOTA terhadap paper asli:** Demi keseragaman protokol *chunk-delayed* $S = 500$ lintas seluruh 10 model dan keterkelolaan waktu komputasi 300 run: (a) `ARF` menggunakan varian ringan 10 pohon (`ARF_fast`, *default* River) alih-alih 100 pohon (`ARF100`/`ARF_moderate`) dan dievaluasi *chunk-delayed* $S = 500$ bukan *per-sample*; (b) `HAT` menyetel `grace_period = 100, delta = 1e-4` (diselaraskan dengan baseline `DT`, lebih responsif dari *default* MOA/River `200 / 1e-7`) serta dievaluasi *chunk-delayed* $S = 500$; (c) `BELS` mengunci topologi `BELS2` dan $S_c = 50$ dengan auto-`preprocess` tanpa *grid search* penuh 15 kombinasi `{BELS1..3}` × $S_c \in \{2..50\}$ seperti Bagian IV-B Bakhshi et al. (2023). Seluruh perbedaan ini membuat skor absolut `ARF`, `HAT`, dan `BELS` pada data berautokorelasi tinggi (*Electricity*, *Covertype*) tidak dapat dibandingkan langsung dengan angka protokol *instance-by-instance* atau *mini-chunk* di paper aslinya.
4. **Cakupan ablasi & uji statistik:** Pengujian belum memisahkan kontribusi tiap sub-modul ASP melalui studi ablasi terpisah (*filtering* vs *augmentasi* vs *weighting*). Analisis difokuskan pada rata-rata dan simpangan baku (SD) deskriptif tanpa uji signifikansi statistik formal; pada 4 dataset *real-world*, urutan aliran tetap menyebabkan SD antar-seed bernilai 0,00%, serta *Kddcup99* dan *Covertype* merupakan data statis yang dialirkan berurutan.
5. **Rezim eksekusi paralel CPU:** Seluruh 300 run kini diukur secara seragam pada lingkungan CPU paralel (*worker* terisolasi tanpa kontaminasi *overhead* PyTorch pada model non-PyTorch: 6 *worker* untuk 8 model + `DACD` CPU-only dan 8 *worker* untuk `BELS` NumPy/SciPy), sehingga *Peak RAM* dan perbandingan latensi relatif antar 10 model sudah konsisten; namun angka latensi absolut per chunk (ms) lebih tinggi dibanding eksekusi tunggal *uncontended* atau akselerasi GPU CUDA pada Qi et al. (2026).

Secara keseluruhan, hasil pengujian memperlihatkan bahwa arsitektur *decoupled* berbasis *Adaptive Sample Processing* mampu meningkatkan rata-rata sekaligus menekan simpangan baku model ringan berbasis bobot kontinu (`ANN+ASP` dan `SVM+ASP`)—menempatkan `ANN+ASP` di peringkat ketiga keseluruhan melampaui SOTA resmi `BELS` dan `HAT` serta mendekati duo SOTA berat (`DACD` dan `ARF`) dengan kecepatan **27,8×–74,4× lebih cepat** dan **24,9%–57,5% lebih hemat RAM**—namun belum efektif pada pohon keputusan tanpa penyesuaian fitur kategorikal. Temuan ini menjadi landasan perumusan kesimpulan pada Bagian 5.
