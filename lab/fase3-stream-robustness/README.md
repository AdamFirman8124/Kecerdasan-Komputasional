# FASE 3: Uji Ketahanan Aliran Data Multi-Seed Generator (Data Stream Stochasticity & Generalizability Evaluation)
**Algoritma DACD (Dynamic Adaptive Concept Drift)**
*Paper Rujukan: Hui Qi, Chang Liu, Xiaobo Qi, Ying Shi, Gaoxia Jiang, Applied Intelligence, 2026 (s10489-026-07520-7)*

---

## 1. Eksekutif Ringkasan & Latar Belakang

Setelah membuktikan stabilitas reproduksibilitas bobot model internal (*Model Stochasticity*) pada **Fase 2** (10 internal random seeds), **Fase 3** beralih menguji aspek fundamental kedua dari keandalan model streaming: **Ketahanan terhadap Keacakan Aliran Data (*Data Stream Stochasticity & Sequence Generalizability*)**.

Tujuan utama Fase 3 adalah:
1. Menguji apakah detektor **Multivariate Window CUSUM** ($\omega = 4.5, \delta_0 \in \{0.1, 0.3\}, W_h = 10, |J_d| \ge D/3$) dan mekanisme **Adaptive Sample Processing (ASP)** pada DACD benar-benar robust dan mampu menggeneralisasi, ataukah mengalami *overfitting* pada satu realisasi urutan stream tertentu.
2. Membangkitkan **5 variasi seed aliran data stream independen** untuk ke-6 dataset sintetis benchmark menggunakan kerangka kerja resmi **MOA (Massive Online Analysis)**.
3. Mengukur 20+ metrik granular yang mencakup:
   - **Prequential Interleaved Test-then-Train Accuracy ($Avgracc_{eval}$)** dengan interval kepercayaan 95% ($95\%\text{ CI}$) serta **Final Cumulative Accuracy ($Fincacc$)**.
   - **Cohen's Kappa Agreement ($\kappa$)** pada evaluasi chunk dan kumulatif stream.
   - **Concept Drift Recovery Time ($RT$)** dalam satuan chunk ($S=500$) dan jumlah sampel hingga akurasi kembali ke $\ge 95\%$ baseline.
   - **Degradation Episodes Profiling** (jumlah episode penurunan performa $> 5\%$, rata-rata durasi episode, dan kedalaman maksimum degradasi).
   - **Execution Latency Profiling** (Inference $\mu s/\text{sample}$, Drift Detection $ms/\text{chunk}$, Adaptation Training $ms/\text{chunk}$, dan $p95$ total latency).
   - **Memory Footprint Profiling** (Parameter PyTorch DACDNet MB, Buffer Historis $W_h$ MB, Peak RAM MB via `psutil`, dan Peak GPU VRAM MB via `torch.cuda`).
4. Membandingkan performa rata-rata multi-seed stream terhadap nilai kanonik **Tabel 2 Paper Qi et al. (2026)** dan melakukan uji signifikansi statistik (*One-Sample Student's t-test*).

---

## 2. Metodologi & Spesifikasi Generator Aliran Data Multi-Seed

Sebanyak **30 aliran data stream independen** (6 dataset $\times$ 5 stream seeds) dibangkitkan secara deterministik menggunakan *stream generator* resmi MOA dengan spesifikasi 100.000 sampel ($T = 200$ chunk @ $S = 500$ sampel):

| Dataset | Fitur ($D$) | Kelas ($C$) | Tipe Drift | Titik Konsep Drift ($p$) & Lebar ($w$) | Parameter MOA Stream per Seed $s \in \{1, 2, 3, 4, 5\}$ |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Sea** | 3 | 2 | Gradual | $p \in \{25k, 50k, 75k\}, w=2500$ | `SEAGenerator`: fungsi $f \in \{1,2,3,4\}$, instance seed $i_k = 10(s-1) + k$, drift seed $r_k = 10(s-1) + k$ |
| **LED_abrupt** | 24 | 10 | Abrupt | $p = 50k, w=1$ | `LEDGeneratorDrift`: $d=0 \to d=7$, instance seed $i_1, i_2 = 10(s-1) + \{1, 2\}$, drift seed $r_1 = s$ |
| **LED_gradual** | 24 | 10 | Gradual | $p \in \{25k, 50k, 75k\}, w=2500$ | `LEDGeneratorDrift`: $d \in \{0, 7, 1, 7\}$, instance seed $i_k = 10(s-1) + k$, drift seed $r_k = 10(s-1) + k$ |
| **RBFBlips** | 20 | 4 | Abrupt | $p \in \{25k, 50k, 75k\}, w=1$ | `RandomRBFGenerator`: 10 sentroid, model seed $r \in \{1,2,3,4\}$, instance seed $i_k = 10(s-1) + k$ |
| **Hyperplane**| 10 | 2 | Incremental | $t=0.001, k=2$ | `HyperplaneGenerator`: $a=10, c=2, k=2, t=0.001$, instance seed $i_1 = 10(s-1) + 1$ |
| **Tree** | 30 | 10 | Abrupt | $p \in \{25k, 50k, 75k\}, w=1$ | `RandomTreeGenerator`: 10 kelas, 30 numerik, tree seed $r \in \{1,2,3,4\}$, instance seed $i_k = 10(s-1) + k$ |

> [!NOTE]
> Untuk mengisolasi keacakan murni aliran data (*Data Stream Stochasticity*), inisialisasi bobot internal PyTorch DACDNet dikunci pada seed `42`. Dengan demikian, variabilitas metrik yang terukur antar run $s=1 \dots 5$ murni merefleksikan variasi distribusi dan urutan sampel pada data stream.

---

## 3. Hasil Kompilasi Keseluruhan (Tabel Ringkasan Fase 3)

Tabel berikut menyajikan ringkasan statistik performa DACD pada 5 variasi stream seed dibandingkan dengan nilai kanonik Tabel 2 Paper Qi et al. (2026):

| Dataset | Paper Acc (Tabel 2) | Avgracc_eval (Mean ± Std [95% CI]) | Fincacc (Mean ± Std) | Kappa ($\kappa$ Mean ± Std) | Recovery Time (chunks / smp) | Degradation (Eps / Depth) | Latency (Infer / Train) | Peak GPU / RAM | Gap vs Paper | Signifikansi ($p$-value) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Sea** | 85.13% | **87.27% ± 0.15%** (±0.18%) | 87.16% ± 0.15% | 0.723 ± 0.003 | 0.04 chk (18.1 smp) | 3.2 eps (-7.2%) | 0.71µs / 152.6ms | 8.4MB / 1941.6MB | **+2.14%** | $p = 5.16 \times 10^{-6}$ |
| **LED_abrupt** | 72.20% | **71.42% ± 0.12%** (±0.15%) | 71.11% ± 0.12% | 0.682 ± 0.001 | 0.04 chk (21.6 smp) | 3.4 eps (-61.8%) | 0.62µs / 165.5ms | 8.6MB / 2157.9MB | **-0.78%** | $p = 1.52 \times 10^{-4}$ |
| **LED_gradual**| 74.26% | **70.16% ± 0.16%** (±0.20%) | 69.85% ± 0.16% | 0.668 ± 0.002 | 0.36 chk (178.4 smp) | 4.8 eps (-19.3%) | 0.62µs / 166.5ms | 8.6MB / 2250.9MB | **-4.10%** | $p = 5.42 \times 10^{-7}$ |
| **RBFBlips** | 98.97% | **98.57% ± 0.10%** (±0.12%) | 98.16% ± 0.11% | 0.980 ± 0.001 | 0.02 chk (7.5 smp) | 3.0 eps (-75.3%) | 0.54µs / 191.8ms | 8.4MB / 2327.4MB | **-0.40%** | $p = 8.44 \times 10^{-4}$ |
| **Hyperplane** | 94.03% | **92.08% ± 0.14%** (±0.18%) | 91.87% ± 0.15% | 0.842 ± 0.003 | 0.00 chk (1.5 smp) | 0.8 eps (-3.2%) | 0.59µs / 156.6ms | 8.4MB / 2387.9MB | **-1.95%** | $p = 7.26 \times 10^{-6}$ |
| **Tree** | 69.18% | **64.34% ± 0.39%** (±0.48%) | 64.05% ± 0.38% | 0.554 ± 0.004 | 0.51 chk (256.8 smp) | 3.6 eps (-65.2%) | 0.54µs / 144.4ms | 8.5MB / 2412.4MB | **-4.84%** | $p = 9.89 \times 10^{-6}$ |

---

## 4. Analisis Mendalam Per Dataset

### A. Dataset Sea (Gradual Concept Drift)
- **Akurasi & Stabilitas**: $87.27\% \pm 0.15\%$ (95% CI: $[87.09\%, 87.45\%]$), melampaui klaim paper ($85.13\%$) sebesar $+2.14\%$.
- **Perilaku Adaptasi Drift**: CUSUM multivariat mendeteksi ketiga titik pergeseran gradual (25k, 50k, 75k) secara presisi. Rata-rata waktu pemulihan hanya **0.04 chunk (18 sampel)**, membuktikan bahwa penyesuaian bobot adaptif $\rho_{gradual} = 0.6$ berhasil menyerap transisi bertahap fungsi hyperplane tanpa lonjakan error berkepanjangan.

### B. Dataset LED_abrupt (Single Abrupt Drift @ 50%)
- **Akurasi & Stabilitas**: $71.42\% \pm 0.12\%$ (sangat dekat dengan paper $72.20\%$, deviasi hanya $-0.78\%$).
- **Perilaku Adaptasi Drift**: Pada chunk ke-100 (sampel ke-50.000), 7 atribut LED berpindah status secara instan. Terjadi episode penurunan performa dengan kedalaman sesaat $-61.8\%$, namun DACD langsung pulih hanya dalam **0.04 chunk (22 sampel)**. Hal ini menunjukkan efektivitas sampling ratio abrupt $\rho_{abrupt} = 0.3$ dalam mereorganisasi representasi embedding diskrit.

### C. Dataset LED_gradual (Multi-Point Gradual Drift)
- **Akurasi & Stabilitas**: $70.16\% \pm 0.16\%$, Cohen's Kappa konsisten di $0.668 \pm 0.002$.
- **Perilaku Adaptasi Drift**: Terdapat 3 periode transisi gradual lebar ($w=2500$ sampel). Rata-rata waktu pemulihan adalah **0.36 chunk (178 sampel)** dengan rata-rata 4.8 episode degradasi ringan (kedalaman $-19.3\%$). Variabilitas antar stream seed sangat minim ($\text{Std} = 0.16\%$), membuktikan generalizability tinggi pada fitur biner noisy.

### D. Dataset RBFBlips (Severe Non-linear Abrupt Blips)
- **Akurasi & Stabilitas**: $98.57\% \pm 0.10\%$ (Kappa: $0.980 \pm 0.001$), mendekati batas teoritis optimal paper ($98.97\%$).
- **Perilaku Adaptasi Drift**: RBFBlips mengalami lonjakan sentroid instan (*blip*) pada 25k, 50k, dan 75k. Kedalaman degradasi sesaat mencapai $-75.3\%$, namun model pulih kembali dalam **0.02 chunk (hanya 8 sampel)**! Kecepatan adaptasi ini menegaskan kemampuan representasi non-linear DACDNet (128 neuron tersembunyi + CBCE loss).

### E. Dataset Hyperplane (Continuous Incremental Drift)
- **Akurasi & Stabilitas**: $92.08\% \pm 0.14\%$ (Kappa: $0.842 \pm 0.003$).
- **Perilaku Adaptasi Drift**: Hyperplane tidak memiliki titik patahan diskrit, melainkan rotasi kontinu hyperplane magnitude $t = 0.001$. Model beroperasi nyaris tanpa episode degradasi signifikan (hanya $0.8$ episode dengan kedalaman marginal $-3.2\%$) dan recovery time mendekati nol (**0.003 chunk / 1.5 sampel**).

### F. Dataset Tree (High-Dimensional Non-linear Abrupt Drift)
- **Akurasi & Stabilitas**: $64.34\% \pm 0.39\%$ (Kappa: $0.554 \pm 0.004$).
- **Perilaku Adaptasi Drift**: Dataset Tree memiliki kompleksitas tertinggi (30 fitur numerik, 10 kelas). Pada setiap titik drift, seluruh struktur pohon keputusan berganti. Waktu pemulihan rata-rata adalah **0.51 chunk (257 sampel)** dengan kedalaman penurunan $-65.2\%$. Meskipun demikian, simpangan baku lintas stream seed tetap terkendali pada $\text{Std} = 0.39\%$.

---

## 5. Analisis Komparatif: Fase 2 (Model Stochasticity) vs Fase 3 (Data Stream Stochasticity)

Perbandingan langsung simpangan baku ($\text{Std}$) antara **Fase 2** (10 random weight seeds, aliran data tunggal tetap) dan **Fase 3** (5 stream seeds MOA, inisialisasi bobot model tetap):

| Dataset | Fase 2 Mean Acc | Fase 2 Std (Model) | Fase 3 Mean Acc | Fase 3 Std (Stream) | Rasio $\frac{\text{Std}_{Stream}}{\text{Std}_{Model}}$ | Interpretasi Stabilitas |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Sea** | 87.07% | 0.018% | 87.27% | 0.146% | $8.1\times$ | Robust terhadap urutan sampel; selisih mean $+0.20\%$ |
| **LED_abrupt** | 71.49% | 0.085% | 71.42% | 0.124% | $1.5\times$ | Sangat identik (selisih mean hanya $-0.07\%$) |
| **LED_gradual**| 70.10% | 0.074% | 70.16% | 0.159% | $2.1\times$ | Sangat identik (selisih mean hanya $+0.06\%$) |
| **RBFBlips** | 98.58% | 0.046% | 98.57% | 0.100% | $2.2\times$ | Hampir sempurna tanpa variabilitas (selisih $-0.01\%$) |
| **Hyperplane** | 92.33% | 0.026% | 92.08% | 0.145% | $5.6\times$ | Sangat stabil pada pergeseran continuous incremental |
| **Tree** | 64.66% | 0.509% | 64.34% | 0.389% | $0.8\times$ | Variabilitas aliran data sebanding dengan variabilitas bobot |

### Temuan Utama:
1. **Keacakan Aliran Data Menghasilkan Variabilitas yang Terkendali**: Meskipun simpangan baku aliran data ($\text{Std}_{Stream}$) sedikit lebih tinggi dibandingkan simpangan baku inisialisasi model ($\text{Std}_{Model}$) pada beberapa dataset, nilainya tidak pernah melampaui $0.4\%$.
2. **Tidak Ada Fenomena Overfitting Urutan Aliran**: Mean akurasi antara Fase 2 dan Fase 3 berhimpit secara sempurna (selisih absolut $\le 0.32\%$). Hal ini membuktikan secara empiris bahwa algoritma DACD tidak bergantung pada pola urutan sampel tertentu (*sequence-agnostic*).

---

## 6. Efisiensi Komputasi & Profil Jejak Memori

- **Inference Latency**: Sangat konsisten pada rentang **$0.54\mu s - 0.71\mu s$ per sampel**, memenuhi kriteria *ultra-low-latency edge stream processing* ($> 1.4 \times 10^6$ prediksi/detik).
- **Adaptation / Training Latency**: Rata-rata **$144.4 ms - 191.8 ms$ per chunk** ($S=500$), dengan nilai $p95$ tidak melebihi $233.3 ms$.
- **Peak Memory Footprint**:
  - Ukuran parameter model: **$< 0.05$ MB** (ringan dan kompak).
  - Buffer historis $W_h=10$: **$0.10 - 0.61$ MB**.
  - Peak GPU VRAM: **$8.4 - 8.6$ MB** (sangat efisien di GPU RTX 4050).
  - Peak RAM fisik: **$\approx 1.9 - 2.4$ GB** (stabil, tanpa *memory leak* sepanjang 3 juta sampel).

---

## 7. Lokasi Artefak & File Hasil

Seluruh artefak hasil eksperimen Fase 3 tersimpan pada:
- **Tabel Kompilasi Global**: `lab/fase3-stream-robustness/results/overall_multistream_summary.csv`
- **Dataset Aliran Stream (30 files CSV)**: `lab/fase3-stream-robustness/data/`
- **Log Detail Per Run**: `lab/fase3-stream-robustness/results/{dataset}_multistream_runs.csv`
- **Ringkasan Statistik JSON**: `lab/fase3-stream-robustness/results/{dataset}_multistream_summary.json`
- **Grafik Diagnostik Multi-Panel (4-Panel PNG)**: `lab/fase3-stream-robustness/results/{dataset}_multistream_plot.png`
