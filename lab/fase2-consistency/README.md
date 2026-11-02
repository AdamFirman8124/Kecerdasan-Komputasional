# Fase 2: Uji Konsistensi & Profiling Multi-Metrik DACD (10 Replication Runs)

Modul ini mengevaluasi konsistensi, reliabilitas, adaptabilitas drift, efisiensi komputasi, dan jejak memori dari algoritma **DACD (Dynamic Adaptive Concept Drift)** (Qi et al., *Applied Intelligence*, 2026) melalui **10 perulangan eksperimen stokastik** (*10 distinct random seeds*).

---

## 1. Metrik Komprehensif yang Diukur

### A. Prequential Accuracy & Fading Accuracy
- **Interleaved Test-then-Train Accuracy ($racc_t$)**: Akurasi real-time yang diuji pada chunk data $D_t$ sebelum model dilatih (Eq. 24).
- **Cumulative Prequential Accuracy ($cacc_t$)**: Akurasi kumulatif terakumulasi dari chunk 1 hingga chunk $t$. Nilai akhir pada chunk $T$ adalah $Fincacc$ (Eq. 26).
- **Fading Factor Prequential Accuracy ($acc_{fade}$)**: Akurasi prequential dengan faktor peluruhan eksponensial ($\alpha = 0.99$), memberikan bobot lebih besar pada chunk data terkini.
- **Evaluation Accuracy ($Avgracc_{eval}$)**: Rata-rata akurasi chunk evaluasi (chunk 2 hingga $T$), menyingkirkan chunk warm-up pertama (Eq. 25).

### B. Cohen's Kappa Statistic ($\kappa$)
- Mengukur kesepakatan klasifikasi aktual versus prediksi dengan menormalkan probabilitas kesepakatan kebetulan (*chance agreement*):
  $$\kappa = \frac{p_o - p_e}{1 - p_e}$$
- Mengukur performa murni model terutama ketika data stream mengalami *class imbalance* temporal.

### C. Concept Drift Recovery Time ($RT$)
- Mengukur durasi (dalam jumlah chunk dan sampel) yang dibutuhkan model untuk memulihkan performa akurasinya kembali ke $\ge 95\%$ dari baseline sebelum terjadinya drift.
- Jika akurasi tidak mengalami penurunan yang signifikan saat drift terdeteksi, recovery time bernilai $0$ chunk (*seamless adaptation*).

### D. Degradation Episodes
- **Episode Degradasi**: Rangkaian chunk berurutan di mana performa model mengalami penurunan signifikan ($> 5\%$ di bawah moving average baseline).
- Metrik yang dicatat:
  - Jumlah total episode degradasi sepanjang stream.
  - Rata-rata durasi episode degradasi (dalam chunk).
  - Kedalaman degradasi maksimum ($\max(\text{baseline} - racc_t)$).

### E. Execution Latency
- Profiling granular menggunakan monotonic timer beresolusi tinggi (`time.perf_counter`):
  - **Inference Latency**: Waktu prediksi forward pass per chunk (ms) dan per sampel ($\mu s/\text{sample}$).
  - **Drift Detection Latency**: Waktu komputasi CUSUM multivariat per chunk (ms).
  - **Training / Adaptation Latency**: Waktu augmentasi sampel historis + backpropagation PyTorch (ms).
  - **Total Latency**: Rata-rata dan persentil ke-95 ($p95$) total waktu per chunk.

### F. Memory Footprint
- **Model Footprint**: Ukuran memori parameter PyTorch DACDNet dan buffer optimizer (MB).
- **Buffer Historis ($W_h$)**: Memori RAM yang dialokasikan untuk $W_h = 10$ chunk data historis (MB).
- **Peak RAM (RSS)**: Konsumsi memori fisik RAM puncak proses (`psutil`).
- **Peak GPU VRAM**: Alokasi memori VRAM GPU puncak (`torch.cuda.max_memory_allocated()`).

---

## 2. Struktur Direktori
```
lab/fase2-consistency/
├── README.md                          # Panduan dan dokumentasi metrik Fase 2
├── run_consistency.py                 # Runner multi-metrik 10 perulangan
└── results/                           # Direktori output artefak, CSV, JSON, dan Plot 4-panel
```

---

## 3. Cara Menjalankan

### A. Uji Konsistensi 10 Perulangan pada 6 Dataset Sintetis MOA
```bash
python3 lab/fase2-consistency/run_consistency.py \
  --datasets all_synthetic \
  --num_runs 10 \
  --epochs 50 \
  --batch_size 256
```

### B. Uji pada Dataset Tertentu (contoh: Sea dan LED_abrupt)
```bash
python3 lab/fase2-consistency/run_consistency.py \
  --datasets Sea LED_abrupt \
  --num_runs 10
```

### C. Uji pada Seluruh 10 Dataset (Sintetis + Real-world)
```bash
python3 lab/fase2-consistency/run_consistency.py \
  --datasets all \
  --num_runs 10
```

---

## 4. Output Artefak
1. `{dataset}_runs.csv`: Rekap 20+ metrik run-by-run untuk seluruh 10 seed.
2. `{dataset}_consistency.json`: Ringkasan statistik (Mean, Std, 95% CI, Min, Max).
3. `{dataset}_consistency_plot.png`: Grafik visualisasi 4-panel (Akurasi vs Paper, Kappa, Recovery Time, Latency & Memori).
4. `overall_consistency_summary.csv`: Tabel kompilasi seluruh dataset.
