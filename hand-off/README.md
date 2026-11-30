# An Adaptive Sample Processing Hybrid Framework for Stream Classification Under Severe Concept Drift

Paket penyerahan akhir (*final submission hand-off*) proyek mata kuliah **Kecerdasan Komputasional B** — Program Magister Teknik Informatika, Institut Teknologi Sepuluh Nopember (ITS), Surabaya.

## Anggota Kelompok

| No | Nama | NRP |
|---:|---|---|
| 1 | Bima Jati Kusuma | 6025261006 |
| 2 | M. Nasyikh Al Qusyairy | 6025261008 |
| 3 | Firmansyah Achmad Adam | 6025261018 |
| 4 | Ida Bagus Ari Widhiana | 6025261021 |

---

## Ringkasan Penelitian

Penelitian ini mengevaluasi arsitektur *decoupled* yang memisahkan detektor pergeseran distribusi (**Multivariate Window CUSUM**, $\theta \ge 3{,}0$) dan modul **Adaptive Sample Processing (ASP)** (*confidence filtering* $\phi$, augmentasi kelas minoritas SMOTE/jitter $\rho$, dan pembobotan dinamis $w_c$) dari *base classifier* ringan (**DT**, **Online SVM**, **Online ANN**).

Seluruh konfigurasi diuji menggunakan protokol *prequential interleaved test-then-train* ($S = 500$ sampel/chunk; chunk 1 sebagai *warm-up*) lintas **300 eksekusi independen** (10 model × 10 dataset × 3 *stream seeds*), membandingkan:
- **3 Baseline Murni:** `DT` (*Hoeffding Tree*), `SVM` (*Online Linear SGD*), `ANN` (*Online MLP 32 neuron, `max_iter=1`*).
- **3 Proposed Hybrid:** `DT+ASP`, `SVM+ASP`, `ANN+ASP`.
- **4 Pembanding SOTA:** `HAT` (*river*, `grace_period=100`, `delta=1e-4` diselaraskan dengan baseline `DT`, *chunk-delayed* $S=500$), `ARF` (*river*, varian ringan `ARF_fast` 10 pohon, *chunk-delayed* $S=500$), `BELS` (kode resmi *verbatim* `sepehrbakhshi/BELS`, konfigurasi tetap *BELS2*, $S_c = 50$, auto-`preprocess`, *chunk-delayed* $S=500$), dan `DACD` (re-implementasi PyTorch mandiri `DACDNet` 128 unit, *auto-embedding* `Linear + ReLU` untuk fitur biner, *low-confidence filter* $F$ pada distribusi chunk terkini, pemetaan kelas sejak awal, 50 epoch/chunk sesuai Qi et al., 2026).

### Ringkasan Hasil Utama (Mean ± SD, 300 Run)

| Model | Kategori | Akurasi ± SD (%) | Kappa ± SD | RT ± SD (chunk) | FTDE (%) | Latensi (ms) | Peak RAM (MB) | $R_{ALG}$ |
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

- **`SVM+ASP`** meningkatkan akurasi rata-rata sebesar **+5,40 poin** (72,38% → 77,78%), menyusutkan SD dari ±18,17% ke ±13,46%, dan mempercepat *recovery time* sebesar **64%** (2,04 → 0,74 chunk) pada Peak RAM hanya 164,9 MB (42,7 ms/chunk).
- **`ANN+ASP`** meningkat konsisten di **9 dari 10 dataset** (80,90% ± 13,08%; peringkat **#3 keseluruhan**), melampaui seluruh baseline murni serta mengungguli dua SOTA resmi (`BELS` 80,32% dan `HAT` 79,19%), sekaligus berjalan **27,8× lebih cepat** & **57,5% lebih hemat RAM** dibanding `DACD` (1.216,0 ms; 389,8 MB) dan **74,4× lebih cepat** & **24,9% lebih hemat RAM** dibanding `ARF` (3.250,8 ms; 220,8 MB).
- **`DT+ASP`** turun **-0,99 poin** (khususnya -4,49 poin di *Covertype* dan -4,01 poin di *LED_gradual*) karena interpolasi SMOTE kontinu pada 44 atribut biner *one-hot* dan ketiadaan *pruning* cabang otomatis pada *Hoeffding Tree* murni.

---

## Struktur Direktori

```text
hand-off/
├── README.md                                  # Panduan utama paket submission
├── LICENSE                                    # Lisensi MIT
├── datasets.md                                # Dokumentasi 10 dataset & generator MOA
├── paper/
│   ├── document/
│   │   ├── Bagian_4_Hasil_dan_Pembahasan.md   # Naskah final Bagian 4 (siap salin)
│   │   ├── Bagian_4_Hasil_dan_Pembahasan.pptx # Slide presentasi Bagian 4 (12 slide)
│   │   ├── KK_B-04-Final Project.pdf          # Slide presentasi proposal & metodologi
│   │   ├── Skenario_Pengujian_..._Revisi.docx # Dokumen skenario pengujian
│   │   └── Naskah_Penjelasan_..._Revisi.docx  # Naskah penjelasan skenario
│   └── image/
│       ├── flowchart_alur_penelitian.drawio.png
│       ├── flowchart_alur_penelitian.drawio
│       ├── accuracy_and_resilience_panel.png
│       ├── plot_LED_abrupt_s1_hybrid_comparison.png
│       ├── plot_Kddcup99_s1_hybrid_comparison.png
│       └── plot_Covertype_s1_hybrid_comparison.png
├── src/
│   ├── requirements.txt                       # Dependensi Python
│   ├── dataset/                               # 22 berkas dataset aktif (6 sintetis x 3 seed + 4 real-world)
│   │   ├── datasets_synthetic/                # Sea, RBFBlips, LED_abrupt, LED_gradual, Tree, Hyperplane (s1..s3)
│   │   └── datasets_realworld/                # electricity, weather, kddcup99, covertype
│   ├── framework/                             # MultivariateWindowCUSUM, ASP, DecoupledWrapper
│   ├── models/
│   │   ├── base.py, baselines.py, hybrids.py  # Baseline (DT, SVM, ANN) & Proposed Hybrid (+ASP)
│   │   └── sota/                              # Pembanding SOTA terpisah per metode
│   │       ├── hat/                           # Adapter pustaka resmi River (HoeffdingAdaptiveTreeClassifier)
│   │       ├── arf/                           # Adapter pustaka resmi River (ARFClassifier)
│   │       ├── bels/                          # Kode resmi sepehrbakhshi/BELS (BELS.py, Enhanced_BLS.py) + adapter Sc=50
│   │       └── dacd/                          # Re-implementasi PyTorch DACD (Qi et al., 2026)
│   ├── evaluation/                            # StreamingEvaluator & metrik prequential
│   └── runners/                               # Data loader, CLI benchmark runner, visualizer, MOA generator
└── results/
    ├── summaries/                             # 300 berkas *_summary.json + all_benchmark_runs.csv
    ├── tables/                                # Tabel CSV & Markdown rekapitulasi Mean ± SD
    └── plots/                                 # Panel ringkasan & 10 grafik perbandingan per dataset
```

---

## Cara Menjalankan Ulang Eksperimen

1. **Instalasi dependensi:**
   ```bash
   pip install -r src/requirements.txt
   ```
2. **Siapkan dataset:** seluruh 22 berkas dataset aktif sudah tersedia di `src/dataset/` (panduan pembangkitan ulang MOA dan sumber unduhan tersedia di [datasets.md](datasets.md)).
3. **Jalankan benchmark penuh (300 run) atau parsial:**
   ```bash
   # Contoh uji cepat pada 1 dataset (Sea, seed 1)
   python src/runners/run_benchmark.py --datasets Sea --stream_seeds 1 --output_dir results

   # Menjalankan seluruh 10 dataset x 10 model x 3 stream seeds
   python src/runners/run_benchmark.py --stream_seeds 1 2 3 --output_dir results
   ```
4. **Regenerasi grafik dan tabel:**
   ```bash
   python src/runners/visualize_results.py --runs_csv results/summaries/all_benchmark_runs.csv --output_dir results
   ```
