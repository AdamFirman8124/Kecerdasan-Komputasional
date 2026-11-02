# Fase 4: Decoupled Dynamic Adaptive Hybrid Framework Benchmark

## Overview
Fase 4 merealisasikan kontribusi utama penelitian sesuai proposal:
**"An Adaptive Sample Processing Hybrid Framework for Stream Classification Under Severe Concept Drift"**.

Pada fase ini:
1. **Mekanisme Dynamic Adaptive didekopel (*decoupled*) dari DACD monolitik**:
   - `MultivariateWindowCUSUM`: Detektor pergeseran distribusi multivariat dua sisi dengan estimasi severity score ($\theta$), drift range ($L$), klasifikasi abrupt/gradual, dan adaptif boundary ($\delta_{t+1}$).
   - `AdaptiveSampleProcessor` (ASP):
     - **Historical buffer filtering** berbasis ambang batas konfidensi model: $P(y|x) \ge \phi$ (Eq. 21).
     - **Minority class augmentation**: alokasi prioritas kelas $priorities_a = 1.0 - m_a/n$ dan $M_a = \lfloor m_a \cdot \rho \cdot priorities_a \rfloor$ (Eq. 22–23) yang dilengkapi augmentasi continuous SMOTE / feature jitter saat sampel buffer terbatas.
     - **Dynamic class weighting**: pembobotan sampel dinamis $w_a = (1.0 - m_a/n)(1.0 + 0.5\theta)$ yang disesuaikan dengan tingkat keparahan drift.
2. **Integrasi ke 3 Model Baseline**:
   - Decision Tree (Hoeffding Tree) $\rightarrow$ Baseline murni vs **DT + ASP**
   - Online SVM (Linear SGD Hinge Loss) $\rightarrow$ Baseline murni vs **SVM + ASP**
   - Online ANN (MLP Classifier) $\rightarrow$ Baseline murni vs **ANN + ASP**
3. **Komparasi Menyeluruh terhadap 4 SOTA**:
   - **HAT** (Hoeffding Adaptive Tree)
   - **ARF** (Adaptive Random Forest)
   - **BELS** (Broad Ensemble Learning System)
   - **DACD** (Monolithic Baseline Qi et al., 2026)

---

## Struktur Direktori
```
lab/fase4-decoupled-benchmark/
├── README.md
├── DOKUMENTASI_STREAM_SEEDS_MOA.md  # Dokumentasi teknis parameter seed generator MOA & formula offset
├── reports/                         # Laporan analisis komprehensif berstandar tesis magister
│   └── analisis_komprehensif_dan_implikasi_penelitian_magister.md
├── framework/
│   ├── __init__.py
│   ├── cusum_detector.py            # Multivariate Window CUSUM detector model-agnostic
│   ├── adaptive_sample_processor.py # Buffer filtering, minority SMOTE/jitter, dynamic weighting
│   └── decoupled_wrapper.py         # Universal model wrapper mengintegrasikan CUSUM + ASP
├── models/
│   ├── __init__.py                  # Factory build_model & registry 10 model
│   ├── base.py                      # Abstract StreamModelBase & strictly online scaler
│   ├── baselines.py                 # Pure Baselines: DT, SVM, ANN
│   ├── hybrids.py                   # Proposed Hybrids: DT+ASP, SVM+ASP, ANN+ASP
│   └── sota.py                      # SOTA Baselines: HAT, ARF, BELS, DACD
├── evaluation/
│   ├── __init__.py
│   ├── metrics.py                   # Data class metrik chunk & ringkasan multi-run
│   ├── evaluator.py                 # StreamingEvaluator prequential interleaved test-then-train
│   └── statistical_tests.py         # Robustness Index R_ALG (Eq. 29/31), Friedman & Wilcoxon-Holm
├── runners/
│   ├── __init__.py
│   ├── data_loader.py               # Loader data multi-seed (prioritas: lab/Dataset/datasets_synthetic/)
│   ├── run_benchmark.py             # CLI runner otomatis multi-model, multi-seed, resume support
│   └── visualize_results.py         # Generator multi-panel diagnostic plot & tabel SOTA
└── results/
    ├── chunks/                      # Output CSV metrik per chunk (*_chunks.csv)
    ├── summaries/                   # Output JSON ringkasan (*_summary.json & all_benchmark_runs.csv)
    ├── plots/                       # Diagnostic visual panel (*.png)
    └── tables/                      # Tabel pemeringkatan SOTA & uji statistik (*.csv & *.md)
```

---

## Petunjuk Penggunaan

### 1. Menjalankan Smoke Test Cepat (Sanity Check)
Untuk menguji seluruh 10 model pada data sintetis ringkas (misal 5.000 sampel pertama):
```bash
python3 runners/run_benchmark.py --datasets Sea --models all --stream_seeds 1 --max_samples 5000
```

### 2. Menjalankan Pengujian Baseline vs Hybrid Usulan (+ASP)
```bash
python3 runners/run_benchmark.py --models DT DT+ASP SVM SVM+ASP ANN ANN+ASP --datasets Sea RBFBlips LED_abrupt --stream_seeds 1 2 3
```

### 3. Menjalankan Full Benchmark Komprehensif (10 Model x 10 Dataset x 3 Seed)
```bash
python3 runners/run_benchmark.py --models all --datasets all --stream_seeds 1 2 3 --n_jobs 4
```

### 4. Menghasilkan Grafik Diagnostik & Tabel SOTA
```bash
python3 runners/visualize_results.py
```
