# Dokumentasi Konfigurasi Stream Seed MOA & Manajemen Dataset Multi-Seed (Fase 4)

Dokumen ini menjelaskan secara teknis konfigurasi *stream seed*, formula pembangkitan generator resmi **MOA (Massive Online Analysis)**, serta manajemen lokasi dataset yang digunakan pada benchmark empiris Fase 4 (*Decoupled Dynamic Adaptive Hybrid Framework*).

---

## 1. Perbedaan Metodologis: Dataset Sintetis vs Dataset Riil

Dalam evaluasi klasifikasi aliran data (*data stream classification*), terdapat pembedaan mendasar dalam penerapan *seed*:

| Kategori Data | Karakteristik Aliran | Perlakuan `stream_seed` (1, 2, 3) | Tujuan Pengujian |
| :--- | :--- | :--- | :--- |
| **6 Dataset Sintetis**<br/>(*Sea, LED_abrupt, LED_gradual, RBFBlips, Hyperplane, Tree*) | Dibangkitkan secara matematis melalui generator MOA. | **Secara riil mengubah distribusi data**, lokasi drift, kurva sigmoid, orientasi hiperbidang, dan derau (*noise*). | Menguji resiliensi dan kemampuan adaptasi model terhadap variasi stokhastik lintasan konsep baru. |
| **4 Dataset Riil**<br/>(*Electricity, Weather, Kddcup99, Covertype*) | Rekaman sensor & log peristiwa dunia nyata berurutan waktu (*fixed chronological time-series*). | **Data bersifat deterministik/tetap** (tidak diacak atau dibangkitkan ulang). | Mengevaluasi kestabilan latensi sistem komputasi (*runtime jitter* CPU/RAM profiling) dan menjamin reliabilitas eksekusi multi-run. |

Total matriks eksperimen adalah:
$$10\text{ Model} \times 10\text{ Dataset} \times 3\text{ Seed Runs} = \mathbf{300\text{ Eksperimen Streaming Independen}}$$

---

## 2. Formulasi Pembangkitan Seed pada Generator MOA

Pembangkitan aliran data sintetis dilakukan menggunakan kerangka kerja resmi **MOA (Massive Online Analysis)** melalui modul generator:
`lab/fase3-stream-robustness/stream_generator.py`

### 2.1 Flag Acak pada Generator MOA
MOA menggunakan dua parameter flag acak:
1. **`-i` (*Instance Random Seed*)**: Seed pengontrol keacakan nilai fitur dan atribut setiap baris sampel.
2. **`-r` (*Drift / Model Seed*)**: Seed pengontrol kurva pergeseran (*concept drift sigmoid*), struktur pohon acak, atau penempatan pusat klaster RBF.

### 2.2 Formula Pergeseran Offset Deterministik
Untuk mengisolasi keacakan antar stream seed $s \in \{1, 2, 3, 4, 5\}$, diterapkan formula pergeseran modular:
$$\text{offset} = (s - 1) \times 10$$

Parameter yang diinjeksikan ke template CLI MOA:
* $i_1 = 1 + \text{offset}, \quad i_2 = 2 + \text{offset}, \quad i_3 = 3 + \text{offset}, \quad i_4 = 4 + \text{offset}$
* $r_1 = 1 + \text{offset}, \quad r_2 = 2 + \text{offset}, \quad r_3 = 3 + \text{offset}$ (untuk $s > 1$)

---

## 3. Matriks Nilai Seed yang Diinputkan ke Generator MOA

Tabel berikut merangkum nilai pasti yang dimasukkan ke generator MOA untuk masing-masing *stream seed*:

| Parameter Flag MOA | Seed 1 ($\text{offset}=0$, Kanonik Qi et al. 2026) | Seed 2 ($\text{offset}=10$) | Seed 3 ($\text{offset}=20$) |
| :--- | :---: | :---: | :---: |
| **Instance Seed 1 (`-i`)** | **`1`** | **`11`** | **`21`** |
| **Instance Seed 2 (`-i`)** | **`2`** | **`12`** | **`22`** |
| **Instance Seed 3 (`-i`)** | **`3`** | **`13`** | **`23`** |
| **Instance Seed 4 (`-i`)** | **`4`** | **`14`** | **`24`** |
| **Drift Seed 1 (`-r`)**    | **`1`** | **`11`** | **`21`** |
| **Drift Seed 2 (`-r`)**    | **`2`** | **`12`** | **`22`** |
| **Drift Seed 3 (`-r`)**    | **`3`** | **`13`** | **`23`** |

### Contoh String Perintah CLI MOA per Seed:

1. **Dataset `Hyperplane`** (Incremental Continuous Drift):
   * **Seed 1**: `generators.HyperplaneGenerator -i 1 -c 2 -a 10 -k 2 -t 0.001`
   * **Seed 2**: `generators.HyperplaneGenerator -i 11 -c 2 -a 10 -k 2 -t 0.001`
   * **Seed 3**: `generators.HyperplaneGenerator -i 21 -c 2 -a 10 -k 2 -t 0.001`

2. **Dataset `Sea`** (Gradual Drift @ 25k, 50k, 75k sampel):
   * **Seed 1**:  
     `ConceptDriftStream -s (ConceptDriftStream -s (ConceptDriftStream -s (generators.SEAGenerator -f 1 -i 1) -d (generators.SEAGenerator -f 2 -i 2) -p 25000 -w 2500 -r 1) -d (generators.SEAGenerator -f 3 -i 3) -p 50000 -w 2500 -r 2) -d (generators.SEAGenerator -f 4 -i 4) -p 75000 -w 2500 -r 3`
   * **Seed 2**:  
     `ConceptDriftStream -s (ConceptDriftStream -s (ConceptDriftStream -s (generators.SEAGenerator -f 1 -i 11) -d (generators.SEAGenerator -f 2 -i 12) -p 25000 -w 2500 -r 11) -d (generators.SEAGenerator -f 3 -i 13) -p 50000 -w 2500 -r 12) -d (generators.SEAGenerator -f 4 -i 14) -p 75000 -w 2500 -r 13`
   * **Seed 3**:  
     `ConceptDriftStream -s (ConceptDriftStream -s (ConceptDriftStream -s (generators.SEAGenerator -f 1 -i 21) -d (generators.SEAGenerator -f 2 -i 22) -p 25000 -w 2500 -r 21) -d (generators.SEAGenerator -f 3 -i 23) -p 50000 -w 2500 -r 22) -d (generators.SEAGenerator -f 4 -i 24) -p 75000 -w 2500 -r 23`

---

## 4. Manajemen Lokasi Dataset Terbaru

Seluruh file dataset sintetis multi-seed hasil eksekusi MOA telah ditempatkan pada direktori utama:

📁 **Direktori Primer Dataset Sintetis Multi-Seed:**  
`lab/Dataset/datasets_synthetic/`

Daftar berkas yang tersedia:
```
lab/Dataset/datasets_synthetic/
├── Hyperplane_stream_seed_1.csv ... Hyperplane_stream_seed_5.csv
├── LED_abrupt_stream_seed_1.csv ... LED_abrupt_stream_seed_5.csv
├── LED_gradual_stream_seed_1.csv ... LED_gradual_stream_seed_5.csv
├── RBFBlips_stream_seed_1.csv ... RBFBlips_stream_seed_5.csv
├── Sea_stream_seed_1.csv ... Sea_stream_seed_5.csv
└── Tree_stream_seed_1.csv ... Tree_stream_seed_5.csv
```

### Penyesuaian pada Modul Pengujian Fase 4
Modul pemuat data [`lab/fase4-decoupled-benchmark/runners/data_loader.py`](runners/data_loader.py) telah dimutakhirkan dengan hierarki pencarian resolusi berikut:
1. `lab/Dataset/datasets_synthetic/{name}_stream_seed_{s}.csv` (Prioritas Utama)
2. `datasets_synthetic/{name}_stream_seed_{s}.csv` (Fallback Root)
3. `dataset/Datasets/{name}_stream_seed_{s}.csv` (Fallback Dataset Arsip)
4. `lab/fase3-stream-robustness/data/{name}_stream_seed_{s}.csv` (Fallback Sumber Fase 3)

Dengan pemutakhiran ini, seluruh runner benchmark Fase 4 secara otomatis membaca berkas multi-seed langsung dari folder `Dataset`.
