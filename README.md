# DDoS Detection — Information Gain + LightGBM (CICIDS2017)

![CI](https://github.com/fadlirc676/ddos-detection-lightgbm/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![LightGBM](https://img.shields.io/badge/model-LightGBM-success)

Pipeline deteksi serangan **DDoS** berbasis flow jaringan. Fitur dipilih dengan **Information Gain**, lalu diklasifikasikan dengan **LightGBM**. Dataset: **CICIDS2017** (Canadian Institute for Cybersecurity).

Repositori ini adalah implementasi dari penelitian tesis saya: *Desain metode deteksi DDoS menggunakan seleksi fitur Information Gain dan LightGBM*.

## Kenapa ini penting untuk operasional TI

- Serangan DDoS menghabiskan bandwidth dan resource server sehingga layanan bisnis berhenti.
- Seleksi fitur mengurangi ±78 fitur CICFlowMeter menjadi sekitar 10–30 fitur. Model jadi lebih cepat dilatih dan dijalankan, sehingga lebih realistis dipasang di gateway atau SIEM.
- LightGBM dipilih karena cepat pada data tabular berukuran besar dan memberi *feature importance* yang bisa dijelaskan ke tim keamanan.

## Arsitektur

```
CICIDS2017 CSV ──► clean() ──► split train/test (stratified)
                                  │
                                  ├─► InformationGainSelector.fit(train)   # tidak ada leakage ke test
                                  │        └─ top-k fitur berdasarkan mutual information
                                  ▼
                           LightGBM ──► metrics.json, information_gain.csv, model.joblib
                                  │
                                  └─► FastAPI /predict  (inference real-time)
```

| Modul | Fungsi |
|---|---|
| `src/ddosdet/data.py` | Memuat CSV, merapikan nama kolom, membuang `Infinity`/NaN, duplikat, dan kolom konstan |
| `src/ddosdet/features.py` | Seleksi fitur Information Gain (`mutual_info_classif`), fit hanya di data latih |
| `src/ddosdet/model.py` | LightGBM, ditambah baseline RandomForest dan HistGradientBoosting. Metrik: accuracy, precision, recall, F1, ROC-AUC, FPR, waktu latih |
| `src/ddosdet/cli.py` | Perintah `train`, `compare` (semua fitur vs top-k), dan `demo` |
| `api/app.py` | REST API untuk prediksi |

## Cara menjalankan

```bash
pip install -e ".[dev,api]"

# 1. Unduh CICIDS2017 (MachineLearningCSV) ke folder data/
# 2. Latih model pada skenario DDoS
ddosdet train data/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv --k 20 --out artifacts

# 3. Bandingkan jumlah fitur
ddosdet compare data/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv --k 10 20 30

# 4. Jalankan API
MODEL_PATH=artifacts/model.joblib uvicorn api.app:app --reload
curl -X POST localhost:8000/predict -H 'content-type: application/json' -d '[{...flow...}]'
```

Tanpa dataset (data sintetis, untuk smoke test): `ddosdet demo --model lightgbm`

## Hasil

> Isi tabel ini dengan keluaran `ddosdet compare` pada dataset asli. Angka dari mode `demo` berasal dari data sintetis dan **bukan** hasil penelitian.

| Fitur | Accuracy | Precision | Recall | F1 | FPR | Waktu latih (s) |
|---|---|---|---|---|---|---|
| Semua | – | – | – | – | – | – |
| IG top-10 | – | – | – | – | – | – |
| IG top-20 | – | – | – | – | – | – |
| IG top-30 | – | – | – | – | – | – |

## Keputusan desain

- **Seleksi fitur dilakukan setelah split.** Kalau Information Gain dihitung di seluruh data, informasi dari data uji bocor ke tahap seleksi dan metrik jadi terlalu optimis.
- **Split stratified dan pembuangan duplikat.** CICIDS2017 berisi banyak baris yang sama persis. Tanpa deduplikasi, baris yang sama bisa muncul di train dan test sekaligus.
- **FPR dilaporkan terpisah.** Di SOC, false positive yang tinggi membuat analis lelah menangani alert (*alert fatigue*). Akurasi tinggi saja tidak cukup.

## Keterbatasan

CICIDS2017 adalah lalu lintas hasil simulasi lab tahun 2017. Generalisasi ke jaringan produksi perlu diuji dengan data lain, misalnya CIC-DDoS2019 atau trafik internal.

## Lisensi

MIT
