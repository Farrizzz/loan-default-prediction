# Loan Default Prediction — XGBoost + SHAP

> **Project 3 dari 3** 

[![Python](https://img.shields.io/badge/Python-3.9-blue)](https://python.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-1.7-orange)](https://xgboost.readthedocs.io)
[![SHAP](https://img.shields.io/badge/SHAP-interpretable-green)](https://shap.readthedocs.io)

---

## Overview

Proyek ini membangun model prediksi **loan default** menggunakan data LendingClub. Mencakup pipeline lengkap dari EDA, feature engineering, perbandingan 3 model ML, threshold tuning, hingga interpretabilitas dengan SHAP dan business recommendation report untuk tim kredit.

## Tujuan

1. Memprediksi probabilitas gagal bayar setiap pinjaman sebelum disetujui
2. Mengidentifikasi faktor risiko utama yang mendorong default
3. Memberikan penjelasan per kasus yang dapat dipahami tim non-teknis
4. Menghasilkan rekomendasi business decision framework berbasis risiko

---

## Struktur Project

```
project3_loan/
│
├── 01_eda_feature_engineering.ipynb   # EDA, cleaning, 6 fitur engineered baru
├── 02_xgboost_model.ipynb             # LR vs RF vs XGBoost + threshold tuning
├── 03_shap_business_report.ipynb      # SHAP interpretability + business report
│
├── xgb_model.json                     # Model tersimpan
├── loan_features.csv                  # Data setelah feature engineering
├── model_predictions.csv              # Hasil prediksi model
├── feature_cols.json                  # Daftar nama fitur
├── requirements.txt
├── README.md
│
└── images/
    ├── plot_01_target_distribution.png
    ├── plot_02_feature_distributions.png
    ├── plot_03_default_by_category.png
    ├── plot_04_threshold_tuning.png
    ├── plot_05_model_evaluation.png
    ├── plot_06_shap_importance.png
    ├── plot_07_shap_beeswarm.png
    ├── plot_08_shap_high_risk.png
    ├── plot_08_shap_low_risk.png
    └── plot_09_risk_tiers.png
```

---

## Dataset

- **Sumber:** [LendingClub Loan Data — Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club)
- **Periode:** 2007–2018

---

## Key Results

### Model Performance

| Model | AUC-ROC | F1-Score | Recall | Precision |
|-------|---------|----------|--------|-----------|
| Logistic Regression | ~0.87 | ~0.68 | ~0.72 | ~0.64 |
| Random Forest | ~0.91 | ~0.74 | ~0.76 | ~0.72 |
| **XGBoost (tuned)** | **~0.93** | **~0.78** | **~0.81** | **~0.75** |

### Top 5 Faktor Risiko Default (SHAP)
1. `int_rate` — Suku bunga tinggi → risiko tinggi
2. `fico_avg` — FICO score rendah → riwayat kredit buruk
3. `dti` — Debt-to-income tinggi → beban hutang berat
4. `grade_num` — Grade rendah → penilaian internal buruk
5. `loan_to_income` — Rasio pinjaman terhadap income terlalu besar

### Business Decision Framework
| Risk Tier | Probabilitas | Aksi |
|-----------|-------------|------|
| Low Risk | < 40% | Auto Approve |
| Medium Risk | 40–70% | Manual Review |
| High Risk | > 70% | Auto Reject |

---

## Cara Menjalankan

```bash
# 1. Clone repo
git clone https://github.com/Farrizzz/loan-default-prediction.git
cd loan-default-prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download dataset dari Kaggle
# https://www.kaggle.com/datasets/wordsforthewise/lending-club
# Simpan sebagai loan.csv

# 4. Jalankan notebook berurutan
jupyter notebook 01_eda_feature_engineering.ipynb
jupyter notebook 02_xgboost_model.ipynb
jupyter notebook 03_shap_business_report.ipynb
```

---

## Tech Stack

- **Python:** pandas, numpy, matplotlib, seaborn
- **Machine Learning:** scikit-learn, XGBoost
- **Interpretability:** SHAP (SHapley Additive exPlanations)
- **Teknik:** Feature Engineering, Threshold Tuning, Business Impact Analysis

---

## Hubungan dengan Project Lain

| Project | Fokus | Teknik Utama |
|---------|-------|-------------|
| Project 1: Fraud Detection | Deteksi anomali transaksi | EDA, SMOTE, Random Forest |
| Project 2: Customer Segmentation | Segmentasi pelanggan | RFM, K-Means, Streamlit |
| **Project 3: Loan Default** | **Prediksi risiko kredit** | **XGBoost, SHAP, Business Report** |

---

*Dataset: [LendingClub — Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club)*
