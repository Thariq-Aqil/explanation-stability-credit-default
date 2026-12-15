# explanation-stability-credit-default

**Stability of Intrinsic and Post-Hoc Explanations in Credit Card Default Prediction Under Bootstrap Retraining**

Kode, data, dan keluaran untuk paper Kelompok 4, mata kuliah Supervised Machine Learning,
Institut Teknologi Sepuluh Nopember (ITS). Naskah paper dikumpulkan terpisah dan tidak ada di repository ini.

## Ringkasan

Model gagal bayar kartu kredit biasanya dinilai dari akurasi, padahal analis kredit juga membutuhkan
penjelasan yang tetap konsisten ketika model dilatih ulang pada data yang sedikit berbeda. Studi ini
membandingkan **kestabilan penjelasan intrinsik** (koefisien regresi logistik, efek aditif XGBoost
berkedalaman satu, suku EBM) dengan **penjelasan post-hoc** (SHAP, permutation importance) pada tujuh model.

- Data: UCI *Default of Credit Card Clients* (30.000 baris; 29.965 setelah pembersihan; 23 prediktor; 22,12% gagal bayar).
- Model: Logistic Regression (L2), Logistic Regression L1, Random Forest, XGBoost, XGB-1 (boosting aditif kedalaman satu), Explainable Boosting Machine (tanpa interaksi), MLP.
- Protokol bebas kebocoran: pembersihan deterministik, split 80/20 stratified dengan test terkunci, seluruh preprocessing di dalam Pipeline, test dipakai satu kali.
- Kestabilan: retraining bootstrap (B = 30), diukur dengan Kendall's W, korelasi Spearman berpasangan, overlap top-k (Jaccard), dan kosinus atribusi lokal.
- Penjelasan dibaca sebagai **asosiasi dalam model, bukan sebab-akibat**.

## Isi repository

| File | Keterangan |
|---|---|
| `default of credit card clients.xls` | Data mentah UCI (30.000 baris, header di baris kedua) |
| `stabilitas_penjelasan_kelompok4_none.ipynb` | Skenario utama: tanpa penanganan imbalance |
| `stabilitas_penjelasan_kelompok4_class_weight.ipynb` | Sensitivitas: class weight (satu split) |
| `stabilitas_penjelasan_kelompok4_smote.ipynb` | Sensitivitas: SMOTE di dalam fold/bootstrap (satu split) |
| `hasil_run.pdf` | Ringkasan hasil run penuh ketiga skenario |

Setiap notebook mandiri. Ketiganya identik kecuali nilai `IMBALANCE`.

## Cara menjalankan

1. Pasang Python 3.10 atau lebih baru dan pustaka di `requirements.txt`: pip install -r requirements.txt
2. (Sel pertama notebook juga memasang `interpret`, `shap`, `xgboost`, `imbalanced-learn`, `xlrd`, `openpyxl` bila belum ada.)
2. Taruh `default of credit card clients.xls` di folder yang sama dengan notebook
(di Google Colab: unggah lewat panel *Files*).
3. Buka salah satu notebook. Di sel konfigurasi:
- `QUICK = True` untuk uji cepat (subsampel, beberapa menit), **bukan** hasil final;
- `QUICK = False` untuk run penuh (`B_BOOT = 30`), memakan waktu lama.
4. Pilih *Run all*. Hasil ditulis ke `reports/<skenario>/` (CSV, PNG). Tabel stabilitas disimpan per model,
sehingga run yang terputus bisa dilanjutkan.

Dari terminal, pengaturan juga bisa lewat variabel lingkungan: `IMBALANCE` (`none`, `class_weight`, `smote`),
`QUICK`, `DATA_PATH`, `OUT_DIR`, `B_BOOT`.

Seed tetap `42`. Hasil bisa berbeda tipis bila versi pustaka berbeda.

## Hasil utama (skenario `none`, seed 42)

- ROC-AUC uji berkisar 0,758 sampai 0,776 (tertinggi XGBoost 0,776; XGB-1 dan EBM 0,770).
- Penjelasan paling stabil (Kendall's W): SHAP pada Random Forest 0,906; EBM (intrinsik) 0,838; SHAP pada XGBoost 0,816; koefisien LR 0,775; XGB-1 0,768.
- Permutation importance paling tidak stabil: W 0,457 sampai 0,696.
- Variabel `PAY_0` berada di peringkat satu pada semua kombinasi model dan metode.
- Kestabilan lebih tinggi bila 23 variabel dikelompokkan menjadi lima grup fitur (13 dari 13 kombinasi); ini asosiasi, bukan sebab.
- Skenario `class_weight` dan `SMOTE` hanya dijalankan pada satu split.

Tabel lengkap ada di `hasil_run.pdf` dan di folder `reports/` setelah notebook dijalankan.

## Sumber data

I.-C. Yeh and C.-H. Lien, "The comparisons of data mining techniques for the predictive accuracy of
probability of default of credit card clients," *Expert Systems with Applications*, vol. 36, no. 2,
pp. 2473-2480, 2009. Dataset: UCI Machine Learning Repository, *Default of Credit Card Clients*
(lihat halaman UCI untuk ketentuan penggunaan).

## Anggota

Kelompok 4, Supervised Machine Learning, ITS:
*1. Muhammad Razan Thariq Aqil*
*2. Agata Corinna Aulia Widyawati*
*3. Muhammad Kafanal Kafi*
*4. Bassa Baskara Desno Gabrihi*
*5. Naomy Athaya Jovany*
*6. Shafira Fajriyatul Hasanah*
