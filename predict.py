"""
predict.py — Prediksi Stok Baju menggunakan model KNN yang sudah disimpan
==========================================================================
Jalankan SETELAH main.py (agar knn_model.pkl sudah ada).
Cara pakai:
    python predict.py
"""

import joblib
import pandas as pd
import numpy as np

# ============================================================
# 1. Muat model pipeline dari file .pkl
# ============================================================
MODEL_PATH = "knn_model.pkl"
loaded = joblib.load(MODEL_PATH)

knn       = loaded["knn"]
scaler    = loaded["scaler"]
ord_enc   = loaded["ord_enc"]
num_cols  = loaded["numeric_cols"]
feat_cols = loaded["feature_cols"]

print("=" * 60)
print("   PREDIKSI STOK BAJU - KNN Inference")
print("=" * 60)
print(f"\n✅ Model berhasil dimuat dari '{MODEL_PATH}'")
print(f"   k = {loaded['best_k']}, threshold = {loaded['threshold']}")

# ============================================================
# 2. Siapkan data baru yang ingin diprediksi
#    ─ Isi sesuai kondisi produk yang ingin dicek
#    ─ Kolom yang dibutuhkan:
#        Bulan, Tahun, Ukuran, qty_lag1, qty_trend, qty_trend_sign,
#        Jenis_combet 24s, Jenis_combet 30s
# ============================================================
data_baru = pd.DataFrame([
    # Contoh 1: Baju combet 24s ukuran M, bulan Maret 2024
    #           qty bulan lalu = 40, tren turun (-10)
    {
        "Bulan"           : 3,
        "Tahun"           : 2024,
        "Ukuran"          : "m",
        "qty_lag1"        : 40.0,
        "qty_trend"       : -10.0,
        "qty_trend_sign"  : -1,
        "Jenis_combet 24s": 1,
        "Jenis_combet 30s": 0,
    },
    # Contoh 2: Baju combet 30s ukuran XL, bulan April 2024
    #           qty bulan lalu = 80, tren naik (+20)
    {
        "Bulan"           : 4,
        "Tahun"           : 2024,
        "Ukuran"          : "xl",
        "qty_lag1"        : 80.0,
        "qty_trend"       : 20.0,
        "qty_trend_sign"  : 1,
        "Jenis_combet 24s": 0,
        "Jenis_combet 30s": 1,
    },
    # Contoh 3: Baju combet 24s ukuran S, qty sangat rendah
    {
        "Bulan"           : 5,
        "Tahun"           : 2024,
        "Ukuran"          : "s",
        "qty_lag1"        : 15.0,
        "qty_trend"       : -5.0,
        "qty_trend_sign"  : -1,
        "Jenis_combet 24s": 1,
        "Jenis_combet 30s": 0,
    },
])

# ============================================================
# 3. Preprocessing — harus SAMA dengan saat training
# ============================================================

# 3a. Ordinal encode kolom 'Ukuran'
data_baru["Ukuran"] = ord_enc.transform(data_baru[["Ukuran"]])

# 3b. Pastikan urutan kolom konsisten dengan training
data_baru = data_baru[feat_cols]

# 3c. Scale kolom numerik menggunakan scaler yang sudah di-fit
data_baru[num_cols] = scaler.transform(data_baru[num_cols])

# ============================================================
# 4. Prediksi
# ============================================================
prediksi     = knn.predict(data_baru)
probabilitas = knn.predict_proba(data_baru)   # [prob_Aman, prob_Restock]

# ============================================================
# 5. Tampilkan hasil
# ============================================================
print(f"\n{'─'*65}")
print(f"{'#':<4} {'Kelas':<6} {'Label':<22} {'Prob Aman':>10} {'Prob Restock':>13}")
print(f"{'─'*65}")

for i, (kls, prob) in enumerate(zip(prediksi, probabilitas)):
    label = "⚠️  Perlu Restock" if kls == 1 else "✅  Aman"
    print(f"{i+1:<4} {kls:<6} {label:<22} {prob[0]*100:>9.1f}%  {prob[1]*100:>12.1f}%")

print(f"{'─'*65}")
print(f"\nKeterangan:")
print(f"  Kelas 1 (Perlu Restock) → qty terjual bulan ini diprediksi < {loaded['threshold']}")
print(f"  Kelas 0 (Aman)          → qty terjual bulan ini diprediksi ≥ {loaded['threshold']}")
