"""
utils/model_utils.py
Fungsi-fungsi helper: load model, preprocessing, prediksi
"""

import joblib
import pandas as pd
import numpy as np
import os

MODEL_PATH = "knn_model.pkl"

# Cache agar tidak load ulang setiap render
_pipeline_cache = None


def load_pipeline():
    """Muat model pipeline dari knn_model.pkl (dengan cache)."""
    global _pipeline_cache
    if _pipeline_cache is None:
        if not os.path.exists(MODEL_PATH):
            return None
        _pipeline_cache = joblib.load(MODEL_PATH)
    return _pipeline_cache


def model_ready() -> bool:
    """Cek apakah knn_model.pkl tersedia."""
    return os.path.exists(MODEL_PATH)


def predict_single(jenis: str, ukuran: str, bulan: int, tahun: int,
                   qty_lag1: float, qty_trend: float) -> dict:
    """
    Prediksi satu produk.

    Returns dict:
        label       : 'Perlu Restock' | 'Aman'
        kelas       : 1 | 0
        prob_restock: float (0-1)
        prob_aman   : float (0-1)
    """
    pipeline = load_pipeline()
    if pipeline is None:
        raise FileNotFoundError("knn_model.pkl tidak ditemukan. Jalankan main.py terlebih dahulu.")

    knn      = pipeline["knn"]
    scaler   = pipeline["scaler"]
    ord_enc  = pipeline["ord_enc"]
    num_cols = pipeline["numeric_cols"]
    feat_cols = pipeline["feature_cols"]

    qty_trend_sign = int(np.sign(qty_trend))

    # Buat dataframe input
    row = {
        "Bulan"            : bulan,
        "Tahun"            : tahun,
        "Ukuran"           : ukuran,
        "qty_lag1"         : float(qty_lag1),
        "qty_trend"        : float(qty_trend),
        "qty_trend_sign"   : qty_trend_sign,
        "Jenis_combet 24s" : 1 if jenis == "combet 24s" else 0,
        "Jenis_combet 30s" : 1 if jenis == "combet 30s" else 0,
    }
    df_input = pd.DataFrame([row])

    # Ordinal encode Ukuran
    df_input["Ukuran"] = ord_enc.transform(df_input[["Ukuran"]])

    # Pastikan urutan kolom sama dengan training
    df_input = df_input[feat_cols]

    # Scale numeric cols
    df_input[num_cols] = scaler.transform(df_input[num_cols])

    # Prediksi
    kelas = int(knn.predict(df_input)[0])
    proba = knn.predict_proba(df_input)[0]   # [prob_aman, prob_restock]

    return {
        "label"        : "Perlu Restock" if kelas == 1 else "Aman",
        "kelas"        : kelas,
        "prob_restock" : float(proba[1]),
        "prob_aman"    : float(proba[0]),
    }


def get_model_info() -> dict:
    """Kembalikan metadata model."""
    pipeline = load_pipeline()
    if pipeline is None:
        return {}
    return {
        "k"           : pipeline.get("best_k"),
        "threshold"   : pipeline.get("threshold"),
        "random_state": pipeline.get("random_state"),
        "ukuran_order": pipeline.get("ukuran_order"),
        "feature_cols": pipeline.get("feature_cols"),
    }
