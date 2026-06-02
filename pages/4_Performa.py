"""
pages/4_Performa.py — Halaman Performa Model KNN
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.model_utils import model_ready, load_pipeline, get_model_info

st.set_page_config(page_title="Performa Model — StokKNN", page_icon="📈", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif !important; }
.stApp { background-color: #0f1117; color: #e8eaf0; }
[data-testid="stSidebar"] { background: linear-gradient(180deg,#111827,#0f1117); border-right:1px solid #1f2937; }
#MainMenu,footer,header { visibility:hidden; }
.section-header { font-size:1.5rem; font-weight:700; color:#f9fafb; margin-bottom:.3rem; }
.section-sub { font-size:.88rem; color:#6b7280; margin-bottom:1.2rem; }
.chart-card { background:#1f2937; border:1px solid #374151; border-radius:14px;
              padding:1.2rem 1.4rem; margin-bottom:1rem; }
.info-card { background: linear-gradient(135deg,#1e3a5f,#1e293b);
             border:1px solid #2563eb; border-radius:12px; padding:1.2rem 1.4rem; }
.metric-card { background: linear-gradient(135deg,#1f2937,#111827);
               border:1px solid #374151; border-radius:14px; padding:1.2rem 1.4rem; }
.metric-label { font-size:.75rem; font-weight:600; text-transform:uppercase;
    letter-spacing:.8px; color:#9ca3af; margin-bottom:.4rem; }
.metric-value { font-size:2rem; font-weight:800; line-height:1.1; }
.metric-sub { font-size:.8rem; color:#6b7280; margin-top:.3rem; }
hr { border-color:#1f2937 !important; margin:1.2rem 0 !important; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 👕 StokKNN")
    st.markdown("---")
    if model_ready():
        info = get_model_info()
        st.success(f"✅ Model Aktif — KNN k={info.get('k')}")
    else:
        st.error("❌ Model belum ada")

# ── Header ─────────────────────────────────────────────────────
st.markdown('<p class="section-header">📈 Performa Model KNN</p>', unsafe_allow_html=True)
st.markdown('<p class="section-sub">Evaluasi akurasi, confusion matrix, dan distribusi data training</p>', unsafe_allow_html=True)

if not model_ready():
    st.error("⚠️ **Model tidak ditemukan.** Jalankan `python main.py` terlebih dahulu.")
    st.stop()

# ── Load data untuk re-evaluasi ────────────────────────────────
DATASET_PATH = os.path.join(os.path.dirname(__file__), "..", "dataset.csv")

@st.cache_data
def run_evaluation():
    """Re-run preprocessing + evaluasi menggunakan pipeline yang tersimpan."""
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from sklearn.feature_selection import VarianceThreshold
    from sklearn.metrics import (confusion_matrix, accuracy_score,
                                  precision_recall_fscore_support)
    from imblearn.over_sampling import SMOTE

    pipeline = load_pipeline()
    df = pd.read_csv(DATASET_PATH)

    # === Reproduce preprocessing dari main.py ===
    df_model = df.drop(columns=["No"]).copy()
    SKU_GROUP = ["Jenis", "Warna", "Ukuran"]
    df_model = df_model.sort_values(SKU_GROUP + ["Tahun", "Bulan"]).reset_index(drop=True)
    df_model["qty_lag1"]       = df_model.groupby(SKU_GROUP)["Qty Terjual"].shift(1).fillna(0).astype(float)
    df_model["qty_trend"]      = (df_model["Qty Terjual"] - df_model["qty_lag1"]).astype(float)
    df_model["qty_trend_sign"] = np.sign(df_model["qty_trend"]).astype(int)
    df_model = df_model.drop(columns=["Warna"])

    df_encoded = pd.get_dummies(df_model, columns=["Jenis"], dtype=int)
    df_encoded["Ukuran"] = pipeline["ord_enc"].transform(df_encoded[["Ukuran"]])
    df_encoded["Target"] = (df_encoded["Qty Terjual"] < pipeline["threshold"]).astype(int)

    X = df_encoded.drop(columns=["Qty Terjual", "Target"])
    y = df_encoded["Target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=pipeline["random_state"], stratify=y
    )

    vt = pipeline["vt"]
    zero_cols = [c for c, k in zip(X_train.columns, vt.get_support()) if not k]
    if zero_cols:
        X_train = X_train.drop(columns=zero_cols)
        X_test  = X_test.drop(columns=zero_cols)

    num_cols = pipeline["numeric_cols"]
    scaler   = pipeline["scaler"]
    X_train_sc = X_train.copy().reset_index(drop=True)
    X_test_sc  = X_test.copy().reset_index(drop=True)
    X_train_sc[num_cols] = scaler.transform(X_train[num_cols])
    X_test_sc[num_cols]  = scaler.transform(X_test[num_cols])

    knn = pipeline["knn"]
    y_pred = knn.predict(X_test_sc)
    proba  = knn.predict_proba(X_test_sc)

    cm = confusion_matrix(y_test, y_pred)
    acc = accuracy_score(y_test, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, labels=[0, 1])

    return {
        "cm": cm, "acc": acc,
        "prec": prec, "rec": rec, "f1": f1,
        "y_test": y_test.values, "y_pred": y_pred,
        "proba": proba,
        "n_train": len(X_train), "n_test": len(X_test),
        "feature_cols": list(X_train_sc.columns),
    }

with st.spinner("Memuat data evaluasi..."):
    try:
        ev = run_evaluation()
    except Exception as e:
        st.error(f"Gagal evaluasi: {e}")
        st.stop()

info = get_model_info()
cm   = ev["cm"]
tn, fp, fn, tp = cm.ravel()

# ── Row 1: Metric Cards ─────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
metrics = [
    (c1, "Accuracy",  f"{ev['acc']*100:.2f}%",  "keseluruhan",         "#60a5fa"),
    (c2, "Precision", f"{ev['prec'][1]*100:.2f}%", "kelas Restock",     "#f97316"),
    (c3, "Recall",    f"{ev['rec'][1]*100:.2f}%",  "kelas Restock",     "#34d399"),
    (c4, "F1-Score",  f"{ev['f1'][1]*100:.2f}%",   "kelas Restock",     "#a78bfa"),
]
for col, label, val, sub, color in metrics:
    col.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value" style="color:{color};">{val}</div>
        <div class="metric-sub">{sub}</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Row 2: Confusion Matrix + Bar Metrics ─────────────────────
col_cm, col_bar = st.columns([1, 1.5])

with col_cm:
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.markdown("**🎯 Confusion Matrix**")
    cm_labels = ["Aman (0)", "Restock (1)"]
    fig_cm = go.Figure(go.Heatmap(
        z=cm,
        x=cm_labels, y=cm_labels,
        colorscale=[[0, "#0f1117"], [0.5, "#1e3a5f"], [1, "#2563eb"]],
        showscale=False,
        text=[[str(v) for v in row] for row in cm],
        texttemplate="<b>%{text}</b>",
        textfont=dict(size=22, color="white"),
        hovertemplate="Aktual: %{y}<br>Prediksi: %{x}<br>Count: %{z}<extra></extra>",
    ))
    fig_cm.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e8eaf0", family="Inter"),
        xaxis=dict(title="Prediksi", side="bottom"),
        yaxis=dict(title="Aktual", autorange="reversed"),
        margin=dict(t=10,b=10,l=0,r=0), height=300,
    )
    st.plotly_chart(fig_cm, use_container_width=True)

    st.markdown(f"""
    <div style="font-size:.8rem; color:#9ca3af; line-height:2; margin-top:.5rem;">
        ✅ <b>TN</b> (Benar Aman)  &nbsp;: {tn}<br>
        ✅ <b>TP</b> (Benar Restock): {tp}<br>
        ⚠️ <b>FP</b> (Salah → Restock): {fp}<br>
        🚨 <b>FN</b> (Salah → Aman)   : {fn}
    </div>
    """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

with col_bar:
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.markdown("**📊 Precision / Recall / F1 per Kelas**")

    classes = ["Aman (0)", "Restock (1)"]
    fig_met = go.Figure()
    color_met = {"Precision": "#3b82f6", "Recall": "#10b981", "F1-Score": "#f97316"}
    for i, (metric_name, vals) in enumerate([
        ("Precision", ev["prec"]),
        ("Recall",    ev["rec"]),
        ("F1-Score",  ev["f1"]),
    ]):
        fig_met.add_trace(go.Bar(
            name=metric_name, x=classes, y=vals,
            marker_color=color_met[metric_name],
            text=[f"{v:.2f}" for v in vals],
            textposition="outside",
            marker_line_width=0,
        ))

    fig_met.add_hline(
        y=ev["acc"], line_dash="dash", line_color="#e8eaf0", line_width=1.5,
        annotation_text=f"Accuracy = {ev['acc']*100:.1f}%",
        annotation_font_color="#e8eaf0", annotation_font_size=11,
    )
    fig_met.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e8eaf0", family="Inter"),
        barmode="group",
        xaxis=dict(gridcolor="#1f2937"),
        yaxis=dict(gridcolor="#1f2937", range=[0, 1.15], title="Score"),
        legend=dict(orientation="h", y=1.12),
        margin=dict(t=30,b=10,l=0,r=0), height=330,
    )
    st.plotly_chart(fig_met, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

# ── Row 3: Info Model ──────────────────────────────────────────
st.markdown("---")
col_info1, col_info2, col_info3 = st.columns(3)

with col_info1:
    st.markdown(f"""
    <div class="info-card">
        <div style="font-size:.75rem; font-weight:600; color:#93c5fd; text-transform:uppercase; letter-spacing:.8px; margin-bottom:.8rem;">⚙️ Konfigurasi Model</div>
        <div style="font-size:.88rem; color:#d1d5db; line-height:2.0;">
            <b>Algoritma</b>: K-Nearest Neighbors<br>
            <b>k (n_neighbors)</b>: {info.get('k')}<br>
            <b>Metric jarak</b>: manhattan<br>
            <b>Weights</b>: distance<br>
            <b>Threshold</b>: Qty &lt; {info.get('threshold')} → Restock
        </div>
    </div>
    """, unsafe_allow_html=True)

with col_info2:
    st.markdown(f"""
    <div class="info-card">
        <div style="font-size:.75rem; font-weight:600; color:#93c5fd; text-transform:uppercase; letter-spacing:.8px; margin-bottom:.8rem;">📐 Preprocessing</div>
        <div style="font-size:.88rem; color:#d1d5db; line-height:2.0;">
            <b>Scaler</b>: MinMaxScaler<br>
            <b>Encoding Jenis</b>: One Hot Encoding<br>
            <b>Encoding Ukuran</b>: Ordinal (s→0 … 3l→5)<br>
            <b>Imbalance</b>: SMOTE oversampling<br>
            <b>Split</b>: 70% train · 30% test (stratified)
        </div>
    </div>
    """, unsafe_allow_html=True)

with col_info3:
    st.markdown(f"""
    <div class="info-card">
        <div style="font-size:.75rem; font-weight:600; color:#93c5fd; text-transform:uppercase; letter-spacing:.8px; margin-bottom:.8rem;">📦 Data Split</div>
        <div style="font-size:.88rem; color:#d1d5db; line-height:2.0;">
            <b>Total data</b>: {ev['n_train'] + ev['n_test']} records<br>
            <b>Train set</b>: {ev['n_train']} data<br>
            <b>Test set</b>: {ev['n_test']} data<br>
            <b>Fitur</b>: {len(ev['feature_cols'])} kolom<br>
            <b>Random state</b>: {info.get('random_state')}
        </div>
    </div>
    """, unsafe_allow_html=True)

# ── Row 4: Fitur yang digunakan ────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.markdown('<div class="chart-card">', unsafe_allow_html=True)
st.markdown("**🔢 Fitur yang Digunakan Model**")
feat_html = " ".join([
    f'<span style="display:inline-block; background:#1e293b; border:1px solid #334155; border-radius:99px; padding:.3rem .9rem; font-size:.82rem; color:#60a5fa; margin:.2rem; font-family:monospace;">{f}</span>'
    for f in ev["feature_cols"]
])
st.markdown(feat_html, unsafe_allow_html=True)
st.markdown("</div>", unsafe_allow_html=True)
