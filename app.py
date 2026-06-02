"""
app.py — Entry point Streamlit StokKNN
Jalankan: streamlit run app.py
"""

import streamlit as st

# ── Konfigurasi halaman (WAJIB sebelum import apapun dari st) ──
st.set_page_config(
    page_title="StokKNN — Prediksi Stok Baju",
    page_icon="👕",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS Global (dark theme + typography) ───────────────────────
st.markdown("""
<style>
/* Import Google Font Inter */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* Reset & base */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
}

/* Dark background main area */
.stApp {
    background-color: #0f1117;
    color: #e8eaf0;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #111827 0%, #0f1117 100%);
    border-right: 1px solid #1f2937;
}

/* Sidebar title */
.sidebar-brand {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 1.2rem 0 0.5rem 0;
    font-size: 1.4rem;
    font-weight: 800;
    color: #e8eaf0;
    letter-spacing: -0.5px;
}

/* Model status badge */
.model-badge {
    background: linear-gradient(135deg, #064e3b, #065f46);
    border: 1px solid #10b981;
    border-radius: 10px;
    padding: 0.75rem 1rem;
    margin: 1rem 0;
    font-size: 0.82rem;
}
.model-badge-error {
    background: linear-gradient(135deg, #7f1d1d, #991b1b);
    border: 1px solid #ef4444;
    border-radius: 10px;
    padding: 0.75rem 1rem;
    margin: 1rem 0;
    font-size: 0.82rem;
}

/* Metric card */
.metric-card {
    background: linear-gradient(135deg, #1f2937, #111827);
    border: 1px solid #374151;
    border-radius: 14px;
    padding: 1.2rem 1.4rem;
    transition: transform 0.2s, box-shadow 0.2s;
}
.metric-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 24px rgba(0,0,0,0.4);
}
.metric-label {
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    color: #9ca3af;
    margin-bottom: 0.4rem;
}
.metric-value {
    font-size: 2rem;
    font-weight: 800;
    line-height: 1.1;
}
.metric-sub {
    font-size: 0.8rem;
    color: #6b7280;
    margin-top: 0.3rem;
}

/* Section header */
.section-header {
    font-size: 1.5rem;
    font-weight: 700;
    color: #f9fafb;
    margin-bottom: 0.3rem;
}
.section-sub {
    font-size: 0.88rem;
    color: #6b7280;
    margin-bottom: 1.5rem;
}

/* Result cards */
.result-restock {
    background: linear-gradient(135deg, #450a0a, #7f1d1d);
    border: 2px solid #ef4444;
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
}
.result-aman {
    background: linear-gradient(135deg, #052e16, #064e3b);
    border: 2px solid #10b981;
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
}
.result-label {
    font-size: 2.2rem;
    font-weight: 900;
    letter-spacing: -1px;
    margin: 0.5rem 0;
}
.result-sub {
    font-size: 0.9rem;
    color: #d1d5db;
}

/* Chart container */
.chart-card {
    background: #1f2937;
    border: 1px solid #374151;
    border-radius: 14px;
    padding: 1rem;
    margin-bottom: 1rem;
}

/* Input form card */
.form-card {
    background: #1f2937;
    border: 1px solid #374151;
    border-radius: 14px;
    padding: 1.5rem;
}

/* Table styling */
.stDataFrame {
    border-radius: 10px !important;
    overflow: hidden !important;
}

/* Divider */
hr {
    border-color: #1f2937 !important;
    margin: 1.5rem 0 !important;
}

/* Hide streamlit default menu & footer */
#MainMenu { visibility: hidden; }
footer    { visibility: hidden; }
header    { visibility: hidden; }

/* Button */
.stButton > button {
    background: linear-gradient(135deg, #2563eb, #1d4ed8) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    padding: 0.6rem 1.5rem !important;
    width: 100% !important;
    transition: all 0.2s !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #1d4ed8, #1e40af) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 14px rgba(37,99,235,0.4) !important;
}

/* Selectbox / input */
.stSelectbox > div > div,
.stNumberInput > div > div > input {
    background-color: #111827 !important;
    border: 1px solid #374151 !important;
    border-radius: 8px !important;
    color: #e8eaf0 !important;
}
</style>
""", unsafe_allow_html=True)

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from utils.model_utils import model_ready, get_model_info

# ── Sidebar ────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-brand">👕 StokKNN</div>', unsafe_allow_html=True)
    st.markdown("---")

    # Status model
    if model_ready():
        info = get_model_info()
        st.markdown(f"""
        <div class="model-badge">
            ✅ <strong>Model Aktif</strong><br>
            <span style="color:#6ee7b7; font-size:0.78rem;">
            KNN k={info.get('k')} · manhattan · SMOTE
            </span>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="model-badge-error">
            ❌ <strong>Model Belum Ada</strong><br>
            <span style="color:#fca5a5; font-size:0.78rem;">
            Jalankan <code>python main.py</code> dahulu
            </span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <div style="font-size:0.75rem; color:#6b7280; line-height:1.8;">
        <b style="color:#9ca3af;">Dataset</b><br>
        📅 Jan 2024 – Des 2025<br>
        🏷️ combet 24s · combet 30s<br>
        📐 S · M · L · XL · 2L · 3L<br><br>
        <b style="color:#9ca3af;">Threshold Restock</b><br>
        Qty &lt; 50 → ⚠️ Perlu Restock<br>
        Qty ≥ 50 → ✅ Aman
    </div>
    """, unsafe_allow_html=True)

# ── Halaman utama: redirect ke Dashboard ───────────────────────
st.markdown('<p class="section-header">👋 Selamat Datang di StokKNN Lunart Corp</p>', unsafe_allow_html=True)
st.markdown('<p class="section-sub">Gunakan navigasi di sidebar kiri untuk membuka halaman.</p>', unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4)
pages = [
    ("🏠", "Dashboard", "Ringkasan data & statistik utama", "pages/1_Dashboard.py"),
    ("🔮", "Prediksi Stok", "Input produk → prediksi real-time", "pages/2_Prediksi.py"),
    ("📊", "EDA & Analisis", "Grafik interaktif eksplorasi data", "pages/3_EDA.py"),
    ("📈", "Performa Model", "Evaluasi akurasi & confusion matrix", "pages/4_Performa.py"),
]
for col, (icon, title, desc, _) in zip([col1, col2, col3, col4], pages):
    col.markdown(f"""
    <div class="metric-card" style="text-align:center; cursor:pointer;">
        <div style="font-size:2rem;">{icon}</div>
        <div style="font-weight:700; color:#e8eaf0; margin:0.4rem 0;">{title}</div>
        <div style="font-size:0.8rem; color:#6b7280;">{desc}</div>
    </div>
    """, unsafe_allow_html=True)
