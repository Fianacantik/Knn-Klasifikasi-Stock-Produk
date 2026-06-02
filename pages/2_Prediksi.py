"""
pages/2_Prediksi.py — Halaman Prediksi Stok Real-time
"""

import streamlit as st
import pandas as pd
from datetime import datetime
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.model_utils import model_ready, predict_single, get_model_info

st.set_page_config(page_title="Prediksi Stok — StokKNN", page_icon="🔮", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif !important; }
.stApp { background-color: #0f1117; color: #e8eaf0; }
[data-testid="stSidebar"] { background: linear-gradient(180deg,#111827,#0f1117); border-right:1px solid #1f2937; }
#MainMenu,footer,header { visibility:hidden; }
.section-header { font-size:1.5rem; font-weight:700; color:#f9fafb; margin-bottom:.3rem; }
.section-sub { font-size:.88rem; color:#6b7280; margin-bottom:1.5rem; }
.form-card { background:#1f2937; border:1px solid #374151; border-radius:14px; padding:1.5rem 1.8rem; }
.result-restock {
    background: linear-gradient(135deg,#450a0a,#7f1d1d);
    border:2px solid #ef4444; border-radius:16px;
    padding:2rem; text-align:center;
}
.result-aman {
    background: linear-gradient(135deg,#052e16,#064e3b);
    border:2px solid #10b981; border-radius:16px;
    padding:2rem; text-align:center;
}
.result-label { font-size:2.2rem; font-weight:900; letter-spacing:-1px; margin:.4rem 0; }
.result-sub { font-size:.88rem; color:#d1d5db; margin-top:.3rem; }
.prob-bar-wrap { background:#374151; border-radius:99px; height:10px; margin:.3rem 0 .8rem; overflow:hidden; }
.prob-bar-aman    { background:linear-gradient(90deg,#3b82f6,#60a5fa); height:100%; border-radius:99px; }
.prob-bar-restock { background:linear-gradient(90deg,#ef4444,#f97316); height:100%; border-radius:99px; }
.rec-box { background:#111827; border:1px solid #374151; border-radius:10px; padding:.9rem 1.1rem;
           font-size:.84rem; color:#d1d5db; margin-top:1rem; line-height:1.6; }
.info-box { background:#1e293b; border-left:3px solid #3b82f6; border-radius:6px;
            padding:.7rem 1rem; font-size:.8rem; color:#94a3b8; margin-top:.8rem; }
.stButton > button {
    background: linear-gradient(135deg,#2563eb,#1d4ed8) !important;
    color:white !important; border:none !important; border-radius:10px !important;
    font-weight:600 !important; font-size:.95rem !important; padding:.65rem 1.5rem !important;
    width:100% !important; transition:all .2s !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg,#1d4ed8,#1e40af) !important;
    box-shadow:0 4px 14px rgba(37,99,235,.4) !important;
}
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
        st.error("❌ Model belum ada\n\nJalankan `python main.py`")

# ── Header ─────────────────────────────────────────────────────
st.markdown('<p class="section-header">🔮 Prediksi Stok</p>', unsafe_allow_html=True)
st.markdown('<p class="section-sub">Masukkan detail produk untuk mendapatkan prediksi kebutuhan restock secara real-time.</p>', unsafe_allow_html=True)

# Inisialisasi riwayat di session state
if "history" not in st.session_state:
    st.session_state.history = []

# ── Guard: cek model ───────────────────────────────────────────
if not model_ready():
    st.error("⚠️ **Model tidak ditemukan.** Jalankan `python main.py` terlebih dahulu untuk menghasilkan `knn_model.pkl`.")
    st.stop()

info = get_model_info()

# ── Layout: Form (kiri) | Hasil (kanan) ───────────────────────
col_form, col_result = st.columns([1, 1.1], gap="large")

with col_form:
    st.markdown('<div class="form-card">', unsafe_allow_html=True)
    st.markdown("#### 📝 Input Data Produk")
    st.markdown("")

    jenis  = st.selectbox("Jenis Baju", ["combet 24s", "combet 30s"], key="jenis")
    ukuran = st.selectbox("Ukuran", ["s", "m", "l", "xl", "2l", "3l"],
                          format_func=lambda x: x.upper(), key="ukuran")

    col_bl, col_thn = st.columns(2)
    with col_bl:
        bulan = st.number_input("Bulan (1–12)", min_value=1, max_value=12, value=1, key="bulan")
    with col_thn:
        tahun = st.number_input("Tahun", min_value=2020, max_value=2030, value=2025, key="tahun")

    qty_lag1 = st.number_input(
        "Qty Terjual Bulan Lalu",
        min_value=0.0, max_value=9999.0, value=40.0, step=1.0,
        help="Jumlah unit yang terjual pada bulan sebelumnya",
        key="qty_lag1"
    )
    qty_sekarang = st.number_input(
        "Qty Terjual Bulan Ini (estimasi)",
        min_value=0.0, max_value=9999.0, value=30.0, step=1.0,
        help="Estimasi qty bulan ini — dipakai untuk hitung qty_trend otomatis",
        key="qty_now"
    )

    qty_trend = qty_sekarang - qty_lag1
    qty_trend_sign = 1 if qty_trend > 0 else (-1 if qty_trend < 0 else 0)

    tanda = "📈 Naik" if qty_trend > 0 else ("📉 Turun" if qty_trend < 0 else "➡️ Sama")
    st.markdown(f"""
    <div class="info-box">
        🔢 <b>qty_trend</b> = {qty_trend:+.0f} &nbsp;·&nbsp;
        <b>Arah tren</b>: {tanda}
        &nbsp;(dihitung otomatis)
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    predict_btn = st.button("🔮 Prediksi Sekarang", key="btn_predict")
    st.markdown("</div>", unsafe_allow_html=True)

with col_result:
    if predict_btn:
        with st.spinner("Menghitung prediksi..."):
            result = predict_single(
                jenis=jenis, ukuran=ukuran,
                bulan=int(bulan), tahun=int(tahun),
                qty_lag1=qty_lag1, qty_trend=qty_trend
            )

        kelas        = result["kelas"]
        label        = result["label"]
        prob_restock = result["prob_restock"]
        prob_aman    = result["prob_aman"]

        # Card hasil
        if kelas == 1:
            st.markdown(f"""
            <div class="result-restock">
                <div style="font-size:2.8rem;">⚠️</div>
                <div class="result-label" style="color:#fca5a5;">{label.upper()}</div>
                <div class="result-sub">
                    Produk <b>{jenis.upper()} / {ukuran.upper()}</b> diprediksi membutuhkan restock<br>
                    Qty bulan ini diprediksi di bawah {info.get('threshold')} unit
                </div>
            </div>
            """, unsafe_allow_html=True)
            rekomendasi = "🚨 Segera lakukan pemesanan restock untuk produk ini. Stok diprediksi akan habis atau tidak mencukupi permintaan."
        else:
            st.markdown(f"""
            <div class="result-aman">
                <div style="font-size:2.8rem;">✅</div>
                <div class="result-label" style="color:#6ee7b7;">{label.upper()}</div>
                <div class="result-sub">
                    Produk <b>{jenis.upper()} / {ukuran.upper()}</b> diprediksi dalam kondisi aman<br>
                    Qty bulan ini diprediksi ≥ {info.get('threshold')} unit
                </div>
            </div>
            """, unsafe_allow_html=True)
            rekomendasi = "✅ Stok produk ini diprediksi aman. Pantau terus tren penjualan setiap bulan untuk deteksi dini."

        # Probabilitas
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f"""
        <div style="font-size:.85rem; color:#9ca3af; margin-bottom:.4rem;">🎯 <b>Probabilitas Prediksi</b></div>
        <div style="display:flex; justify-content:space-between; font-size:.82rem; color:#d1d5db; margin-bottom:.2rem;">
            <span>✅ Aman</span><span><b>{prob_aman*100:.1f}%</b></span>
        </div>
        <div class="prob-bar-wrap">
            <div class="prob-bar-aman" style="width:{prob_aman*100:.1f}%;"></div>
        </div>
        <div style="display:flex; justify-content:space-between; font-size:.82rem; color:#d1d5db; margin-bottom:.2rem;">
            <span>⚠️ Perlu Restock</span><span><b>{prob_restock*100:.1f}%</b></span>
        </div>
        <div class="prob-bar-wrap">
            <div class="prob-bar-restock" style="width:{prob_restock*100:.1f}%;"></div>
        </div>
        """, unsafe_allow_html=True)

        # Info model + rekomendasi
        st.markdown(f"""
        <div class="info-box">
            ℹ️ KNN k={info.get('k')} · metric=manhattan · SMOTE · threshold={info.get('threshold')}
        </div>
        <div class="rec-box">
            💡 <b>Rekomendasi:</b> {rekomendasi}
        </div>
        """, unsafe_allow_html=True)

        # Simpan ke riwayat
        st.session_state.history.insert(0, {
            "Waktu"    : datetime.now().strftime("%H:%M:%S"),
            "Jenis"    : jenis,
            "Ukuran"   : ukuran.upper(),
            "Bulan"    : int(bulan),
            "Qty Lag"  : int(qty_lag1),
            "Δ Trend"  : f"{qty_trend:+.0f}",
            "Hasil"    : label,
            "P(Restock)": f"{prob_restock*100:.1f}%",
        })

    else:
        # Placeholder sebelum prediksi
        st.markdown("""
        <div style="background:#1f2937; border:2px dashed #374151; border-radius:16px;
                    padding:3rem 2rem; text-align:center; color:#4b5563;">
            <div style="font-size:3rem; margin-bottom:1rem;">🔮</div>
            <div style="font-weight:600; font-size:1.1rem; color:#6b7280;">
                Hasil prediksi akan muncul di sini
            </div>
            <div style="font-size:.84rem; margin-top:.5rem;">
                Isi form di sebelah kiri, lalu klik<br>
                <b style="color:#3b82f6;">Prediksi Sekarang</b>
            </div>
        </div>
        """, unsafe_allow_html=True)

# ── Riwayat Prediksi ───────────────────────────────────────────
if st.session_state.history:
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("---")
    colh1, colh2 = st.columns([3, 1])
    with colh1:
        st.markdown("#### 🕐 Riwayat Prediksi (Session Ini)")
    with colh2:
        if st.button("🗑️ Hapus Riwayat", key="clear_history"):
            st.session_state.history = []
            st.rerun()

    df_hist = pd.DataFrame(st.session_state.history[:15])

    def color_hasil(val):
        if val == "Perlu Restock":
            return "color: #f87171; font-weight: 600;"
        return "color: #34d399; font-weight: 600;"

    st.dataframe(
        df_hist.style.applymap(color_hasil, subset=["Hasil"]),
        use_container_width=True,
        hide_index=True,
    )
