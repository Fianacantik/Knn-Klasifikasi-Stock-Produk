"""
pages/1_Dashboard.py — Halaman Dashboard
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.model_utils import model_ready, get_model_info

st.set_page_config(page_title="Dashboard — StokKNN", page_icon="🏠", layout="wide")

# ── Inject CSS ─────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif !important; }
.stApp { background-color: #0f1117; color: #e8eaf0; }
[data-testid="stSidebar"] { background: linear-gradient(180deg,#111827,#0f1117); border-right:1px solid #1f2937; }
#MainMenu,footer,header { visibility:hidden; }
.metric-card {
    background: linear-gradient(135deg,#1f2937,#111827);
    border: 1px solid #374151; border-radius:14px;
    padding:1.2rem 1.4rem; transition: transform .2s, box-shadow .2s;
}
.metric-card:hover { transform:translateY(-2px); box-shadow:0 8px 24px rgba(0,0,0,.4); }
.metric-label { font-size:.75rem; font-weight:600; text-transform:uppercase;
    letter-spacing:.8px; color:#9ca3af; margin-bottom:.4rem; }
.metric-value { font-size:2rem; font-weight:800; line-height:1.1; }
.metric-sub { font-size:.8rem; color:#6b7280; margin-top:.3rem; }
.section-header { font-size:1.5rem; font-weight:700; color:#f9fafb; margin-bottom:.3rem; }
.section-sub { font-size:.88rem; color:#6b7280; margin-bottom:1.2rem; }
.chart-card { background:#1f2937; border:1px solid #374151; border-radius:14px; padding:1rem; margin-bottom:1rem; }
hr { border-color:#1f2937 !important; margin:1.2rem 0 !important; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar info ───────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 👕 StokKNN")
    st.markdown("---")
    if model_ready():
        info = get_model_info()
        st.success(f"✅ Model Aktif — KNN k={info.get('k')}")
    else:
        st.error("❌ Model belum ada\n\nJalankan `python main.py`")

# ── Load dataset ───────────────────────────────────────────────
DATASET_PATH = os.path.join(os.path.dirname(__file__), "..", "dataset.csv")

@st.cache_data
def load_data():
    df = pd.read_csv(DATASET_PATH)
    df["Target"]  = (df["Qty Terjual"] < 50).astype(int)
    df["Periode"] = df["Tahun"].astype(str) + "-" + df["Bulan"].astype(str).str.zfill(2)
    return df

df = load_data()

# ── Header ─────────────────────────────────────────────────────
st.markdown('<p class="section-header">🏠 Dashboard — Prediksi Stok Baju</p>', unsafe_allow_html=True)
st.markdown('<p class="section-sub">Sistem Klasifikasi Restock berbasis K-Nearest Neighbor</p>', unsafe_allow_html=True)

# ── Row 1: Metric Cards ─────────────────────────────────────────
total     = len(df)
restock_n = df["Target"].sum()
aman_n    = total - restock_n
pct_rs    = restock_n / total * 100
avg_qty   = df["Qty Terjual"].mean()

if model_ready():
    info     = get_model_info()
    best_k   = info.get("k", "—")
    threshold = info.get("threshold", 50)
else:
    best_k, threshold = "—", 50

c1, c2, c3, c4 = st.columns(4)
cards = [
    (c1, "Total Data", f"{total:,}", "records", "#60a5fa"),
    (c2, "Perlu Restock", f"{restock_n}", f"{pct_rs:.1f}% dari total", "#f87171"),
    (c3, "Rata-rata Qty", f"{avg_qty:.1f}", "unit per transaksi", "#34d399"),
    (c4, "K Tetangga (KNN)", f"k = {best_k}", f"Threshold Qty < {threshold}", "#a78bfa"),
]
for col, label, value, sub, color in cards:
    col.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value" style="color:{color};">{value}</div>
        <div class="metric-sub">{sub}</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Row 2: Donut + Bar chart ────────────────────────────────────
col_left, col_right = st.columns([1, 1.6])

with col_left:
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.markdown("**📊 Distribusi Kelas**")
    fig_donut = go.Figure(go.Pie(
        labels=["Aman", "Perlu Restock"],
        values=[aman_n, restock_n],
        hole=0.55,
        marker=dict(colors=["#3b82f6", "#ef4444"],
                    line=dict(color="#0f1117", width=3)),
        textfont=dict(family="Inter", size=13),
        hovertemplate="<b>%{label}</b><br>%{value} data (%{percent})<extra></extra>",
    ))
    fig_donut.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e8eaf0", family="Inter"),
        legend=dict(orientation="h", yanchor="bottom", y=-0.15, font=dict(size=12)),
        margin=dict(t=10, b=10, l=10, r=10),
        annotations=[dict(text=f"<b>{total}</b><br><span style='font-size:10px'>Total</span>",
                          x=0.5, y=0.5, font=dict(size=16, color="#e8eaf0"), showarrow=False)],
        height=280,
    )
    st.plotly_chart(fig_donut, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

with col_right:
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.markdown("**📐 Rata-rata Qty Terjual per Ukuran**")
    UKURAN_ORDER = ["s", "m", "l", "xl", "2l", "3l"]
    ukuran_valid = [u for u in UKURAN_ORDER if u in df["Ukuran"].unique()]
    ukuran_avg   = df.groupby("Ukuran")["Qty Terjual"].mean().reindex(ukuran_valid)
    fig_bar = px.bar(
        x=ukuran_avg.index.str.upper(),
        y=ukuran_avg.values,
        labels={"x": "Ukuran", "y": "Rata-rata Qty"},
        color=ukuran_avg.values,
        color_continuous_scale=["#1e40af", "#3b82f6", "#60a5fa"],
        text=ukuran_avg.values.round(1),
    )
    fig_bar.update_traces(texttemplate="%{text}", textposition="outside",
                          marker_line_width=0)
    fig_bar.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e8eaf0", family="Inter"),
        coloraxis_showscale=False,
        xaxis=dict(gridcolor="#1f2937"),
        yaxis=dict(gridcolor="#1f2937"),
        margin=dict(t=15, b=5, l=0, r=0),
        height=280,
    )
    st.plotly_chart(fig_bar, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

# ── Row 3: Tren Penjualan ───────────────────────────────────────
st.markdown('<div class="chart-card">', unsafe_allow_html=True)
st.markdown("**📈 Tren Penjualan per Bulan-Tahun**")

tren = df.groupby(["Tahun", "Bulan", "Periode"])["Qty Terjual"].sum().reset_index()
tren = tren.sort_values(["Tahun", "Bulan"])

fig_tren = go.Figure()
for tahun, color in zip(sorted(df["Tahun"].unique()), ["#f97316", "#3b82f6"]):
    d = tren[tren["Tahun"] == tahun]
    fig_tren.add_trace(go.Scatter(
        x=d["Periode"], y=d["Qty Terjual"],
        mode="lines+markers",
        name=str(tahun),
        line=dict(color=color, width=2.5),
        marker=dict(size=7, symbol="circle"),
        hovertemplate="<b>%{x}</b><br>Total Qty: %{y}<extra></extra>",
    ))

fig_tren.update_layout(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#e8eaf0", family="Inter"),
    xaxis=dict(tickangle=-45, gridcolor="#1f2937", tickfont=dict(size=10)),
    yaxis=dict(gridcolor="#1f2937", title="Total Qty Terjual"),
    legend=dict(orientation="h", yanchor="bottom", y=1.02),
    margin=dict(t=20, b=10, l=0, r=0),
    height=320,
    hovermode="x unified",
)
st.plotly_chart(fig_tren, use_container_width=True)
st.markdown("</div>", unsafe_allow_html=True)

# ── Row 4: Tabel Statistik Ringkas ─────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
col_a, col_b = st.columns(2)

with col_a:
    st.markdown("**📋 Statistik per Jenis Baju**")
    stat_jenis = df.groupby("Jenis")["Qty Terjual"].agg(
        Total="sum", Rata2="mean", Maks="max", Restock=lambda x: (x < 50).sum()
    ).round(1).reset_index()
    stat_jenis.columns = ["Jenis", "Total Qty", "Rata-rata", "Maks", "Jml Restock"]
    st.dataframe(stat_jenis, use_container_width=True, hide_index=True)

with col_b:
    st.markdown("**📋 Statistik per Ukuran**")
    stat_ukuran = df.groupby("Ukuran")["Qty Terjual"].agg(
        Total="sum", Rata2="mean", Maks="max", Restock=lambda x: (x < 50).sum()
    ).round(1).reindex(ukuran_valid).reset_index()
    stat_ukuran.columns = ["Ukuran", "Total Qty", "Rata-rata", "Maks", "Jml Restock"]
    st.dataframe(stat_ukuran, use_container_width=True, hide_index=True)
