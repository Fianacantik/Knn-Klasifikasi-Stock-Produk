"""
pages/3_EDA.py — Halaman EDA & Analisis Interaktif
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.model_utils import model_ready, get_model_info

st.set_page_config(page_title="EDA & Analisis — StokKNN", page_icon="📊", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif !important; }
.stApp { background-color: #0f1117; color: #e8eaf0; }
[data-testid="stSidebar"] { background: linear-gradient(180deg,#111827,#0f1117); border-right:1px solid #1f2937; }
#MainMenu,footer,header { visibility:hidden; }
.section-header { font-size:1.5rem; font-weight:700; color:#f9fafb; margin-bottom:.3rem; }
.section-sub { font-size:.88rem; color:#6b7280; margin-bottom:1.2rem; }
.chart-card { background:#1f2937; border:1px solid #374151; border-radius:14px; padding:1.2rem 1.4rem; margin-bottom:1rem; }
.stat-pill { display:inline-block; background:#1e293b; border:1px solid #334155;
             border-radius:99px; padding:.3rem .9rem; font-size:.78rem; color:#94a3b8; margin:.2rem; }
hr { border-color:#1f2937 !important; margin:1.2rem 0 !important; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar + Filter ───────────────────────────────────────────
DATASET_PATH = os.path.join(os.path.dirname(__file__), "..", "dataset.csv")

@st.cache_data
def load_data():
    df = pd.read_csv(DATASET_PATH)
    df["Target"]  = (df["Qty Terjual"] < 50).astype(int)
    df["Periode"] = df["Tahun"].astype(str) + "-" + df["Bulan"].astype(str).str.zfill(2)
    return df

df_raw = load_data()
UKURAN_ORDER = ["s", "m", "l", "xl", "2l", "3l"]
ukuran_valid = [u for u in UKURAN_ORDER if u in df_raw["Ukuran"].unique()]

with st.sidebar:
    st.markdown("### 👕 StokKNN")
    st.markdown("---")
    if model_ready():
        info = get_model_info()
        st.success(f"✅ Model Aktif — KNN k={info.get('k')}")
    else:
        st.warning("⚠️ Model belum ada")

    st.markdown("---")
    st.markdown("#### 🔽 Filter Data")

    jenis_opts   = ["Semua"] + sorted(df_raw["Jenis"].unique().tolist())
    ukuran_opts  = ["Semua"] + [u.upper() for u in ukuran_valid]
    tahun_opts   = sorted(df_raw["Tahun"].unique().tolist())

    sel_jenis  = st.selectbox("Jenis Baju", jenis_opts)
    sel_ukuran = st.selectbox("Ukuran", ukuran_opts)
    sel_tahun  = st.multiselect("Tahun", tahun_opts, default=tahun_opts)

# Terapkan filter
df = df_raw.copy()
if sel_jenis  != "Semua": df = df[df["Jenis"]  == sel_jenis]
if sel_ukuran != "Semua": df = df[df["Ukuran"] == sel_ukuran.lower()]
if sel_tahun:             df = df[df["Tahun"].isin(sel_tahun)]

# ── Header ─────────────────────────────────────────────────────
st.markdown('<p class="section-header">📊 EDA & Analisis Interaktif</p>', unsafe_allow_html=True)
st.markdown(f'<p class="section-sub">Menampilkan <b>{len(df)}</b> dari {len(df_raw)} data · Gunakan filter di sidebar untuk menyaring data</p>', unsafe_allow_html=True)

if df.empty:
    st.warning("Tidak ada data yang cocok dengan filter yang dipilih.")
    st.stop()

# ── Stat ringkas ───────────────────────────────────────────────
q = df["Qty Terjual"]
stats_html = " ".join([
    f'<span class="stat-pill">Mean <b>{q.mean():.1f}</b></span>',
    f'<span class="stat-pill">Median <b>{q.median():.1f}</b></span>',
    f'<span class="stat-pill">Std <b>{q.std():.1f}</b></span>',
    f'<span class="stat-pill">Min <b>{q.min()}</b></span>',
    f'<span class="stat-pill">Max <b>{q.max()}</b></span>',
    f'<span class="stat-pill">Skewness <b>{q.skew():.3f}</b></span>',
])
st.markdown(stats_html, unsafe_allow_html=True)
st.markdown("<br>", unsafe_allow_html=True)

# ── Plot 1 & 2: Histogram + Boxplot ────────────────────────────
col1, col2 = st.columns(2)

with col1:
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.markdown("**📊 Distribusi Qty Terjual (Histogram + KDE)**")
    fig_hist = go.Figure()
    fig_hist.add_trace(go.Histogram(
        x=df["Qty Terjual"], nbinsx=20,
        marker=dict(color="#3b82f6", line=dict(color="#0f1117", width=1)),
        opacity=0.8, name="Frekuensi",
        hovertemplate="Qty: %{x}<br>Frekuensi: %{y}<extra></extra>",
    ))
    # KDE overlay
    from scipy.stats import gaussian_kde
    if len(df) > 3:
        kde_x = np.linspace(q.min(), q.max(), 200)
        kde_y = gaussian_kde(df["Qty Terjual"])(kde_x)
        kde_y_scaled = kde_y * len(df) * (q.max() - q.min()) / 20
        fig_hist.add_trace(go.Scatter(
            x=kde_x, y=kde_y_scaled, mode="lines",
            line=dict(color="#f97316", width=2.5), name="KDE",
        ))
    fig_hist.add_vline(x=q.mean(),   line_dash="dash", line_color="#ef4444",
                       annotation_text=f"Mean={q.mean():.1f}", annotation_font_size=11)
    fig_hist.add_vline(x=q.median(), line_dash="dash", line_color="#f59e0b",
                       annotation_text=f"Median={q.median():.1f}", annotation_font_size=11)
    fig_hist.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e8eaf0", family="Inter"),
        xaxis=dict(gridcolor="#1f2937", title="Qty Terjual"),
        yaxis=dict(gridcolor="#1f2937", title="Frekuensi"),
        legend=dict(orientation="h", y=1.05), margin=dict(t=30,b=10,l=0,r=0), height=300,
    )
    st.plotly_chart(fig_hist, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

with col2:
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.markdown("**📦 Boxplot Qty per Jenis Baju**")
    fig_box = px.box(
        df, x="Jenis", y="Qty Terjual",
        color="Jenis",
        color_discrete_map={"combet 24s": "#3b82f6", "combet 30s": "#f97316"},
        points="all",
        labels={"Qty Terjual": "Qty Terjual", "Jenis": ""},
    )
    fig_box.update_traces(marker=dict(size=5, opacity=0.5))
    fig_box.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e8eaf0", family="Inter"),
        xaxis=dict(gridcolor="#1f2937"),
        yaxis=dict(gridcolor="#1f2937"),
        showlegend=False, margin=dict(t=30,b=10,l=0,r=0), height=300,
    )
    st.plotly_chart(fig_box, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

# ── Plot 3: Tren per SKU ────────────────────────────────────────
st.markdown('<div class="chart-card">', unsafe_allow_html=True)
st.markdown("**📈 Tren Penjualan per Bulan-Tahun**")
tren = df.groupby(["Tahun", "Bulan", "Periode"])["Qty Terjual"].sum().reset_index()
tren = tren.sort_values(["Tahun", "Bulan"])
fig_tren = px.line(
    tren, x="Periode", y="Qty Terjual", color="Tahun",
    markers=True,
    color_discrete_sequence=["#f97316", "#3b82f6", "#10b981"],
    labels={"Qty Terjual": "Total Qty", "Periode": ""},
    hover_data={"Tahun": True},
)
fig_tren.add_hline(y=50, line_dash="dot", line_color="#ef4444", line_width=1.5,
                   annotation_text="Threshold Restock (50)", annotation_font_size=10,
                   annotation_font_color="#ef4444")
fig_tren.update_layout(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#e8eaf0", family="Inter"),
    xaxis=dict(tickangle=-45, gridcolor="#1f2937", tickfont=dict(size=9)),
    yaxis=dict(gridcolor="#1f2937"),
    legend=dict(orientation="h", y=1.05),
    margin=dict(t=30,b=10,l=0,r=0), height=320, hovermode="x unified",
)
st.plotly_chart(fig_tren, use_container_width=True)
st.markdown("</div>", unsafe_allow_html=True)

# ── Plot 4 & 5: Bar Ukuran + Heatmap ──────────────────────────
col3, col4 = st.columns([1.2, 1.8])

with col3:
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.markdown("**📐 Rata-rata Qty per Ukuran**")
    ukuran_in_df = [u for u in ukuran_valid if u in df["Ukuran"].unique()]
    ukuran_avg   = df.groupby("Ukuran")["Qty Terjual"].mean().reindex(ukuran_in_df)
    fig_bar = px.bar(
        x=[u.upper() for u in ukuran_avg.index],
        y=ukuran_avg.values,
        color=ukuran_avg.values,
        color_continuous_scale=["#1e3a5f","#2563eb","#60a5fa"],
        text=ukuran_avg.values.round(1),
        labels={"x": "Ukuran", "y": "Rata-rata Qty"},
    )
    fig_bar.update_traces(texttemplate="%{text}", textposition="outside", marker_line_width=0)
    fig_bar.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e8eaf0", family="Inter"),
        coloraxis_showscale=False,
        xaxis=dict(gridcolor="#1f2937"),
        yaxis=dict(gridcolor="#1f2937"),
        margin=dict(t=30,b=10,l=0,r=0), height=310,
    )
    st.plotly_chart(fig_bar, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

with col4:
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.markdown("**🌡️ Heatmap Rata-rata Qty: Jenis × Ukuran**")
    pivot = df.pivot_table(
        values="Qty Terjual", index="Jenis", columns="Ukuran", aggfunc="mean"
    ).reindex(columns=ukuran_in_df).round(1)

    if not pivot.empty:
        fig_heat = px.imshow(
            pivot,
            color_continuous_scale="Blues",
            labels=dict(x="Ukuran", y="Jenis", color="Avg Qty"),
            text_auto=True,
            aspect="auto",
        )
        fig_heat.update_xaxes(ticktext=[u.upper() for u in pivot.columns],
                               tickvals=list(pivot.columns))
        fig_heat.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e8eaf0", family="Inter"),
            margin=dict(t=10,b=10,l=0,r=0), height=310,
            coloraxis_colorbar=dict(tickfont=dict(color="#e8eaf0")),
        )
        st.plotly_chart(fig_heat, use_container_width=True)
    else:
        st.info("Data tidak cukup untuk heatmap dengan filter ini.")
    st.markdown("</div>", unsafe_allow_html=True)

# ── Plot 6: Korelasi ───────────────────────────────────────────
st.markdown('<div class="chart-card">', unsafe_allow_html=True)
st.markdown("**🔗 Korelasi Fitur vs Target (Perlu Restock)**")
df_corr = df.copy()
df_corr["Ukuran_enc"] = df_corr["Ukuran"].map({u: i for i, u in enumerate(UKURAN_ORDER)})
df_corr["Jenis_enc"]  = df_corr["Jenis"].map({"combet 24s": 0, "combet 30s": 1})
df_corr_num = df_corr[["Bulan", "Tahun", "Ukuran_enc", "Jenis_enc", "Qty Terjual", "Target"]]
corr = df_corr_num.corr()["Target"].drop("Target").sort_values()

colors = ["#ef4444" if v > 0 else "#3b82f6" for v in corr.values]
fig_corr = go.Figure(go.Bar(
    x=corr.values, y=corr.index,
    orientation="h",
    marker=dict(color=colors, line=dict(width=0)),
    text=[f"{v:+.3f}" for v in corr.values],
    textposition="outside",
    hovertemplate="<b>%{y}</b><br>r = %{x:.4f}<extra></extra>",
))
fig_corr.add_vline(x=0, line_color="#e8eaf0", line_width=0.8)
fig_corr.update_layout(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#e8eaf0", family="Inter"),
    xaxis=dict(gridcolor="#1f2937", title="Pearson r"),
    yaxis=dict(gridcolor="#1f2937"),
    margin=dict(t=10,b=10,l=0,r=30), height=250,
)
st.plotly_chart(fig_corr, use_container_width=True)
st.markdown("</div>", unsafe_allow_html=True)
