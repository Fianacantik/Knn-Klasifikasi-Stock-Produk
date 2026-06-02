import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# STEP 1: Load Dataset
# ============================================================

DATASET_PATH = "dataset.csv"

df = pd.read_csv(DATASET_PATH)

print("=" * 60)
print("         PREDIKSI STOK BAJU - KNN PROJECT")
print("=" * 60)

# ------------------------------------------------------------
# 1.1 Tampilkan 5 baris pertama
# ------------------------------------------------------------
print("\n[1] PREVIEW DATASET (5 baris pertama):")
print(df.head())

# ------------------------------------------------------------
# 1.2 Ukuran dataset
# ------------------------------------------------------------
print("\n[2] UKURAN DATASET:")
print(f"   Jumlah baris  : {df.shape[0]}")
print(f"   Jumlah kolom  : {df.shape[1]}")

# ------------------------------------------------------------
# 1.3 Tipe data setiap kolom
# ------------------------------------------------------------
print("\n[3] TIPE DATA KOLOM:")
print(df.dtypes.to_string())

# ------------------------------------------------------------
# 1.4 Informasi umum dataset
# ------------------------------------------------------------
print("\n[4] INFORMASI UMUM DATASET:")
df.info()

# ------------------------------------------------------------
# 1.5 Statistik deskriptif (numerik)
# ------------------------------------------------------------
print("\n[5] STATISTIK DESKRIPTIF (Kolom Numerik):")
print(df.describe().round(2).to_string())

# ------------------------------------------------------------
# 1.6 Cek missing values
# ------------------------------------------------------------
print("[6] MISSING VALUES PER KOLOM:")
missing = df.isnull().sum()
if missing.sum() == 0:
    print("   Tidak ada missing values.")
else:
    print(missing[missing > 0].to_string())

print("\n" + "=" * 60)
print("   STEP 1 SELESAI")
print("=" * 60)

# ============================================================
# STEP 2: EDA (Exploratory Data Analysis)
# ============================================================

print("\n" + "=" * 60)
print("         STEP 2 - EXPLORATORY DATA ANALYSIS (EDA)")
print("=" * 60)

FITUR_COLS   = ["Bulan", "Tahun", "Jenis", "Warna", "Ukuran"]
TARGET_COL   = "Qty Terjual"
UKURAN_ORDER = ["s", "m", "l", "xl", "2l", "3l"]


# ------------------------------------------------------------
# 2.1 Distribusi target: Qty Terjual
# ------------------------------------------------------------
print("\n[2.1] DISTRIBUSI TARGET (Qty Terjual):")
print(f"   Mean     : {df[TARGET_COL].mean():.2f}")
print(f"   Median   : {df[TARGET_COL].median():.2f}")
print(f"   Std      : {df[TARGET_COL].std():.2f}")
print(f"   Min      : {df[TARGET_COL].min()}")
print(f"   Max      : {df[TARGET_COL].max()}")
print(f"   Skewness : {df[TARGET_COL].skew():.4f}  (>0 = right-skewed)")

# ------------------------------------------------------------
# 2.2 Deteksi outlier dengan metode IQR
# ------------------------------------------------------------
Q1 = df[TARGET_COL].quantile(0.25)
Q3 = df[TARGET_COL].quantile(0.75)
IQR = Q3 - Q1
batas_bawah = Q1 - 1.5 * IQR
batas_atas  = Q3 + 1.5 * IQR
outliers = df[(df[TARGET_COL] < batas_bawah) | (df[TARGET_COL] > batas_atas)]

print(f"\n[2.2] DETEKSI OUTLIER (Metode IQR):")
print(f"   Q1={Q1}, Q3={Q3}, IQR={IQR}")
print(f"   Batas bawah : {batas_bawah:.2f}")
print(f"   Batas atas  : {batas_atas:.2f}")
print(f"   Jumlah outlier: {len(outliers)} baris")
if len(outliers) > 0:
    print(outliers[["Bulan", "Tahun", "Jenis", "Warna", "Ukuran", TARGET_COL]].to_string(index=False))

# ------------------------------------------------------------
# 2.3 Tren penjualan per waktu (Bulan × Tahun)
# ------------------------------------------------------------
print("\n[2.3] TREN PENJUALAN PER BULAN & TAHUN:")
tren = df.groupby(["Tahun", "Bulan"])[TARGET_COL].sum().reset_index()
tren["Periode"] = tren["Tahun"].astype(str) + "-" + tren["Bulan"].astype(str).str.zfill(2)
print(tren[["Periode", TARGET_COL]].to_string(index=False))

# ------------------------------------------------------------
# 2.4 Rata-rata Qty per kategori
# ------------------------------------------------------------
print("\n[2.4] RATA-RATA QTY TERJUAL PER KATEGORI:")

print("\n   >> Per Jenis:")
print(df.groupby("Jenis")[TARGET_COL].agg(["mean", "sum", "count"]).round(2).to_string())

print("\n   >> Per Warna (top 5 terlaris):")
print(df.groupby("Warna")[TARGET_COL].mean().sort_values(ascending=False).head(5).round(2).to_string())

print("\n   >> Per Ukuran (urutan S → 3L):")
valid_ukuran = [u for u in UKURAN_ORDER if u in df["Ukuran"].unique()]
print(df.groupby("Ukuran")[TARGET_COL].mean().reindex(valid_ukuran).round(2).to_string())

# ------------------------------------------------------------
# 2.5 Cross-tabulation Warna × Ukuran
# ------------------------------------------------------------
print("\n[2.5] CROSS-TAB RATA-RATA QTY: Warna x Ukuran:")
cross = df.pivot_table(
    values=TARGET_COL,
    index="Warna",
    columns="Ukuran",
    aggfunc="mean"
).reindex(columns=valid_ukuran).round(1)
print(cross.to_string())


# ============================================================
# Visualisasi EDA — Setiap plot tampil per cell di Colab
# ============================================================
# Cara pakai di Google Colab:
#   Salin setiap blok yang diawali "# %%" ke cell tersendiri.
#   Komentar "# %%" = pemisah cell di Jupyter/Colab.
# ============================================================
from scipy import stats as scipy_stats

skewness = df[TARGET_COL].skew()

# --- Hitung korelasi (dibutuhkan Plot 7 & 8, hitung sekali di sini) ---
df_corr = df.drop(columns=["No"]).copy()
ukuran_map_corr = {"s": 0, "m": 1, "l": 2, "xl": 3, "2l": 4, "3l": 5}
df_corr["Ukuran"] = df_corr["Ukuran"].map(ukuran_map_corr)
df_corr["Jenis"]  = df_corr["Jenis"].map({"combet 24s": 0, "combet 30s": 1})
df_corr["Warna"]  = df_corr["Warna"].astype("category").cat.codes
df_corr["Target"] = (df_corr[TARGET_COL] < 50).astype(int)
corr_vs_target = (
    df_corr.drop(columns=[TARGET_COL])
    .corr()["Target"]
    .drop("Target")
    .sort_values()
)
corr_bar_df = corr_vs_target.to_frame(name="Korelasi")
corr_matrix = df_corr.drop(columns=[TARGET_COL]).corr()

# %% ── Plot 1: Histogram + KDE distribusi Qty Terjual ────────────────
fig1, ax1 = plt.subplots(figsize=(8, 5))
sns.histplot(df[TARGET_COL], bins=20, kde=True, color="#4C72B0",
             edgecolor="white", alpha=0.75, ax=ax1)
ax1.axvline(df[TARGET_COL].mean(),   color="red",    linestyle="--", linewidth=1.5,
            label=f"Mean = {df[TARGET_COL].mean():.1f}")
ax1.axvline(df[TARGET_COL].median(), color="orange", linestyle="--", linewidth=1.5,
            label=f"Median = {df[TARGET_COL].median():.1f}")
ax1.set_title("Distribusi Qty Terjual", fontsize=13)
ax1.set_xlabel("Qty Terjual")
ax1.set_ylabel("Frekuensi")
ax1.legend(fontsize=9, loc="upper right")
skew_label = f"Skewness = {skewness:.4f}\n({'right-skewed' if skewness > 0 else 'left-skewed'})"
ax1.text(0.97, 0.72, skew_label, transform=ax1.transAxes,
         fontsize=9, ha="right", va="top",
         bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow", edgecolor="gray", alpha=0.8))
plt.tight_layout()
plt.show()

# %% ── Plot 2: Q-Q Plot (normality check) ────────────────────────────
(osm, osr), (slope, intercept, r) = scipy_stats.probplot(df[TARGET_COL], dist="norm")
fig2, ax2 = plt.subplots(figsize=(7, 5))
ax2.scatter(osm, osr, color="#4C72B0", alpha=0.7, s=30, label="Data")
ax2.plot(osm, slope * np.array(osm) + intercept, color="red", linewidth=1.5, label="Garis Normal")
ax2.set_title(f"Q-Q Plot (Normalitas)  —  R²={r**2:.4f}", fontsize=13)
ax2.set_xlabel("Theoretical Quantiles")
ax2.set_ylabel("Sample Quantiles")
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# %% ── Plot 3: Boxplot Outlier ────────────────────────────────────────
fig3, ax3 = plt.subplots(figsize=(5, 6))
ax3.boxplot(df[TARGET_COL], patch_artist=True,
            boxprops=dict(facecolor="#4C72B0", color="navy"),
            medianprops=dict(color="red", linewidth=2),
            flierprops=dict(marker="o", color="red", alpha=0.6, markersize=5))
ax3.set_title("Boxplot Qty Terjual (Deteksi Outlier)", fontsize=13)
ax3.set_ylabel("Qty Terjual")
plt.tight_layout()
plt.show()

# %% ── Plot 4: Violin Plot distribusi per Jenis ───────────────────────
jenis_list  = df["Jenis"].unique()
data_violin = [df[df["Jenis"] == j][TARGET_COL].values for j in jenis_list]
fig4, ax4 = plt.subplots(figsize=(7, 5))
vp = ax4.violinplot(data_violin, showmedians=True)
for pc in vp["bodies"]:
    pc.set_facecolor("#4C72B0")
    pc.set_alpha(0.7)
ax4.set_xticks(range(1, len(jenis_list) + 1))
ax4.set_xticklabels(jenis_list, rotation=15, fontsize=9)
ax4.set_title("Distribusi Qty per Jenis (Violin)", fontsize=13)
ax4.set_ylabel("Qty Terjual")
plt.tight_layout()
plt.show()

# %% ── Plot 5: Tren Penjualan per Bulan-Tahun ─────────────────────────
fig5, ax5 = plt.subplots(figsize=(10, 4))
ax5.plot(tren["Periode"], tren[TARGET_COL], marker="o", color="#DD8452", linewidth=2)
ax5.set_title("Tren Penjualan per Bulan-Tahun", fontsize=13)
ax5.set_xlabel("Periode")
ax5.set_ylabel("Total Qty")
ax5.tick_params(axis="x", rotation=60, labelsize=7)
plt.tight_layout()
plt.show()

# %% ── Plot 6: Rata-rata Qty per Warna ────────────────────────────────
warna_avg = df.groupby("Warna")[TARGET_COL].mean().sort_values(ascending=True)
fig6, ax6 = plt.subplots(figsize=(8, 5))
ax6.barh(warna_avg.index, warna_avg.values, color="#55A868", edgecolor="white")
ax6.set_title("Rata-rata Qty Terjual per Warna", fontsize=13)
ax6.set_xlabel("Rata-rata Qty")
plt.tight_layout()
plt.show()

# %% ── Plot 7: Korelasi Fitur vs Target ───────────────────────────────
print(f"\n[2.6] KORELASI FITUR vs TARGET (1=Perlu Restock, 0=Aman):")
for feat, val in corr_vs_target.items():
    direction = "↑ restock" if val > 0 else "↓ aman"
    print(f"   {feat:10s} : {val:+.4f}  ({direction})")

colors_bar = ["#d73027" if v > 0 else "#4575b4" for v in corr_bar_df["Korelasi"]]
fig7, ax7 = plt.subplots(figsize=(8, 5))
ax7.barh(corr_bar_df.index, corr_bar_df["Korelasi"], color=colors_bar, edgecolor="white")
ax7.axvline(0, color="black", linewidth=0.8)
ax7.set_title("Korelasi Fitur vs Target (1=Restock)", fontsize=13)
ax7.set_xlabel("Korelasi (r)")
for i, val in enumerate(corr_bar_df["Korelasi"]):
    ax7.text(val + (0.005 if val >= 0 else -0.005), i,
             f"{val:+.3f}", va="center",
             ha="left" if val >= 0 else "right", fontsize=8)
plt.tight_layout()
plt.show()

# %% ── Plot 8: Full Correlation Matrix ───────────────────────────────
mask = np.zeros_like(corr_matrix, dtype=bool)
mask[np.triu_indices_from(mask, k=1)] = True   # sembunyikan segitiga atas
fig8, ax8 = plt.subplots(figsize=(9, 7))
sns.heatmap(
    corr_matrix, mask=mask, annot=True, fmt=".2f",
    cmap="RdBu_r", center=0, linewidths=0.4, vmin=-1, vmax=1,
    ax=ax8, annot_kws={"size": 8}, square=True,
    cbar_kws={"shrink": 0.8}
)
ax8.set_title("Correlation Matrix (Fitur + Target)", fontsize=13)
ax8.tick_params(axis="x", rotation=30, labelsize=8)
ax8.tick_params(axis="y", rotation=0,  labelsize=8)
plt.tight_layout()
plt.show()

print("   ✅ Semua visualisasi EDA selesai ditampilkan.")


print("\n" + "=" * 60)
print("   STEP 2 SELESAI - EDA berhasil!")
print("=" * 60)

# ============================================================
# STEP 3: PREPROCESSING — ENCODING
# ============================================================

print("\n" + "=" * 60)
print("      STEP 3 - PREPROCESSING: ENCODING")
print("=" * 60)

# ------------------------------------------------------------
# 3.1 Drop kolom 'No' (tidak relevan untuk model)
# ------------------------------------------------------------
df_model = df.drop(columns=["No"]).copy()

print("\n[3.1] Kolom sebelum encoding:")
print(f"   {list(df_model.columns)}")
print(f"   Shape: {df_model.shape}")

# ------------------------------------------------------------
# 3.1a Feature Engineering: Trend & Selisih Qty per SKU
#     Grup SKU = (Jenis, Warna, Ukuran) → tren per produk
#     - qty_lag1       : Qty penjualan bulan sebelumnya
#     - qty_trend      : selisih Qty (sekarang - bulan lalu)
#     - qty_trend_sign : arah tren (+1=naik, 0=sama, -1=turun)
#     NaN (record pertama per SKU) → diisi 0
# ------------------------------------------------------------
SKU_GROUP = ["Jenis", "Warna", "Ukuran"]

# Urutkan berdasarkan SKU + waktu agar shift() benar
df_model = (
    df_model
    .sort_values(SKU_GROUP + ["Tahun", "Bulan"])
    .reset_index(drop=True)
)

# Qty bulan lalu per SKU (lag 1 periode)
df_model["qty_lag1"] = (
    df_model.groupby(SKU_GROUP)["Qty Terjual"]
    .shift(1)
    .fillna(0)
    .astype(float)
)

# Delta penjualan: positif = naik, negatif = turun
df_model["qty_trend"] = (df_model["Qty Terjual"] - df_model["qty_lag1"]).astype(float)

# Arah tren sebagai kategori numerik
df_model["qty_trend_sign"] = np.sign(df_model["qty_trend"]).astype(int)

print(f"\n[3.1a] Feature Engineering — Trend & Selisih Qty:")
print(f"   Grup SKU     : {SKU_GROUP}")
print(f"   Fitur baru   : qty_lag1, qty_trend, qty_trend_sign")
print(f"   NaN lag1     → diisi 0 (record pertama per SKU)")
sign_dist = df_model["qty_trend_sign"].value_counts().sort_index()
print(f"\n   Distribusi qty_trend_sign:")
for s, n in sign_dist.items():
    label = {1: "naik  ↑", 0: "sama  →", -1: "turun ↓"}.get(int(s), str(s))
    print(f"   {int(s):+d} ({label}) : {n} data ({n/len(df_model)*100:.1f}%)")
print(f"\n   Preview 5 baris:")
print(
    df_model[SKU_GROUP + ["Tahun", "Bulan", "Qty Terjual",
                          "qty_lag1", "qty_trend", "qty_trend_sign"]]
    .head().to_string(index=False)
)

# ------------------------------------------------------------
# 3.2a One Hot Encoding: Jenis saja (Warna di-drop)
#     Warna di-drop karena informasinya sudah tertangkap
#     secara implisit di qty_lag1/qty_trend (dihitung per
#     SKU group = Jenis x Warna x Ukuran).
#     Jenis tetap di-OHE karena 24s vs 30s punya
#     karakteristik penjualan yang berbeda.
# ------------------------------------------------------------
df_model = df_model.drop(columns=["Warna"])

OHE_COLS = ["Jenis"]
df_encoded = pd.get_dummies(df_model, columns=OHE_COLS, dtype=int)

# ------------------------------------------------------------
# 3.2b Ordinal Encoding: Ukuran (ordinal: s < m < l < xl < 2l < 3l)
# ------------------------------------------------------------
from sklearn.preprocessing import OrdinalEncoder

ordinal_order = [["s", "m", "l", "xl", "2l", "3l"]]
ord_enc = OrdinalEncoder(categories=ordinal_order, dtype=int)
df_encoded["Ukuran"] = ord_enc.fit_transform(df_encoded[["Ukuran"]])

print(f"\n[3.2] Hasil Encoding:")
print(f"   Jenis  → One Hot Encoding (nominal: Jenis_combet 24s, Jenis_combet 30s)")
print(f"   Warna  → DROP (info sudah tercakup di qty_lag1/qty_trend per SKU)")
print(f"   Ukuran → Ordinal Encoding (s=0, m=1, l=2, xl=3, 2l=4, 3l=5)")
print(f"   Total kolom  : {df_encoded.shape[1]}")
print(f"\n   Daftar kolom:")
for col in df_encoded.columns:
    print(f"   - {col}")


# ------------------------------------------------------------
# 3.3 Buat Label Target Biner dari Qty Terjual
#     1 = Perlu Restock  (Qty Terjual <  50)
#     0 = Aman           (Qty Terjual >= 50)
# ------------------------------------------------------------
THRESHOLD   = 50    
LABEL_COL   = "Target"

df_encoded[LABEL_COL] = (df_encoded[TARGET_COL] < THRESHOLD).astype(int)

print(f"\n[3.3] Label Target (kolom '{LABEL_COL}') dari '{TARGET_COL}':")
print(f"   Threshold   : Qty < {THRESHOLD} → 1 (Perlu Restock)")
print(f"                 Qty ≥ {THRESHOLD} → 0 (Aman)")
dist = df_encoded[LABEL_COL].value_counts()
print(f"\n   Distribusi kelas:")
print(f"   Kelas 1 - Perlu Restock : {dist.get(1, 0)} data ({dist.get(1, 0)/len(df_encoded)*100:.1f}%)")
print(f"   Kelas 0 - Aman          : {dist.get(0, 0)} data ({dist.get(0, 0)/len(df_encoded)*100:.1f}%)")

# ------------------------------------------------------------
# 3.3a Cek Class Balance / Imbalance
# ------------------------------------------------------------
n_majority = dist.max()
n_minority = dist.min()
imbalance_ratio = n_majority / n_minority

print(f"\n[3.3a] CEK CLASS BALANCE:")
print(f"   Kelas Mayoritas : {dist.idxmax()} → {n_majority} data")
print(f"   Kelas Minoritas : {dist.idxmin()} → {n_minority} data")
print(f"   Imbalance Ratio : {imbalance_ratio:.2f}  (mayoritas / minoritas)")
print(f"   Threshold check : ratio > 1.5 → Imbalanced | ratio ≤ 1.5 → Balanced")

if imbalance_ratio > 1.5:
    print(f"\n   ⚠️  STATUS: IMBALANCED  (ratio={imbalance_ratio:.2f})")
    print(f"      → Kelas minoritas hanya {n_minority/len(df_encoded)*100:.1f}% dari total data")
    print(f"      → Rekomendasi: gunakan stratify=True saat split,")
    print(f"         dan pertimbangkan teknik SMOTE atau class_weight='balanced'")
else:
    print(f"\n   ✅  STATUS: BALANCED  (ratio={imbalance_ratio:.2f})")
    print(f"      → Distribusi kelas cukup merata, tidak perlu penanganan khusus")

# ------------------------------------------------------------
# 3.4 Preview hasil encoding
# ------------------------------------------------------------
print(f"\n[3.4] Preview 5 data contoh (fitur + label):")
preview_cols = [c for c in df_encoded.columns if c != TARGET_COL]
print(df_encoded[preview_cols].head().to_string())

# ------------------------------------------------------------
# 3.5 Pisahkan Fitur (X) dan Target (y)
#     Drop 'Qty Terjual' (sudah dikonversi ke Status)
# ------------------------------------------------------------
X = df_encoded.drop(columns=[TARGET_COL, LABEL_COL])
y = df_encoded[LABEL_COL]

print(f"\n[3.5] Pemisahan Fitur (X) dan Target (y):")
print(f"   X shape : {X.shape}")
print(f"   Fitur   : {list(X.columns)}")
print(f"   y shape : {y.shape}  → target: '{LABEL_COL}' (1=Perlu Restock, 0=Aman)")


# ------------------------------------------------------------
# 3.6 Heatmap Korelasi Fitur vs Target (setelah encoding)
# ------------------------------------------------------------
print(f"\n[3.6] Membuat heatmap korelasi fitur vs Target ...")

# Buat dataframe lengkap: semua fitur + Target
df_heatmap = X.copy()
df_heatmap["Target"] = y.values

# Hitung korelasi semua fitur terhadap Target, sort descending
corr_full   = df_heatmap.corr()
corr_target = corr_full["Target"].drop("Target").sort_values(ascending=False)

# Bagi fitur baru vs lama untuk pewarnaan label
NEW_FEATURES = ["qty_lag1", "qty_trend", "qty_trend_sign"]

# ── Figure: 2 subplot (bar korelasi + full heatmap) ──────────
fig_h, axes_h = plt.subplots(
    1, 2,
    figsize=(18, 7),
    gridspec_kw={"width_ratios": [1, 2.2]}
)
fig_h.suptitle(
    "Korelasi Fitur vs Target — Setelah Feature Engineering & Encoding",
    fontsize=14, fontweight="bold"
)

# ── Plot kiri: Bar korelasi fitur vs Target ──────────────────
# Warna: fitur baru = oranye, positif = merah, negatif = biru
bar_colors = []
for feat in corr_target.index:
    if feat in NEW_FEATURES:
        bar_colors.append("#FF9800")   # oranye = fitur baru
    elif corr_target[feat] >= 0:
        bar_colors.append("#d73027")   # merah  = positif
    else:
        bar_colors.append("#4575b4")   # biru   = negatif

bars = axes_h[0].barh(
    corr_target.index, corr_target.values,
    color=bar_colors, edgecolor="white", height=0.7
)
axes_h[0].axvline(0, color="black", linewidth=0.8, linestyle="-")
axes_h[0].set_title("Korelasi Setiap Fitur vs Target (1=Restock)", fontsize=11)
axes_h[0].set_xlabel("Pearson Correlation (r)", fontsize=10)

# Annotasi nilai di bar
for bar, val in zip(bars, corr_target.values):
    axes_h[0].text(
        val + (0.008 if val >= 0 else -0.008),
        bar.get_y() + bar.get_height() / 2,
        f"{val:+.3f}", va="center",
        ha="left" if val >= 0 else "right", fontsize=8
    )

# Warna label y: oranye untuk fitur baru
for tick_label in axes_h[0].get_yticklabels():
    feat_name = tick_label.get_text()
    if feat_name in NEW_FEATURES:
        tick_label.set_color("#E65100")
        tick_label.set_fontweight("bold")

# Legend manual
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor="#FF9800", label="Fitur baru (trend)"),
    Patch(facecolor="#d73027", label="Korelasi positif"),
    Patch(facecolor="#4575b4", label="Korelasi negatif"),
]
axes_h[0].legend(handles=legend_elements, fontsize=8, loc="lower right")
axes_h[0].grid(True, axis="x", alpha=0.25, linestyle="--")

# ── Plot kanan: Full Correlation Heatmap (semua fitur + Target) ──
# Reorder: fitur baru di bawah, Target di pojok
all_cols_sorted = (
    [c for c in corr_full.columns if c not in NEW_FEATURES + ["Target"]]
    + NEW_FEATURES
    + ["Target"]
)
corr_reordered = corr_full.loc[all_cols_sorted, all_cols_sorted]

mask_upper = np.triu(np.ones_like(corr_reordered, dtype=bool), k=1)
sns.heatmap(
    corr_reordered,
    mask=mask_upper,
    annot=True, fmt=".2f",
    cmap="RdBu_r", center=0, vmin=-1, vmax=1,
    linewidths=0.3, linecolor="#e0e0e0",
    annot_kws={"size": 7},
    square=True,
    cbar_kws={"shrink": 0.75, "label": "Pearson r"},
    ax=axes_h[1]
)
axes_h[1].set_title(
    "Full Correlation Matrix (Fitur Baru ↓ disorot)", fontsize=11
)
axes_h[1].tick_params(axis="x", rotation=45, labelsize=7.5)
axes_h[1].tick_params(axis="y", rotation=0,  labelsize=7.5)

# Sorot label fitur baru pada heatmap (oranye + bold)
for tick in axes_h[1].get_xticklabels():
    if tick.get_text() in NEW_FEATURES:
        tick.set_color("#E65100")
        tick.set_fontweight("bold")
for tick in axes_h[1].get_yticklabels():
    if tick.get_text() in NEW_FEATURES:
        tick.set_color("#E65100")
        tick.set_fontweight("bold")

plt.tight_layout()
plt.savefig("output_feature_heatmap.png", dpi=150, bbox_inches="tight")
plt.show()
print("   Heatmap disimpan ke 'output_feature_heatmap.png'")

print("\n" + "=" * 60)
print("   STEP 3 SELESAI - Encoding berhasil!")
print("=" * 60)

# ============================================================
# STEP 4: TRAIN-TEST SPLIT + SCALING (MinMaxScaler)
# ============================================================

print("\n" + "=" * 60)
print("   STEP 4 - TRAIN-TEST SPLIT & SCALING")
print("=" * 60)

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

# ------------------------------------------------------------
# 4.1 Train-Test Split (80:20, stratified)
#     Stratified karena kelas imbalanced (68.9% vs 31.1%)
# ------------------------------------------------------------
TEST_SIZE    = 0.3   # diubah dari 0.2 → 0.3 (split 70:30)
RANDOM_STATE = 42

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y          # jaga proporsi kelas di train & test
)

print(f"\n[4.1] Train-Test Split (70:30, stratified):")
print(f"   X_train : {X_train.shape}  |  y_train : {y_train.shape}")
print(f"   X_test  : {X_test.shape}   |  y_test  : {y_test.shape}")

print(f"\n   Distribusi kelas di TRAIN:")
for cls, lbl in [(1, "Perlu Restock"), (0, "Aman")]:
    n = (y_train == cls).sum()
    print(f"   Kelas {cls} ({lbl}) : {n} ({n/len(y_train)*100:.1f}%)")

print(f"\n   Distribusi kelas di TEST:")
for cls, lbl in [(1, "Perlu Restock"), (0, "Aman")]:
    n = (y_test == cls).sum()
    print(f"   Kelas {cls} ({lbl}) : {n} ({n/len(y_test)*100:.1f}%)")

# ------------------------------------------------------------
# 4.1a Drop Zero-Variance Features (berdasarkan X_train)
#     PENTING: fit VarianceThreshold pada X_train SAJA
#     agar tidak terjadi data leakage dari X_test ke X_train
# ------------------------------------------------------------
from sklearn.feature_selection import VarianceThreshold

vt = VarianceThreshold(threshold=0.0)
vt.fit(X_train)
zero_var_cols = [col for col, keep in zip(X_train.columns, vt.get_support()) if not keep]

print(f"\n[4.1a] DROP ZERO-VARIANCE FEATURES (dari X_train):")
if zero_var_cols:
    print(f"   Kolom dihapus ({len(zero_var_cols)} kolom):")
    for col in zero_var_cols:
        print(f"   ✗ {col}  (variance=0 di X_train → tidak informatif untuk training)")
    X_train = X_train.drop(columns=zero_var_cols)
    X_test  = X_test.drop(columns=zero_var_cols)
    X       = X.drop(columns=zero_var_cols)   # sinkronkan X
    print(f"   X_train shape setelah drop : {X_train.shape}")
    print(f"   X_test  shape setelah drop : {X_test.shape}")
else:
    print(f"   ✅ Tidak ada zero-variance features di X_train.")

# ------------------------------------------------------------
# 4.2 Selective Scaling dengan MinMaxScaler
#     Hanya kolom NUMERIK (Bulan, Tahun, Ukuran) yang di-scale
#     Kolom OHE (biner 0/1) TIDAK di-scale → sudah dalam range [0,1]
#     Kolom OHE (biner 0/1) TIDAK di-scale → sudah dalam range [0,1]
#     PENTING: fit hanya di X_train → mencegah data leakage
# ------------------------------------------------------------
# qty_lag1 & qty_trend perlu di-scale (range bisa 0-200)
# qty_trend_sign sudah -1/0/1 tapi tetap dimasukkan agar konsisten
NUMERIC_COLS    = [c for c in ["Bulan", "Tahun", "Ukuran",
                                "qty_lag1", "qty_trend", "qty_trend_sign"]
                   if c in X_train.columns]
OHE_COLS_ACTUAL = [c for c in X_train.columns if c not in NUMERIC_COLS]

scaler = MinMaxScaler()

# Scale hanya numeric cols, fit HANYA di X_train
X_train_num_scaled = scaler.fit_transform(X_train[NUMERIC_COLS])
X_test_num_scaled  = scaler.transform(X_test[NUMERIC_COLS])

# Gabungkan kembali: numeric (scaled) + OHE (unchanged)
X_train_scaled = X_train.copy().reset_index(drop=True)
X_test_scaled  = X_test.copy().reset_index(drop=True)
X_train_scaled[NUMERIC_COLS] = X_train_num_scaled
X_test_scaled[NUMERIC_COLS]  = X_test_num_scaled

print(f"\n[4.2] Selective Scaling (MinMaxScaler):")
print(f"   Kolom di-scale       : {NUMERIC_COLS}")
print(f"   Kolom TIDAK di-scale : {len(OHE_COLS_ACTUAL)} kolom OHE (sudah biner 0/1)")
print(f"   scaler.fit() hanya pada X_train (mencegah data leakage)")

print(f"\n   Perbandingan sebelum & sesudah scaling (kolom numerik, X_train):")
compare = pd.DataFrame({
    "Fitur"        : NUMERIC_COLS,
    "Min (sebelum)": X_train[NUMERIC_COLS].min().values.round(2),
    "Max (sebelum)": X_train[NUMERIC_COLS].max().values.round(2),
    "Min (sesudah)": X_train_scaled[NUMERIC_COLS].min().values.round(4),
    "Max (sesudah)": X_train_scaled[NUMERIC_COLS].max().values.round(4),
})
print(compare.to_string(index=False))

print(f"\n[4.3] Preview 5 data setelah scaling (X_train_scaled):")
print(X_train_scaled.head().round(4).to_string())

# ------------------------------------------------------------
# 4.4 SMOTE — Tuning k_neighbors (1-7) via Cross-Validation
#     SMOTE diterapkan SETELAH scaling & SETELAH split
#     → tidak menyentuh X_test (mencegah data leakage)
# ------------------------------------------------------------
from imblearn.over_sampling import SMOTE
from sklearn.neighbors import KNeighborsClassifier as _KNN_tmp
from sklearn.model_selection import cross_val_score as _cv_tmp

print(f"\n[4.4] SMOTE - Tuning k_neighbors (1–5):")
print(f"   Sebelum SMOTE:")
for cls, lbl in [(1, "Perlu Restock"), (0, "Aman")]:
    n = (y_train == cls).sum()
    print(f"      Kelas {cls} ({lbl}) : {n} data")

print(f"\n   Mencari k_neighbors SMOTE terbaik via 5-fold CV (KNN k=5):")
print(f"   {'k_neighbors':>12}  {'Sesudah (Restock)':>18}  {'Sesudah (Aman)':>15}  {'CV Accuracy':>12}")
print(f"   {'-'*65}")

smote_k_range   = range(1, 20)
smote_cv_scores = []

for kn in smote_k_range:
    sm_tmp = SMOTE(k_neighbors=kn, random_state=RANDOM_STATE)
    X_tmp, y_tmp = sm_tmp.fit_resample(X_train_scaled, y_train)
    knn_tmp = _KNN_tmp(n_neighbors=2, metric="manhattan", weights="distance")
    cv_sc   = _cv_tmp(knn_tmp, X_tmp, y_tmp, cv=5, scoring="accuracy").mean()
    smote_cv_scores.append(cv_sc)
    n_rs = (y_tmp == 1).sum()
    n_am = (y_tmp == 0).sum()
    print(f"   k_neighbors={kn:2d}  →  Restock:{n_rs:4d}  Aman:{n_am:4d}  CV Acc: {cv_sc:.4f}")

best_kn = list(smote_k_range)[smote_cv_scores.index(max(smote_cv_scores))]
print(f"\n   ✅ k_neighbors SMOTE terbaik : {best_kn}  (CV Accuracy = {max(smote_cv_scores):.4f})")

# Terapkan SMOTE dengan k_neighbors terbaik
smote = SMOTE(k_neighbors=best_kn, random_state=RANDOM_STATE)
X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)

print(f"\n   Sesudah SMOTE (k_neighbors={best_kn}):")
for cls, lbl in [(1, "Perlu Restock"), (0, "Aman")]:
    n = (y_train_smote == cls).sum()
    print(f"      Kelas {cls} ({lbl}) : {n} data")

n_synth = len(X_train_smote) - len(X_train_scaled)
print(f"\n   Total data training : {len(X_train_scaled)} → {len(X_train_smote)} (+{n_synth} data sintetis)")
print(f"   ✅ Kelas sekarang BALANCED — siap untuk KNN!")

print("\n" + "=" * 60)
print("   STEP 4 SELESAI - Data siap untuk KNN!")
print("=" * 60)

# ============================================================
# STEP 5: TRAINING KNN + EVALUASI (CONFUSION MATRIX)
# ============================================================

print("\n" + "=" * 60)
print("   STEP 5 - KNN TRAINING & EVALUASI")
print("=" * 60)

from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics  import (confusion_matrix, classification_report,
                               accuracy_score, ConfusionMatrixDisplay)
from sklearn.model_selection import cross_val_score

# ------------------------------------------------------------
# 5.1 KNN dengan K yang sudah ditentukan
# ------------------------------------------------------------
best_k = 10  # K dipilih manual berdasarkan eksperimen
print(f"\n[5.1] K yang digunakan : k = {best_k} (manhattan, weights=distance, SMOTE-balanced)")

# ------------------------------------------------------------
# 5.2 Train KNN dengan K terbaik
# ------------------------------------------------------------
print(f"\n[5.2] Training KNN (k={best_k}, metric=manhattan, weights=distance, data=SMOTE-balanced)...")

knn = KNeighborsClassifier(n_neighbors=best_k, metric="manhattan", weights="distance")
knn.fit(X_train_smote, y_train_smote)

# ------------------------------------------------------------
# 5.3 Prediksi pada data test
# ------------------------------------------------------------
y_pred = knn.predict(X_test_scaled)

# ------------------------------------------------------------
# 5.4 Confusion Matrix
# ------------------------------------------------------------
cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()

print(f"\n[5.3] CONFUSION MATRIX:")
print(f"   {'':20s}  Pred: Aman (0)  Pred: Restock (1)")
print(f"   Aktual: Aman (0)      {tn:10d}  {fp:16d}")
print(f"   Aktual: Restock (1)   {fn:10d}  {tp:16d}")

print(f"\n   TN (Benar Aman)     : {tn}")
print(f"   TP (Benar Restock)  : {tp}")
print(f"   FP (Salah → Restock): {fp}  ← data aman, diprediksi restock")
print(f"   FN (Salah → Aman)   : {fn}  ← data restock, diprediksi aman (berbahaya!)")

# ------------------------------------------------------------
# 5.5 Metrik Evaluasi
# ------------------------------------------------------------
print(f"\n[5.4] METRIK EVALUASI:")
print(classification_report(y_test, y_pred,
                             target_names=["Aman (0)", "Perlu Restock (1)"]))

acc = accuracy_score(y_test, y_pred)
print(f"   Accuracy keseluruhan : {acc*100:.2f}%")

# ------------------------------------------------------------
# 5.6 Visualisasi: Confusion Matrix + CV Score per K
# ------------------------------------------------------------
print("\n[5.5] Membuat visualisasi KNN ...")

from sklearn.decomposition import PCA

# Reduksi dimensi dengan PCA ke 2D untuk scatter plot
pca = PCA(n_components=2, random_state=RANDOM_STATE)

# PCA fit pada data training sebelum SMOTE, transform keduanya
X_train_pca  = pca.fit_transform(X_train_scaled)
X_smote_pca  = pca.transform(X_train_smote)
X_test_pca   = pca.transform(X_test_scaled)

var_exp = pca.explained_variance_ratio_
print(f"   PCA 2 komponen menjelaskan {var_exp.sum()*100:.1f}% variansi data")

# Warna & marker per kelas
COLOR_MAP  = {0: "#2196F3", 1: "#F44336"}   # biru = Aman, merah = Restock
LABEL_MAP  = {0: "Aman (0)", 1: "Perlu Restock (1)"}
MARKER_MAP = {0: "o", 1: "^"}

# ── Figure utama: 2×2 layout ──────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(16, 13))
fig.suptitle(
    f"KNN Training — k={best_k} (MinMaxScaler, manhattan, SMOTE)",
    fontsize=15, fontweight="bold", y=1.01
)

# --- Plot 1 (atas-kiri): Scatter distribusi SEBELUM SMOTE ---
ax_pre = axes[0, 0]
for cls in [0, 1]:
    mask = (y_train.reset_index(drop=True) == cls)
    ax_pre.scatter(
        X_train_pca[mask, 0], X_train_pca[mask, 1],
        c=COLOR_MAP[cls], marker=MARKER_MAP[cls],
        label=LABEL_MAP[cls], alpha=0.8, s=70, edgecolors="white", linewidths=0.5
    )
ax_pre.set_title(
    f"Distribusi Data Training — Sebelum SMOTE\n"
    f"({len(X_train_scaled)} sampel | PCA explains {var_exp.sum()*100:.1f}% var)",
    fontsize=11
)
ax_pre.set_xlabel(f"PC 1 ({var_exp[0]*100:.1f}%)", fontsize=10)
ax_pre.set_ylabel(f"PC 2 ({var_exp[1]*100:.1f}%)", fontsize=10)
ax_pre.legend(fontsize=9, loc="best")
ax_pre.grid(True, alpha=0.25, linestyle="--")

# --- Plot 2 (atas-kanan): Scatter distribusi SESUDAH SMOTE ---
ax_post = axes[0, 1]
# Pisahkan data asli vs sintetis berdasarkan index
n_orig  = len(X_train_scaled)
for cls in [0, 1]:
    # Data asli
    mask_orig = (y_train_smote[:n_orig] == cls)
    ax_post.scatter(
        X_smote_pca[:n_orig][mask_orig, 0],
        X_smote_pca[:n_orig][mask_orig, 1],
        c=COLOR_MAP[cls], marker=MARKER_MAP[cls],
        label=f"{LABEL_MAP[cls]} (asli)",
        alpha=0.8, s=70, edgecolors="white", linewidths=0.5
    )
    # Data sintetis SMOTE
    mask_synth = (y_train_smote[n_orig:] == cls)
    ax_post.scatter(
        X_smote_pca[n_orig:][mask_synth, 0],
        X_smote_pca[n_orig:][mask_synth, 1],
        c=COLOR_MAP[cls], marker="x",
        label=f"{LABEL_MAP[cls]} (SMOTE)",
        alpha=0.55, s=55, linewidths=1.2
    )
n_synth_vis = len(X_train_smote) - n_orig
ax_post.set_title(
    f"Distribusi Data Training — Sesudah SMOTE\n"
    f"({len(X_train_smote)} sampel | +{n_synth_vis} sintetis, marker ✕)",
    fontsize=11
)
ax_post.set_xlabel(f"PC 1 ({var_exp[0]*100:.1f}%)", fontsize=10)
ax_post.set_ylabel(f"PC 2 ({var_exp[1]*100:.1f}%)", fontsize=10)
ax_post.legend(fontsize=8, loc="best", ncol=2)
ax_post.grid(True, alpha=0.25, linestyle="--")

# --- Plot 3 (bawah-kiri): Confusion Matrix Heatmap ---
cm_labels = ["Aman (0)", "Restock (1)"]
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=cm_labels, yticklabels=cm_labels,
            linewidths=1, linecolor="gray", ax=axes[1, 0],
            annot_kws={"size": 14, "weight": "bold"})
axes[1, 0].set_title(f"Confusion Matrix (Accuracy={acc*100:.1f}%)", fontsize=12)
axes[1, 0].set_ylabel("Aktual", fontsize=11)
axes[1, 0].set_xlabel("Prediksi", fontsize=11)

# --- Plot 4 (bawah-kanan): Metrics per Kelas (Precision / Recall / F1) ---
from sklearn.metrics import precision_recall_fscore_support

precisions, recalls, f1s, _ = precision_recall_fscore_support(
    y_test, y_pred, labels=[0, 1]
)

ax_m = axes[1, 1]
class_labels = ["Aman (0)", "Restock (1)"]
metric_names = ["Precision", "Recall", "F1-Score"]
metric_vals  = [precisions, recalls, f1s]
colors_m     = ["#42A5F5", "#66BB6A", "#FFA726"]

x     = np.arange(len(class_labels))
width = 0.22

for i, (name, vals, col) in enumerate(zip(metric_names, metric_vals, colors_m)):
    bars = ax_m.bar(
        x + (i - 1) * width, vals, width,
        label=name, color=col, edgecolor="white", linewidth=0.8
    )
    for bar, val in zip(bars, vals):
        ax_m.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.012,
            f"{val:.2f}",
            ha="center", va="bottom", fontsize=9, fontweight="bold"
        )

# Garis accuracy keseluruhan
ax_m.axhline(acc, color="#E53935", linestyle="--", linewidth=1.5,
             label=f"Accuracy = {acc*100:.1f}%")

ax_m.set_title(f"Metrik Evaluasi per Kelas (k={best_k})", fontsize=12)
ax_m.set_ylabel("Score", fontsize=10)
ax_m.set_xticks(x)
ax_m.set_xticklabels(class_labels, fontsize=10)
ax_m.set_ylim(0, 1.15)
ax_m.legend(fontsize=8, loc="lower right")
ax_m.grid(True, axis="y", alpha=0.25, linestyle="--")

plt.tight_layout()
plt.savefig("output_knn.png", dpi=150, bbox_inches="tight")
plt.show()
print("   Visualisasi disimpan ke 'output_knn.png'")

print("\n" + "=" * 60)
print("   STEP 5 SELESAI - KNN Training selesai!")
print("=" * 60)

# ============================================================
# STEP 6: SIMPAN MODEL KNN + PREPROCESSING PIPELINE
# ============================================================

print("\n" + "=" * 60)
print("   STEP 6 - SIMPAN MODEL KNN")
print("=" * 60)

import joblib
import os

# ------------------------------------------------------------
# 6.1 Kumpulkan semua komponen dalam satu dict (pipeline)
#     Semua komponen WAJIB disimpan agar prediksi data baru
#     menghasilkan output yang konsisten dengan training.
# ------------------------------------------------------------
model_pipeline = {
    # ── Model utama ───────────────────────────────────────────
    "knn"          : knn,           # KNeighborsClassifier yang sudah di-fit

    # ── Preprocessing ─────────────────────────────────────────
    "scaler"       : scaler,        # MinMaxScaler (fit di X_train)
    "ord_enc"      : ord_enc,       # OrdinalEncoder untuk kolom 'Ukuran'
    "vt"           : vt,            # VarianceThreshold (drop zero-variance cols)

    # ── Metadata ───────────────────────────────────────────────
    "feature_cols" : list(X_train_smote.columns if hasattr(X_train_smote, "columns")
                          else X.columns),   # urutan kolom yang diharapkan model
    "numeric_cols" : NUMERIC_COLS,           # kolom yang di-scale
    "ohe_jenis"    : list(df_encoded.columns[df_encoded.columns.str.startswith("Jenis_")]),
    "ukuran_order" : UKURAN_ORDER,           # ['s','m','l','xl','2l','3l']
    "threshold"    : THRESHOLD,              # 50 → < 50 = Restock
    "target_col"   : TARGET_COL,
    "label_col"    : LABEL_COL,
    "best_k"       : best_k,
    "random_state" : RANDOM_STATE,
}

# ------------------------------------------------------------
# 6.2 Simpan ke file .pkl
# ------------------------------------------------------------
MODEL_PATH = "knn_model.pkl"
joblib.dump(model_pipeline, MODEL_PATH)
model_size = os.path.getsize(MODEL_PATH) / 1024   # KB

print(f"\n[6.1] Model pipeline berhasil disimpan:")
print(f"   File     : {MODEL_PATH}")
print(f"   Ukuran   : {model_size:.1f} KB")
print(f"\n   Komponen yang disimpan:")
for key in model_pipeline:
    print(f"   ✅  {key}")

# ------------------------------------------------------------
# 6.3 Verifikasi — muat ulang dan prediksi 3 data test pertama
#     Ini membuktikan file .pkl bisa digunakan untuk inference
# ------------------------------------------------------------
print(f"\n[6.2] VERIFIKASI: Load ulang model dari '{MODEL_PATH}' ...")

loaded = joblib.load(MODEL_PATH)
knn_loaded    = loaded["knn"]
scaler_loaded = loaded["scaler"]
nc_loaded     = loaded["numeric_cols"]

# Scale data test (hanya numeric cols) menggunakan scaler yang sudah di-load
X_verify = X_test_scaled.head(3).copy()
y_verify_pred   = knn_loaded.predict(X_verify)
y_verify_actual = y_test.head(3).values

print(f"   {'#':<4}  {'Aktual':<20}  {'Prediksi':<20}  {'Status'}")
print(f"   {'-'*60}")
for i, (actual, pred) in enumerate(zip(y_verify_actual, y_verify_pred)):
    lbl_a = "Perlu Restock (1)" if actual == 1 else "Aman (0)"
    lbl_p = "Perlu Restock (1)" if pred   == 1 else "Aman (0)"
    status = "✅ Benar" if actual == pred else "❌ Salah"
    print(f"   {i+1:<4}  {lbl_a:<20}  {lbl_p:<20}  {status}")

print(f"\n   ✅ Verifikasi selesai — model siap digunakan untuk prediksi!")

# ------------------------------------------------------------
# 6.4 Contoh cara memuat & menggunakan model untuk data BARU
# ------------------------------------------------------------
print(f"\n[6.3] CONTOH PENGGUNAAN MODEL UNTUK DATA BARU:")
print("""
   # ── Di file terpisah (misal: predict.py) ──────────────────
   import joblib
   import pandas as pd
   import numpy as np

   # 1. Muat pipeline
   loaded    = joblib.load("knn_model.pkl")
   knn       = loaded["knn"]
   scaler    = loaded["scaler"]
   ord_enc   = loaded["ord_enc"]
   num_cols  = loaded["numeric_cols"]

   # 2. Siapkan data baru (satu atau beberapa baris)
   #    Kolom: Bulan, Tahun, Jenis, Ukuran, qty_lag1, qty_trend, qty_trend_sign
   data_baru = pd.DataFrame([{
       "Bulan"           : 3,
       "Tahun"           : 2024,
       "Ukuran"          : "m",
       "qty_lag1"        : 40.0,
       "qty_trend"       : -10.0,
       "qty_trend_sign"  : -1,
       "Jenis_combet 24s": 1,
       "Jenis_combet 30s": 0,
   }])

   # 3. Ordinal encode kolom 'Ukuran'
   data_baru["Ukuran"] = ord_enc.transform(data_baru[["Ukuran"]])

   # 4. Scale kolom numerik
   data_baru[num_cols] = scaler.transform(data_baru[num_cols])

   # 5. Prediksi
   prediksi = knn.predict(data_baru)
   label    = "Perlu Restock" if prediksi[0] == 1 else "Aman"
   print(f"Hasil prediksi: {label}")
   # ────────────────────────────────────────────────────────────
""")

print("\n" + "=" * 60)
print("   STEP 6 SELESAI - Model disimpan ke 'knn_model.pkl'!")
print("=" * 60)
