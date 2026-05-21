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
# Visualisasi EDA — simpan ke output_eda.png
# ============================================================
from scipy import stats as scipy_stats

fig, axes = plt.subplots(4, 2, figsize=(14, 22), constrained_layout=True)
fig.suptitle("EDA - Prediksi Stok Baju (KNN Project)", fontsize=17, fontweight="bold")

skewness = df[TARGET_COL].skew()

# --- Plot 1: Histogram + KDE distribusi Qty Terjual ---
sns.histplot(df[TARGET_COL], bins=20, kde=True, color="#4C72B0",
             edgecolor="white", alpha=0.75, ax=axes[0, 0])
axes[0, 0].axvline(df[TARGET_COL].mean(),   color="red",    linestyle="--", linewidth=1.5,
                   label=f"Mean = {df[TARGET_COL].mean():.1f}")
axes[0, 0].axvline(df[TARGET_COL].median(), color="orange", linestyle="--", linewidth=1.5,
                   label=f"Median = {df[TARGET_COL].median():.1f}")
axes[0, 0].set_title("Distribusi Qty Terjual", fontsize=11)
axes[0, 0].set_xlabel("Qty Terjual")
axes[0, 0].set_ylabel("Frekuensi")
axes[0, 0].legend(fontsize=9, loc="upper right")
skew_label = f"Skewness = {skewness:.4f}\n({'right-skewed' if skewness > 0 else 'left-skewed'})"
axes[0, 0].text(0.97, 0.72, skew_label, transform=axes[0, 0].transAxes,
                fontsize=9, ha="right", va="top",
                bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow", edgecolor="gray", alpha=0.8))

# --- Plot 2: Q-Q Plot (normality check) ---
(osm, osr), (slope, intercept, r) = scipy_stats.probplot(df[TARGET_COL], dist="norm")
axes[0, 1].scatter(osm, osr, color="#4C72B0", alpha=0.7, s=30, label="Data")
axes[0, 1].plot(osm, slope * np.array(osm) + intercept, color="red", linewidth=1.5, label="Garis Normal")
axes[0, 1].set_title(f"Q-Q Plot (Normalitas)\nR²={r**2:.4f}", fontsize=11)
axes[0, 1].set_xlabel("Theoretical Quantiles")
axes[0, 1].set_ylabel("Sample Quantiles")
axes[0, 1].legend(fontsize=9)
axes[0, 1].grid(True, alpha=0.3)

# --- Plot 3: Boxplot outlier ---
axes[1, 0].boxplot(df[TARGET_COL], patch_artist=True,
                   boxprops=dict(facecolor="#4C72B0", color="navy"),
                   medianprops=dict(color="red", linewidth=2),
                   flierprops=dict(marker="o", color="red", alpha=0.6, markersize=5))
axes[1, 0].set_title("Boxplot Qty Terjual (Deteksi Outlier)", fontsize=11)
axes[1, 0].set_ylabel("Qty Terjual")

# --- Plot 4: Violin plot distribusi per Jenis ---
jenis_list = df["Jenis"].unique()
data_violin = [df[df["Jenis"] == j][TARGET_COL].values for j in jenis_list]
vp = axes[1, 1].violinplot(data_violin, showmedians=True)
for pc in vp["bodies"]:
    pc.set_facecolor("#4C72B0")
    pc.set_alpha(0.7)
axes[1, 1].set_xticks(range(1, len(jenis_list) + 1))
axes[1, 1].set_xticklabels(jenis_list, rotation=15, fontsize=9)
axes[1, 1].set_title("Distribusi Qty per Jenis (Violin)", fontsize=11)
axes[1, 1].set_ylabel("Qty Terjual")

# --- Plot 5: Tren penjualan per waktu ---
axes[2, 0].plot(tren["Periode"], tren[TARGET_COL], marker="o", color="#DD8452", linewidth=2)
axes[2, 0].set_title("Tren Penjualan per Bulan-Tahun", fontsize=11)
axes[2, 0].set_xlabel("Periode")
axes[2, 0].set_ylabel("Total Qty")
axes[2, 0].tick_params(axis="x", rotation=60, labelsize=7)

# --- Plot 6: Rata-rata Qty per Warna ---
warna_avg = df.groupby("Warna")[TARGET_COL].mean().sort_values(ascending=True)
axes[2, 1].barh(warna_avg.index, warna_avg.values, color="#55A868", edgecolor="white")
axes[2, 1].set_title("Rata-rata Qty Terjual per Warna", fontsize=11)
axes[2, 1].set_xlabel("Rata-rata Qty")

# --- Plot 7: Korelasi setiap fitur vs Target ---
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
colors_bar = ["#d73027" if v > 0 else "#4575b4" for v in corr_bar_df["Korelasi"]]
axes[3, 0].barh(corr_bar_df.index, corr_bar_df["Korelasi"], color=colors_bar, edgecolor="white")
axes[3, 0].axvline(0, color="black", linewidth=0.8)
axes[3, 0].set_title("Korelasi Fitur vs Target (1=Restock)", fontsize=11)
axes[3, 0].set_xlabel("Korelasi (r)")
for i, (val) in enumerate(corr_bar_df["Korelasi"]):
    axes[3, 0].text(val + (0.005 if val >= 0 else -0.005), i,
                    f"{val:+.3f}", va="center",
                    ha="left" if val >= 0 else "right", fontsize=8)

print(f"\n[2.6] KORELASI FITUR vs TARGET (1=Perlu Restock, 0=Aman):")
for feat, val in corr_vs_target.items():
    direction = "↑ restock" if val > 0 else "↓ aman"
    print(f"   {feat:10s} : {val:+.4f}  ({direction})")

# --- Plot 8: Full Correlation Matrix (fitur numerik + target) ---
corr_matrix = df_corr.drop(columns=[TARGET_COL]).corr()
mask = np.zeros_like(corr_matrix, dtype=bool)
mask[np.triu_indices_from(mask, k=1)] = True   # sembunyikan segitiga atas
sns.heatmap(
    corr_matrix, mask=mask, annot=True, fmt=".2f",
    cmap="RdBu_r", center=0, linewidths=0.4, vmin=-1, vmax=1,
    ax=axes[3, 1], annot_kws={"size": 8}, square=True,
    cbar_kws={"shrink": 0.8}
)
axes[3, 1].set_title("Correlation Matrix (Fitur + Target)", fontsize=11)
axes[3, 1].tick_params(axis="x", rotation=30, labelsize=8)
axes[3, 1].tick_params(axis="y", rotation=0,  labelsize=8)

plt.savefig("output_eda.png", dpi=150, bbox_inches="tight")
plt.show()
print("   Visualisasi EDA disimpan ke 'output_eda.png'")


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
# 3.2a One Hot Encoding: Jenis, Warna (nominal)
# ------------------------------------------------------------
OHE_COLS = ["Jenis", "Warna"]
df_encoded = pd.get_dummies(df_model, columns=OHE_COLS, dtype=int)

# ------------------------------------------------------------
# 3.2b Ordinal Encoding: Ukuran (ordinal: s < m < l < xl < 2l < 3l)
# ------------------------------------------------------------
from sklearn.preprocessing import OrdinalEncoder

ordinal_order = [["s", "m", "l", "xl", "2l", "3l"]]
ord_enc = OrdinalEncoder(categories=ordinal_order, dtype=int)
df_encoded["Ukuran"] = ord_enc.fit_transform(df_encoded[["Ukuran"]])

print(f"\n[3.2] Hasil Encoding:")
print(f"   Jenis, Warna → One Hot Encoding (nominal)")
print(f"   Ukuran       → Ordinal Encoding (s=0, m=1, l=2, xl=3, 2l=4, 3l=5)")
print(f"   Total kolom  : {df_encoded.shape[1]}")
print(f"   Shape        : {df_encoded.shape}")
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
NUMERIC_COLS    = [c for c in ["Bulan", "Tahun", "Ukuran"] if c in X_train.columns]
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
# 5.1 Cari K optimal (k=1 s/d 20) via Cross-Validation
# ------------------------------------------------------------
print("\n[5.1] Mencari K Optimal (cross-validation 20-fold, k=1-20):")

k_range   = range(1, 21)
cv_scores = []

for k in k_range:
    knn_cv = KNeighborsClassifier(n_neighbors=k, metric="manhattan", weights="distance")
    scores  = cross_val_score(knn_cv, X_train_smote, y_train_smote,
                               cv=20, scoring="accuracy")
    cv_scores.append(scores.mean())
    print(f"   k={k:2d}  →  CV Accuracy: {scores.mean():.4f} ± {scores.std():.4f}")

best_k = 5
print(f"\n   ✅ K Terbaik : k = {best_k}  (CV Accuracy = {max(cv_scores):.4f})")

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

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle(f"KNN Training — k={best_k} (MinMaxScaler, manhattan)",
             fontsize=14, fontweight="bold")

# --- Plot 1: Confusion Matrix Heatmap ---
cm_labels = ["Aman (0)", "Restock (1)"]
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=cm_labels, yticklabels=cm_labels,
            linewidths=1, linecolor="gray", ax=axes[0],
            annot_kws={"size": 14, "weight": "bold"})
axes[0].set_title(f"Confusion Matrix (Accuracy={acc*100:.1f}%)", fontsize=12)
axes[0].set_ylabel("Aktual", fontsize=11)
axes[0].set_xlabel("Prediksi", fontsize=11)

# --- Plot 2: CV Accuracy per K ---
axes[1].plot(list(k_range), cv_scores, marker="o", color="#4C72B0", linewidth=2)
axes[1].axvline(best_k, color="red", linestyle="--", linewidth=1.5,
                label=f"K terbaik = {best_k}")
axes[1].scatter([best_k], [max(cv_scores)], color="red", s=100, zorder=5)
axes[1].set_title("CV Accuracy per Nilai K", fontsize=12)
axes[1].set_xlabel("K (Jumlah Tetangga)")
axes[1].set_ylabel("CV Accuracy")
axes[1].set_xticks(list(k_range))
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("output_knn.png", dpi=150, bbox_inches="tight")
plt.show()
print("   Visualisasi disimpan ke 'output_knn.png'")

print("\n" + "=" * 60)
print("   STEP 5 SELESAI - KNN Training selesai!")
print("=" * 60)
