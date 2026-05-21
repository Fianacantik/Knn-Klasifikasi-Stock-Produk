import csv
import random

random.seed(42)

jenis_list = ["combet 30s", "combet 24s"]
warna_list = ["hitam", "merah", "hijau", "kuning", "abu", "putih", "navy", "pink", "biru"]
ukuran_list = ["s", "m", "l", "xl", "2l", "3l"]

# Bobot ukuran (l dan xl paling banyak terjual)
ukuran_weights = [5, 8, 25, 30, 8, 4]

def random_qty():
    return random.randint(3, 150)

def generate_rows_for_month(bulan, tahun, n_rows):
    """Generate n_rows data untuk bulan dan tahun tertentu."""
    rows = []
    used = set()
    for _ in range(n_rows):
        attempt = 0
        while attempt < 100:
            j = random.choice(jenis_list)
            w = random.choice(warna_list)
            u = random.choices(ukuran_list, weights=ukuran_weights, k=1)[0]
            key = (j, w, u)
            if key not in used:
                used.add(key)
                rows.append({
                    "Bulan": bulan,
                    "Tahun": tahun,
                    "Jenis": j,
                    "Warna": w,
                    "Ukuran": u,
                    "Qty Terjual": random_qty()
                })
                break
            attempt += 1
        else:
            # Fallback: izinkan duplikat jika kombinasi habis
            rows.append({
                "Bulan": bulan,
                "Tahun": tahun,
                "Jenis": j,
                "Warna": w,
                "Ukuran": u,
                "Qty Terjual": random_qty()
            })
    return rows

# ============================================================
# DATA EXISTING 2024 & 2025 (diambil dari dataset.csv asli)
# ============================================================
existing_data = [
    # ---- 2024 ----
    (1,2024,"combet 30s","hitam","s",5),
    (1,2024,"combet 30s","hitam","m",10),
    (1,2024,"combet 30s","hitam","l",20),
    (1,2024,"combet 30s","merah","l",35),
    (2,2024,"combet 24s","hitam","l",50),
    (2,2024,"combet 24s","hitam","xl",15),
    (3,2024,"combet 30s","hijau","s",5),
    (3,2024,"combet 30s","hijau","l",23),
    (3,2024,"combet 30s","hijau","xl",27),
    (3,2024,"combet 24s","merah","s",11),
    (4,2024,"combet 24s","putih","l",20),
    (4,2024,"combet 24s","putih","xl",78),
    (4,2024,"combet 24s","abu","xl",12),
    (4,2024,"combet 30s","hitam","xl",50),
    (5,2024,"combet 30s","putih","xl",40),
    (5,2024,"combet 24s","merah","l",23),
    (5,2024,"combet 24s","abu","xl",102),
    (5,2024,"combet 24s","hitam","s",10),
    (6,2024,"combet 30s","pink","s",12),
    (6,2024,"combet 30s","pink","l",68),
    (6,2024,"combet 30s","pink","xl",50),
    (6,2024,"combet 30s","hijau","xl",60),
    (7,2024,"combet 30s","abu","l",48),
    (7,2024,"combet 30s","abu","2l",2),
    (7,2024,"combet 24s","navy","s",3),
    (7,2024,"combet 24s","navy","l",27),
    (8,2024,"combet 24s","hitam","l",35),
    (8,2024,"combet 24s","hitam","xl",75),
    (8,2024,"combet 24s","hijau","l",100),
    (8,2024,"combet 24s","kuning","s",16),
    (9,2024,"combet 24s","pink","s",17),
    (9,2024,"combet 24s","pink","l",24),
    (9,2024,"combet 24s","abu","xl",29),
    (9,2024,"combet 30s","abu","l",51),
    (10,2024,"combet 24s","putih","xl",68),
    (10,2024,"combet 30s","merah","l",45),
    (10,2024,"combet 30s","merah","xl",30),
    (10,2024,"combet 24s","biru","l",20),
    (11,2024,"combet 24s","hijau","l",20),
    (11,2024,"combet 24s","hijau","xl",80),
    (11,2024,"combet 30s","putih","l",35),
    (11,2024,"combet 30s","putih","xl",15),
    (12,2024,"combet 30s","abu","s",5),
    (12,2024,"combet 30s","abu","l",88),
    (12,2024,"combet 30s","abu","xl",34),
    (12,2024,"combet 24s","kuning","l",23),
    # ---- 2025 ----
    (1,2025,"combet 24s","biru","l",35),
    (1,2025,"combet 24s","biru","xl",40),
    (1,2025,"combet 30s","hitam","s",20),
    (1,2025,"combet 30s","hitam","l",55),
    (2,2025,"combet 24s","kuning","s",15),
    (2,2025,"combet 24s","kuning","m",20),
    (2,2025,"combet 24s","kuning","l",25),
    (2,2025,"combet 24s","hitam","m",18),
    (3,2025,"combet 30s","hijau","xl",100),
    (3,2025,"combet 30s","merah","l",15),
    (3,2025,"combet 30s","merah","xl",90),
    (3,2025,"combet 24s","abu","s",7),
    (4,2025,"combet 24s","abu","l",12),
    (4,2025,"combet 24s","abu","xl",7),
    (4,2025,"combet 30s","putih","xl",24),
    (4,2025,"combet 30s","merah","l",50),
    (5,2025,"combet 24s","hijau","l",150),
    (5,2025,"combet 30s","hitam","l",40),
    (5,2025,"combet 30s","hitam","xl",30),
    (5,2025,"combet 24s","merah","xl",45),
    (6,2025,"combet 30s","kuning","s",36),
    (6,2025,"combet 30s","kuning","l",14),
    (6,2025,"combet 30s","hijau","l",80),
    (6,2025,"combet 24s","hitam","l",100),
    (7,2025,"combet 24s","pink","l",32),
    (7,2025,"combet 24s","pink","xl",150),
    (7,2025,"combet 24s","hitam","xl",75),
    (7,2025,"combet 30s","merah","l",105),
    (8,2025,"combet 30s","abu","s",14),
    (8,2025,"combet 30s","abu","xl",60),
    (8,2025,"combet 24s","merah","l",200),
    (8,2025,"combet 24s","merah","xl",200),
    (9,2025,"combet 30s","abu","s",3),
    (9,2025,"combet 30s","abu","l",12),
    (9,2025,"combet 30s","hitam","l",40),
    (9,2025,"combet 30s","hitam","xl",50),
    (10,2025,"combet 30s","putih","l",75),
    (10,2025,"combet 30s","putih","xl",75),
    (10,2025,"combet 24s","hitam","l",50),
    (10,2025,"combet 24s","biru","xl",30),
    (11,2025,"combet 30s","putih","s",17),
    (11,2025,"combet 30s","putih","l",23),
    (11,2025,"combet 30s","putih","xl",40),
    (11,2025,"combet 24s","navy","l",35),
    (12,2025,"combet 30s","hitam","xl",100),
    (12,2025,"combet 24s","merah","l",75),
    (12,2025,"combet 24s","merah","xl",50),
    (12,2025,"combet 30s","abu","l",60),
]

# Bulan Februari (2) hanya 2 baris (boleh kurang dari 4)
# Semua bulan lain: 4 baris

def get_required_rows(bulan):
    return 2 if bulan == 2 else 4

# ============================================================
# GENERATE DATA 2020-2023 (baru semua)
# ============================================================
generated_years_data = []  # menampung 2020, 2021, 2022, 2023
for tahun_gen in [2020, 2021, 2022, 2023]:
    for bulan in range(1, 13):
        n = get_required_rows(bulan)
        rows = generate_rows_for_month(bulan, tahun_gen, n)
        generated_years_data.extend(rows)

# ============================================================
# VALIDASI & PENYESUAIAN DATA EXISTING 2024 & 2025
# ============================================================
# Kelompokkan existing data per (bulan, tahun)
from collections import defaultdict

grouped = defaultdict(list)
for row in existing_data:
    bulan, tahun = row[0], row[1]
    grouped[(bulan, tahun)].append(row)

final_existing = []
for bulan in range(1, 13):
    for tahun in [2024, 2025]:
        required = get_required_rows(bulan)
        rows = grouped[(bulan, tahun)]

        if len(rows) >= required:
            # Ambil tepat 'required' baris (buang yang lebih)
            selected = rows[:required]
        else:
            # Tambah baris baru agar genap
            existing_keys = {(r[2], r[3], r[4]) for r in rows}
            extra_needed = required - len(rows)
            extra = []
            attempt_total = 0
            while len(extra) < extra_needed and attempt_total < 500:
                j = random.choice(jenis_list)
                w = random.choice(warna_list)
                u = random.choices(ukuran_list, weights=ukuran_weights, k=1)[0]
                key = (j, w, u)
                if key not in existing_keys:
                    existing_keys.add(key)
                    extra.append((bulan, tahun, j, w, u, random_qty()))
                attempt_total += 1
            selected = rows + extra

        final_existing.extend(selected)

# ============================================================
# GABUNGKAN & TULIS KE CSV
# ============================================================
all_rows = []

# 2020-2023 (generated)
for r in generated_years_data:
    all_rows.append([r["Bulan"], r["Tahun"], r["Jenis"], r["Warna"], r["Ukuran"], r["Qty Terjual"]])

# 2024 & 2025 (existing + padded)
for r in final_existing:
    all_rows.append([r[0], r[1], r[2], r[3], r[4], r[5]])

output_path = "/home/skylantern/Projects/knn-project/dataset.csv"
with open(output_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["No", "Bulan", "Tahun", "Jenis", "Warna", "Ukuran", "Qty Terjual"])
    for i, row in enumerate(all_rows, start=1):
        writer.writerow([i] + list(row))

# Verifikasi
print(f"Total baris data: {len(all_rows)}")
print(f"\nRincian per Bulan & Tahun:")
print(f"{'Tahun':<6} {'Bulan':<6} {'Jumlah Baris':<15} {'Status'}")
print("-" * 45)
from collections import Counter
counter = Counter()
for r in all_rows:
    counter[(r[1], r[0])] += 1

for tahun in [2020, 2021, 2022, 2023, 2024, 2025]:
    for bulan in range(1, 13):
        count = counter[(tahun, bulan)]
        required = get_required_rows(bulan)
        status = "✓ OK" if count == required else f"⚠ (butuh {required})"
        print(f"{tahun:<6} {bulan:<6} {count:<15} {status}")
    print()

print(f"\nFile berhasil disimpan ke: {output_path}")
