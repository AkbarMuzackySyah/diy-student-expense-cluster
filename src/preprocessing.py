"""Modul pemuatan, pembersihan data, dan standardisasi fitur (Pure Python)."""

import csv
import math
import statistics
from pathlib import Path

FITUR_COLS = [
    "makan_minum_rp",
    "lifestyle_rp",
    "sewa_tempat_tinggal_rp",
    "lainnya_rp",
    "transportasi_rp",
    "shopping_goods_rp",
    "komunikasi_rp",
    "kesehatan_rp",
]

LABEL_KOMPONEN = {
    "makan_minum_rp": "Makan & Minum",
    "lifestyle_rp": "Gaya Hidup & Hiburan",
    "sewa_tempat_tinggal_rp": "Sewa Kos / Kontrakan",
    "lainnya_rp": "Lainnya",
    "transportasi_rp": "Transportasi",
    "shopping_goods_rp": "Belanja Barang",
    "komunikasi_rp": "Pulsa & Internet",
    "kesehatan_rp": "Kesehatan",
}


def load_and_clean(csv_path: Path):
    seen = set()
    rows = []
    with open(csv_path, mode="r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        for row in reader:
            key = tuple(row.get(c, "") for c in fieldnames)
            if key not in seen:
                seen.add(key)
                rows.append(dict(row))

    missing_count = 0
    for col in FITUR_COLS:
        valid = [float(r[col]) for r in rows if (r.get(col) or "").strip() != ""]
        med = statistics.median(valid) if valid else 0.0
        for r in rows:
            val = (r.get(col) or "").strip()
            if val == "":
                missing_count += 1
                r[col] = med
            else:
                r[col] = float(val)

    for r in rows:
        tot_raw = (r.get("total_pengeluaran_rp") or "").strip()
        r["total_pengeluaran_rp"] = float(tot_raw) if tot_raw != "" else sum(r[c] for c in FITUR_COLS)

    return rows, fieldnames, missing_count


def scale_features(rows):
    X = [[r[c] for c in FITUR_COLS] for r in rows]
    n, d = len(X), len(FITUR_COLS)
    means = [sum(X[i][j] for i in range(n)) / n for j in range(d)]
    stds = []
    for j in range(d):
        var = sum((X[i][j] - means[j]) ** 2 for i in range(n)) / n
        s = math.sqrt(var)
        stds.append(s if s > 0 else 1.0)
    X_scaled = [[(X[i][j] - means[j]) / stds[j] for j in range(d)] for i in range(n)]
    return X_scaled, means, stds
