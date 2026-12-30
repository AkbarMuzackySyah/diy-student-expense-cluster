"""Program utama K-Means Clustering (100% Pure Python)."""

import csv
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from preprocessing import FITUR_COLS, load_and_clean, scale_features
from clustering import fit_kmeans
from evaluation import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from visualization import save_visualizations


def main():
    root_dir = SRC_DIR.parent
    data_path = root_dir / "dataset" / "dataset_sintetis_pengeluaran_mahasiswa_diy_2024_1000.csv"
    output_dir = root_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    rows, fieldnames, missing_count = load_and_clean(data_path)
    X_scaled, means, stds = scale_features(rows)
    avg_total = sum(r["total_pengeluaran_rp"] for r in rows) / len(rows)

    print("=" * 68)
    print("1. INFORMASI DATASET (Pure Python Mode)")
    print("=" * 68)
    print(f"Ukuran dataset       : {len(rows)} baris x {len(fieldnames)} kolom")
    print(f"Total missing values : {missing_count}")
    print(f"Rata-rata total (Rp) : Rp{avg_total:,.0f}")

    print("\n" + "=" * 68)
    print("2. EVALUASI JUMLAH CLUSTER (k = 2 s.d. 8)")
    print("=" * 68)
    k_range = list(range(2, 9))
    inertias, sil_scores, models = [], [], {}

    for k in k_range:
        labels, centers, inertia = fit_kmeans(X_scaled, k, random_state=42, n_init=8)
        sil = silhouette_score(X_scaled, labels)
        db = davies_bouldin_score(X_scaled, labels, centers)
        ch = calinski_harabasz_score(X_scaled, labels, centers)
        inertias.append(inertia)
        sil_scores.append(sil)
        models[k] = (labels, centers, inertia, sil, db, ch)
        print(f"k = {k} | Inertia = {inertia:8.2f} | Silhouette = {sil:.4f} | Davies-Bouldin = {db:.4f} | Calinski-Harabasz = {ch:.2f}")

    best_k = k_range[sil_scores.index(max(sil_scores))]
    print(f"\nRekomendasi matematis Silhouette tertinggi: k = {best_k} (Silhouette = {max(sil_scores):.4f})")

    labels_k3 = models[3][0]
    for r, lbl in zip(rows, labels_k3):
        r["cluster"] = lbl
    cluster_means = {
        c: sum(r["total_pengeluaran_rp"] for r in rows if r["cluster"] == c) /
           sum(1 for r in rows if r["cluster"] == c)
        for c in range(3)
    }
    remap = {old: new for new, old in enumerate(sorted(cluster_means, key=cluster_means.get))}
    for r in rows:
        r["cluster"] = remap[r["cluster"]]

    print("\n" + "=" * 68)
    print("3. PROFIL CLUSTER K-MEANS (k = 3)")
    print("=" * 68)
    for c in range(3):
        m = [r for r in rows if r["cluster"] == c]
        print(
            f"Cluster {c} (n={len(m):3d}) | Total: Rp{sum(r['total_pengeluaran_rp'] for r in m)/len(m):,.0f} "
            f"| Makan: Rp{sum(r['makan_minum_rp'] for r in m)/len(m):,.0f} "
            f"| Lifestyle: Rp{sum(r['lifestyle_rp'] for r in m)/len(m):,.0f} "
            f"| Sewa: Rp{sum(r['sewa_tempat_tinggal_rp'] for r in m)/len(m):,.0f}"
        )

    out_fields = fieldnames + (["cluster"] if "cluster" not in fieldnames else [])
    with open(output_dir / "hasil_clustering.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=out_fields)
        writer.writeheader()
        for r in rows:
            row_out = dict(r)
            for col in FITUR_COLS + ["total_pengeluaran_rp"]:
                row_out[col] = int(round(row_out[col]))
            writer.writerow(row_out)

    save_visualizations(rows, X_scaled, means, stds, k_range, inertias, sil_scores, best_k, output_dir)
    print(f"\nSelesai! File tersimpan di: {output_dir}")


if __name__ == "__main__":
    main()