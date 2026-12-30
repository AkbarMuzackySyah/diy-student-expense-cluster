"""
Aplikasi Web Streamlit: DIY Student Expense Cluster
Pengelompokan Pola Pengeluaran Bulanan Mahasiswa DIY (K-Means, acuan SBHM 2024)

Deploy di Streamlit Community Cloud: GitHub -> https://share.streamlit.io/
"""

from pathlib import Path
import sys
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from preprocessing import FITUR_COLS, LABEL_KOMPONEN, load_and_clean, scale_features
from clustering import fit_kmeans, sq_euclidean
from evaluation import davies_bouldin_score, silhouette_score

st.set_page_config(
    page_title="DIY Student Expense Cluster",
    page_icon="💰",
    layout="centered",
)

st.markdown(
    """
    <style>
    button.step-up,
    button.step-down,
    [data-testid="stNumberInputStepUp"],
    [data-testid="stNumberInputStepDown"] {
        display: none !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if "page" not in st.session_state:
    st.session_state.page = "home"

SBHM_MEAN = 2_966_514

CLUSTER_INFO = {
    0: (
        "Pengeluaran Relatif Rendah",
        "Pola belanja Anda berada di bawah rata-rata SBHM DIY 2024. Pertahankan alokasi hemat dan sisihkan selisihnya untuk tabungan atau dana darurat.",
    ),
    1: (
        "Pengeluaran Menengah",
        "Pola belanja Anda sejalan dengan rata-rata mahasiswa DIY (SBHM 2024: Rp2.966.514/bulan). Pantau pos terbesar seperti makan dan lifestyle agar tetap terkendali.",
    ),
    2: (
        "Pengeluaran Relatif Tinggi",
        "Pola belanja Anda berada jauh di atas rata-rata SBHM DIY 2024. Evaluasi pos lifestyle dan makan di luar jika ingin menghemat anggaran bulanan.",
    ),
}


def fmt_rp(angka: float) -> str:
    return f"Rp{angka:,.0f}".replace(",", ".")


@st.cache_data
def train_model():
    csv_path = ROOT_DIR / "dataset" / "dataset_sintetis_pengeluaran_mahasiswa_diy_2024_1000.csv"
    rows, _, _ = load_and_clean(csv_path)
    X_scaled, means, stds = scale_features(rows)

    labels, centers, inertia = fit_kmeans(X_scaled, k=3, random_state=42, n_init=8)
    sil = silhouette_score(X_scaled, labels)
    db = davies_bouldin_score(X_scaled, labels, centers)

    for r, lbl in zip(rows, labels):
        r["cluster"] = lbl

    # Urutkan Cluster 0 = terendah, Cluster 1 = menengah, Cluster 2 = tertinggi
    cluster_means = {
        c: sum(r["total_pengeluaran_rp"] for r in rows if r["cluster"] == c)
        / sum(1 for r in rows if r["cluster"] == c)
        for c in range(3)
    }
    order = sorted(cluster_means, key=cluster_means.get)
    remap = {old: new for new, old in enumerate(order)}
    for r in rows:
        r["cluster"] = remap[r["cluster"]]
    centers_sorted = [centers[old] for old in order]

    profiles = {}
    for c in range(3):
        members = [r for r in rows if r["cluster"] == c]
        profiles[c] = {
            "count": len(members),
            "mean_total": sum(r["total_pengeluaran_rp"] for r in members) / len(members),
            "means": {col: sum(r[col] for r in members) / len(members) for col in FITUR_COLS},
        }

    return {
        "n_data": len(rows),
        "means": means,
        "stds": stds,
        "centers": centers_sorted,
        "silhouette": sil,
        "db": db,
        "inertia": inertia,
        "profiles": profiles,
    }


MODEL = train_model()


# ============================================================
# HALAMAN 1: BERANDA
# ============================================================
if st.session_state.page == "home":
    st.title("💰 DIY Student Expense Cluster")
    st.subheader("Pengelompokan Pola Pengeluaran Bulanan Mahasiswa DIY")
    st.write(
        "Sistem berbasis *Machine Learning* untuk mengelompokkan pola pengeluaran bulanan mahasiswa "
        "(**Relatif Rendah**, **Menengah**, atau **Relatif Tinggi**) berdasarkan 8 komponen biaya hidup "
        "mengacu pada statistik agregat **SBHM DIY 2024**."
    )
    st.divider()

    st.header("Tentang Algoritma K-Means")
    st.write(
        "Aplikasi ini menggunakan algoritma **K-Means Clustering** (*Unsupervised Learning* dengan "
        "inisialisasi **K-Means++** dan standardisasi *StandardScaler*) untuk membentuk **3 segmen "
        "pengeluaran** dari **1.000 data sintetis** yang rata-rata delapan komponennya dikalibrasi "
        "terhadap **Survei Biaya Hidup Mahasiswa (SBHM) DIY 2024** (Bank Indonesia, Februari 2025)."
    )

    c1, c2 = st.columns(2)
    c1.metric("Algoritma", "K-Means (k = 3)")
    c2.metric("Jumlah Fitur", "8 Pos Biaya")

    c3, c4 = st.columns(2)
    c3.metric("Silhouette Score (k = 3)", f"{MODEL['silhouette']:.4f}".replace(".", ","))
    c4.metric("Rata-rata SBHM 2024", fmt_rp(SBHM_MEAN))

    st.caption(
        f"Metrik evaluasi aktual pada {MODEL['n_data']} data sintetis "
        f"(Davies-Bouldin Index: {MODEL['db']:.4f}, Inertia: {MODEL['inertia']:.2f}). "
        "Pada uji k = 2 s.d. 8, Silhouette tertinggi tercatat pada k = 2 (0,2475)."
    )

    st.header("Alur Penggunaan")
    st.markdown(
        "1. Tekan tombol **Mulai Cek Pengeluaran** di bawah ini.\n"
        "2. Isi nominal **8 komponen pengeluaran bulanan** Anda dalam Rupiah.\n"
        "3. Tekan **Prediksi Sekarang** untuk melihat cluster, perbandingan, grafik, dan saran singkat."
    )

    if st.button("Mulai Cek Pengeluaran", type="primary", use_container_width=True):
        st.session_state.page = "form"
        st.rerun()

    st.divider()
    st.caption(
        "Catatan: Aplikasi ini menggunakan dataset sintetis berbasis statistik agregat SBHM DIY 2024 "
        "untuk keperluan pembelajaran Machine Learning, bukan penilaian finansial resmi."
    )


# ============================================================
# HALAMAN 2: FORMULIR INPUT & HASIL CLUSTERING
# ============================================================
else:
    st.title("💰 DIY Student Expense Cluster")
    st.caption("Formulir Prediksi Cluster Pengeluaran Bulanan Mahasiswa DIY")

    if st.button("← Kembali ke Beranda"):
        st.session_state.page = "home"
        st.rerun()

    st.divider()
    st.header("📋 Formulir Prediksi")
    st.write("Lengkapi seluruh **8 komponen pengeluaran bulanan** Anda dalam Rupiah.")

    placeholders = {
        "makan_minum_rp": "Contoh: 780000",
        "lifestyle_rp": "Contoh: 685000",
        "sewa_tempat_tinggal_rp": "Contoh: 655000",
        "lainnya_rp": "Contoh: 240000",
        "transportasi_rp": "Contoh: 190000",
        "shopping_goods_rp": "Contoh: 160000",
        "komunikasi_rp": "Contoh: 160000",
        "kesehatan_rp": "Contoh: 90000",
    }

    with st.container(border=True):
        st.subheader("1. Komponen Biaya Hidup (Rp / Bulan)")
        inputs = {}
        col_left, col_right = st.columns(2)
        for idx, col in enumerate(FITUR_COLS):
            target = col_left if idx % 2 == 0 else col_right
            inputs[col] = target.number_input(
                LABEL_KOMPONEN[col],
                min_value=0,
                max_value=20_000_000,
                value=None,
                step=1,
                placeholder=placeholders[col],
            )

        submitted = st.button("Prediksi Sekarang", type="primary", use_container_width=True)

    if submitted:
        if any(v is None for v in inputs.values()):
            st.warning("Mohon lengkapi semua 8 komponen pengeluaran terlebih dahulu.")
        else:
            x_raw = [float(inputs[c]) for c in FITUR_COLS]
            x_scaled = [
                (x_raw[j] - MODEL["means"][j]) / MODEL["stds"][j]
                for j in range(len(FITUR_COLS))
            ]
            pred_cluster = min(
                range(3),
                key=lambda j: sq_euclidean(x_scaled, MODEL["centers"][j]),
            )
            total_user = sum(x_raw)
            selisih_sbhm = total_user - SBHM_MEAN
            label_cluster, saran = CLUSTER_INFO[pred_cluster]

            st.divider()
            st.subheader(f"Hasil Analisis: Cluster {pred_cluster} — {label_cluster}")

            m1, m2, m3 = st.columns(3)
            m1.metric("Total Pengeluaran Anda", fmt_rp(total_user))
            m2.metric("Rata-rata Cluster", fmt_rp(MODEL["profiles"][pred_cluster]["mean_total"]))
            m3.metric(
                "Selisih vs SBHM 2024",
                f"{'+' if selisih_sbhm >= 0 else '-'}{fmt_rp(abs(selisih_sbhm))}",
            )

            st.info(saran)

            st.subheader("Perbandingan 8 Komponen (Ribu Rupiah)")
            chart_df = pd.DataFrame({
                "Pengeluaran Anda": [round(inputs[c] / 1000) for c in FITUR_COLS],
                f"Rata-rata Cluster {pred_cluster}": [
                    round(MODEL["profiles"][pred_cluster]["means"][c] / 1000)
                    for c in FITUR_COLS
                ],
            }, index=[LABEL_KOMPONEN[c] for c in FITUR_COLS])
            st.bar_chart(chart_df)

    if st.button("Kembali ke Beranda", use_container_width=True):
        st.session_state.page = "home"
        st.rerun()
