"""
Aplikasi Web Streamlit: DIY Student Expense Cluster (Formulir 3 Kartu A/B/C + Visual Cluster)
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
    [data-testid="stNumberInputStepDown"],
    [data-testid="InputInstructions"] {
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
        "Pola belanja Anda sejalan dengan rata-rata mahasiswa DIY (SBHM 2024: Rp2.966.514/bulan). Pantau pos terbesar seperti makan dan gaya hidup agar tetap terkendali.",
    ),
    2: (
        "Pengeluaran Relatif Tinggi",
        "Pola belanja Anda berada jauh di atas rata-rata SBHM DIY 2024. Evaluasi pos gaya hidup/hiburan dan makan di luar jika ingin menghemat anggaran bulanan.",
    ),
}

HIBURAN_MAP = {
    "Hemat / Jarang (±Rp300.000/bln)": 300_000,
    "Sedang (±Rp685.000/bln)": 685_000,
    "Sering (±Rp1.050.000/bln)": 1_050_000,
    "Sangat Sering (±Rp1.500.000/bln)": 1_500_000,
}

BELANJA_MAP = {
    "Jarang / Hemat (±Rp75.000/bln)": 75_000,
    "Sedang (±Rp160.000/bln)": 160_000,
    "Sering (±Rp300.000/bln)": 300_000,
    "Sangat Sering (±Rp500.000/bln)": 500_000,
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

    # Siapkan data scatter plot 1.000 mahasiswa
    scatter_rows = [
        {
            "Makan & Minum (Ribu Rp)": round(r["makan_minum_rp"] / 1000, 1),
            "Gaya Hidup & Hiburan (Ribu Rp)": round(r["lifestyle_rp"] / 1000, 1),
            "Kelompok": f"Cluster {r['cluster']}",
        }
        for r in rows
    ]

    return {
        "n_data": len(rows),
        "means": means,
        "stds": stds,
        "centers": centers_sorted,
        "silhouette": sil,
        "db": db,
        "inertia": inertia,
        "profiles": profiles,
        "scatter_rows": scatter_rows,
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

    st.header("Visualisasi Sebaran Cluster (1.000 Data)")
    st.scatter_chart(
        pd.DataFrame(MODEL["scatter_rows"]),
        x="Makan & Minum (Ribu Rp)",
        y="Gaya Hidup & Hiburan (Ribu Rp)",
        color="Kelompok",
    )

    st.header("Alur Penggunaan")
    st.markdown(
        "1. Tekan tombol **Mulai Cek Pengeluaran** di bawah ini.\n"
        "2. Lengkapi **3 bagian formulir** (Informasi Keuangan, Aktivitas Perkuliahan, dan Kebiasaan Sehari-hari).\n"
        "3. Tekan **Prediksi Sekarang** untuk melihat cluster, sisa uang saku, grafik perbandingan, posisi Anda di cluster, dan saran singkat."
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
# HALAMAN 2: FORMULIR 3 KARTU (A, B, C) & HASIL CLUSTERING
# ============================================================
else:
    st.title("💰 DIY Student Expense Cluster")
    st.caption("Formulir Prediksi Cluster Pengeluaran Bulanan Mahasiswa DIY")

    if st.button("← Kembali ke Beranda"):
        st.session_state.page = "home"
        st.rerun()

    st.divider()
    st.header("📋 Formulir Prediksi")
    st.write("Lengkapi profil keuangan, aktivitas kuliah, dan kebiasaan sehari-hari Anda.")

    # --- KARTU A: INFORMASI KEUANGAN ---
    with st.container(border=True):
        st.subheader("A. Informasi Keuangan")
        a1, a2 = st.columns(2)
        pemasukan_rp = a1.number_input(
            "Pemasukan bulanan (Rp)",
            min_value=0,
            max_value=50_000_000,
            value=None,
            step=1,
            placeholder="Contoh: 2000000",
            help="Uang saku dan sumber pemasukan lain.",
        )
        status_tinggal = a2.selectbox(
            "Status tempat tinggal",
            ["Kos", "Kontrakan", "Asrama", "Bersama Orang Tua / Wali"],
            index=None,
            placeholder="Pilih status tempat tinggal...",
        )
        biaya_tinggal_rp = a1.number_input(
            "Biaya tempat tinggal (Rp)",
            min_value=0,
            max_value=20_000_000,
            value=None,
            step=1,
            placeholder="0 jika tidak ada",
            help="Kos / kontrakan / asrama per bulan.",
        )
        label_periode = a2.text_input(
            "Label periode (opsional)",
            value="",
            placeholder="Contoh: Desember 2026",
        )

    # --- KARTU B: AKTIVITAS PERKULIAHAN ---
    with st.container(border=True):
        st.subheader("B. Aktivitas Perkuliahan")
        b1, b2 = st.columns(2)
        hari_kampus = b1.number_input(
            "Hari ke kampus per minggu",
            min_value=0,
            max_value=7,
            value=None,
            step=1,
            placeholder="0 sampai 7",
            help="Masukkan angka 0 sampai 7.",
        )
        transport_utama = b2.selectbox(
            "Transportasi utama",
            ["Motor Pribadi", "Mobil Pribadi", "Transportasi Umum / Ojol", "Jalan Kaki / Sepeda"],
            index=None,
            placeholder="Pilih transportasi utama...",
        )
        makan_harian_rp = b1.number_input(
            "Makan harian (Rp)",
            min_value=0,
            max_value=2_000_000,
            value=None,
            step=1,
            placeholder="Contoh: 30000",
            help="Otomatis dikalikan 30 hari.",
        )
        transport_bulanan_rp = b2.number_input(
            "Transportasi bulanan (Rp)",
            min_value=0,
            max_value=20_000_000,
            value=None,
            step=1,
            placeholder="Contoh: 150000",
        )

    # --- KARTU C: KEBIASAAN SEHARI-HARI ---
    with st.container(border=True):
        st.subheader("C. Kebiasaan Sehari-hari")
        c1, c2 = st.columns(2)
        makan_luar = c1.selectbox(
            "Membeli makanan di luar",
            ["Jarang (masak sendiri)", "Kadang-kadang", "Sering", "Hampir setiap hari"],
            index=None,
            placeholder="Pilih frekuensi...",
        )
        belanja_opsi = c2.selectbox(
            "Belanja kebutuhan",
            list(BELANJA_MAP.keys()),
            index=None,
            placeholder="Pilih kategori belanja...",
        )
        hiburan_opsi = c1.selectbox(
            "Pengeluaran hiburan",
            list(HIBURAN_MAP.keys()),
            index=None,
            placeholder="Pilih kategori hiburan...",
        )
        internet_rp = c2.number_input(
            "Internet / paket data (Rp)",
            min_value=0,
            max_value=20_000_000,
            value=None,
            step=1,
            placeholder="0 jika tidak ada",
        )
        tambahan_rp = c1.number_input(
            "Pengeluaran tambahan (Rp)",
            min_value=0,
            max_value=20_000_000,
            value=None,
            step=1,
            placeholder="0 jika tidak ada",
        )
        kesehatan_rp = c2.number_input(
            "Kesehatan / obat (Rp)",
            min_value=0,
            max_value=20_000_000,
            value=None,
            step=1,
            placeholder="0 jika tidak ada",
        )

    submitted = st.button("Prediksi Sekarang", type="primary", use_container_width=True)

    if submitted:
        missing = []
        if pemasukan_rp is None:
            missing.append("Pemasukan bulanan")
        if biaya_tinggal_rp is None:
            missing.append("Biaya tempat tinggal")
        if makan_harian_rp is None:
            missing.append("Makan harian")
        if transport_bulanan_rp is None:
            missing.append("Transportasi bulanan")
        if belanja_opsi is None:
            missing.append("Belanja kebutuhan")
        if hiburan_opsi is None:
            missing.append("Pengeluaran hiburan")
        if internet_rp is None:
            missing.append("Internet / paket data")

        if missing:
            st.warning("Mohon lengkapi kolom wajib berikut: **" + ", ".join(missing) + "**.")
        else:
            mapped_inputs = {
                "makan_minum_rp": float(makan_harian_rp) * 30.0,
                "lifestyle_rp": float(HIBURAN_MAP[hiburan_opsi]),
                "sewa_tempat_tinggal_rp": float(biaya_tinggal_rp),
                "lainnya_rp": float(tambahan_rp or 0),
                "transportasi_rp": float(transport_bulanan_rp),
                "shopping_goods_rp": float(BELANJA_MAP[belanja_opsi]),
                "komunikasi_rp": float(internet_rp),
                "kesehatan_rp": float(kesehatan_rp or 0),
            }

            x_raw = [mapped_inputs[c] for c in FITUR_COLS]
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
            sisa_uang = float(pemasukan_rp) - total_user
            label_cluster, saran = CLUSTER_INFO[pred_cluster]

            judul_periode = f" ({label_periode.strip()})" if label_periode.strip() else ""
            st.divider()
            st.subheader(f"Hasil Analisis{judul_periode}: Cluster {pred_cluster} — {label_cluster}")

            m1, m2, m3 = st.columns(3)
            m1.metric("Estimasi Total / Bulan", fmt_rp(total_user))
            m2.metric("Rata-rata Cluster", fmt_rp(MODEL["profiles"][pred_cluster]["mean_total"]))
            m3.metric(
                "Selisih vs SBHM 2024",
                f"{'+' if selisih_sbhm >= 0 else '-'}{fmt_rp(abs(selisih_sbhm))}",
            )

            if sisa_uang >= 0:
                st.success(f"Estimasi **sisa uang saku**: **{fmt_rp(sisa_uang)}** / bulan dari pemasukan {fmt_rp(pemasukan_rp)}.")
            else:
                st.error(f"Estimasi **defisit**: **{fmt_rp(abs(sisa_uang))}** / bulan dibanding pemasukan {fmt_rp(pemasukan_rp)}.")

            st.info(saran)

            konteks = []
            if status_tinggal:
                konteks.append(f"Tinggal: **{status_tinggal}**")
            if hari_kampus is not None:
                konteks.append(f"Ke kampus: **{hari_kampus} hari/minggu**")
            if transport_utama:
                konteks.append(f"Transportasi: **{transport_utama}**")
            if makan_luar:
                konteks.append(f"Makan di luar: **{makan_luar}**")
            if konteks:
                st.caption("Profil konteks: " + " · ".join(konteks))

            st.subheader("Perbandingan 8 Komponen (Ribu Rupiah)")
            chart_df = pd.DataFrame({
                "Pengeluaran Anda": [round(mapped_inputs[c] / 1000) for c in FITUR_COLS],
                f"Rata-rata Cluster {pred_cluster}": [
                    round(MODEL["profiles"][pred_cluster]["means"][c] / 1000)
                    for c in FITUR_COLS
                ],
            }, index=[LABEL_KOMPONEN[c] for c in FITUR_COLS])
            st.bar_chart(chart_df, stack=False)

            st.subheader("Posisi Anda di Sebaran Cluster (1.000 Data)")
            scatter_with_user = MODEL["scatter_rows"] + [{
                "Makan & Minum (Ribu Rp)": round(mapped_inputs["makan_minum_rp"] / 1000, 1),
                "Gaya Hidup & Hiburan (Ribu Rp)": round(mapped_inputs["lifestyle_rp"] / 1000, 1),
                "Kelompok": "Posisi Anda",
            }]
            st.scatter_chart(
                pd.DataFrame(scatter_with_user),
                x="Makan & Minum (Ribu Rp)",
                y="Gaya Hidup & Hiburan (Ribu Rp)",
                color="Kelompok",
            )

    if st.button("Kembali ke Beranda", use_container_width=True):
        st.session_state.page = "home"
        st.rerun()
