"""
Aplikasi Web Streamlit: DIY Student Expense Cluster
- Pengelompokan (Unsupervised) : K-Means Clustering (8 pos biaya, acuan SBHM 2024)
- Prediksi (Supervised)        : Linear SVM (OvO) vs Gaussian Naive Bayes (3 pos utama)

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
from classification import (
    CLS_LABELS,
    predict_gnb,
    predict_svm_ovo,
    train_and_evaluate,
    transform_scaler,
)

st.set_page_config(
    page_title="DIY Student Expense Cluster",
    page_icon="💰",
    layout="centered",
)

# ============================================================
# POLISH UI — EMERALD & DEEP SLATE (STRUKTUR TETAP SAMA)
# ============================================================
st.markdown(
    """
    <style>
    /* Sembunyikan tombol +/- dan teks hint "Press Enter to apply" */
    button.step-up,
    button.step-down,
    [data-testid="stNumberInputStepUp"],
    [data-testid="stNumberInputStepDown"],
    [data-testid="InputInstructions"] {
        display: none !important;
    }

    /* Ruang atas/bawah lebih proporsional */
    .block-container {
        padding-top: 2rem !important;
        padding-bottom: 3rem !important;
        max-width: 820px;
    }

    /* Hero Banner */
    .hero-card {
        background: linear-gradient(135deg, #064e3b 0%, #0f172a 60%, #111827 100%);
        border: 1px solid rgba(52, 211, 153, 0.30);
        border-radius: 18px;
        padding: 28px 30px;
        margin-bottom: 22px;
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.25);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(16, 185, 129, 0.16);
        color: #6ee7b7;
        border: 1px solid rgba(52, 211, 153, 0.38);
        border-radius: 999px;
        padding: 4px 12px;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        margin-bottom: 10px;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        color: #f8fafc;
        margin: 0 0 6px 0;
        line-height: 1.2;
    }
    .hero-subtitle {
        font-size: 1.05rem;
        font-weight: 600;
        color: #a7f3d0;
        margin: 0 0 10px 0;
    }
    .hero-desc {
        font-size: 0.94rem;
        color: #cbd5e1;
        line-height: 1.55;
        margin: 0;
    }

    /* Header mini untuk Halaman Formulir */
    .form-hero {
        background: linear-gradient(135deg, #064e3b 0%, #0f172a 70%);
        border: 1px solid rgba(52, 211, 153, 0.26);
        border-radius: 16px;
        padding: 20px 24px;
        margin-bottom: 16px;
    }
    .form-hero-title {
        font-size: 1.65rem;
        font-weight: 800;
        color: #f8fafc;
        margin: 0 0 4px 0;
    }
    .form-hero-sub {
        font-size: 0.9rem;
        color: #cbd5e1;
        margin: 0;
    }

    /* Kartu metrik K-Means */
    .stat-card {
        background: rgba(15, 23, 42, 0.78);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-top: 3px solid var(--accent, #10b981);
        border-radius: 12px;
        padding: 14px 16px;
        margin-bottom: 10px;
    }
    .stat-label {
        font-size: 0.74rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #94a3b8;
    }
    .stat-value {
        font-size: 1.42rem;
        font-weight: 800;
        color: #f8fafc;
        margin-top: 4px;
    }

    /* Pill label Cluster / Kategori */
    .pill {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 700;
        color: #f8fafc;
        margin-bottom: 6px;
    }

    /* Kartu Hasil Analisis (bersebelahan) */
    .result-box {
        background: rgba(15, 23, 42, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.20);
        border-left: 4px solid var(--accent, #10b981);
        border-radius: 14px;
        padding: 16px 18px;
        height: 100%;
    }
    .result-kicker {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94a3b8;
        margin-bottom: 4px;
    }
    .result-title {
        font-size: 1.25rem;
        font-weight: 800;
        color: #f8fafc;
        margin: 0 0 6px 0;
        line-height: 1.25;
    }
    .result-sub {
        font-size: 0.86rem;
        color: #cbd5e1;
        margin: 0;
    }

    /* Radio button horizontal agar tampil seperti pill modern */
    div[data-testid="stRadio"] > div[role="radiogroup"] {
        gap: 12px;
        margin-top: 4px;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] label {
        background: rgba(30, 41, 59, 0.55);
        border: 1px solid rgba(148, 163, 184, 0.26);
        border-radius: 10px;
        padding: 8px 16px;
        transition: all 0.15s ease;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] label:hover {
        border-color: rgba(16, 185, 129, 0.7);
        background: rgba(16, 185, 129, 0.10);
    }

    /* Border container lebih halus */
    [data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: 14px !important;
        border-color: rgba(148, 163, 184, 0.22) !important;
        background: rgba(15, 23, 42, 0.32);
    }

    /* Tombol utama Emerald */
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #10b981 0%, #059669 100%) !important;
        border: none !important;
        color: #ecfdf5 !important;
        font-weight: 700 !important;
        border-radius: 12px !important;
        padding: 0.65rem 1.2rem !important;
        box-shadow: 0 6px 18px rgba(16, 185, 129, 0.22);
        transition: transform 0.1s ease, filter 0.15s ease;
    }
    div.stButton > button[kind="primary"]:hover {
        filter: brightness(1.06);
        color: #ffffff !important;
    }

    /* Accent radio / input focus */
    input:focus {
        border-color: #10b981 !important;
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
        "#10b981",
        "Pola belanja Anda berada di bawah rata-rata SBHM DIY 2024. Pertahankan alokasi hemat dan sisihkan selisihnya untuk tabungan atau dana darurat.",
    ),
    1: (
        "Pengeluaran Menengah",
        "#0ea5e9",
        "Pola belanja Anda sejalan dengan rata-rata mahasiswa DIY (SBHM 2024: Rp2.966.514/bulan). Pantau pos terbesar seperti makan dan gaya hidup agar tetap terkendali.",
    ),
    2: (
        "Pengeluaran Relatif Tinggi",
        "#f59e0b",
        "Pola belanja Anda berada jauh di atas rata-rata SBHM DIY 2024. Evaluasi pos gaya hidup/hiburan dan makan di luar jika ingin menghemat anggaran bulanan.",
    ),
}

CLASS_COLOR = {
    "Rendah": "#10b981",
    "Sedang": "#0ea5e9",
    "Tinggi": "#f59e0b",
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


def render_stat(label: str, value: str, accent: str = "#10b981"):
    st.markdown(
        f"""
        <div class="stat-card" style="--accent:{accent};">
            <div class="stat-label">{label}</div>
            <div class="stat-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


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

    cls_res = train_and_evaluate(csv_path)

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
        "cls": cls_res,
    }


MODEL = train_model()
CLS = MODEL["cls"]
svm_acc_txt = f"{CLS['svm_metrics']['accuracy']*100:.2f}%".replace(".", ",")
gnb_acc_txt = f"{CLS['gnb_metrics']['accuracy']*100:.2f}%".replace(".", ",")
km_sil_txt = f"{MODEL['silhouette']:.4f}".replace(".", ",")


# ============================================================
# HALAMAN 1: BERANDA
# ============================================================
if st.session_state.page == "home":
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-badge">SBHM DIY 2024 &middot; K-MEANS + GNB vs LINEAR SVM</div>
            <div class="hero-title">💰 DIY Student Expense Cluster</div>
            <div class="hero-subtitle">Pengelompokan &amp; Prediksi Pengeluaran Bulanan Mahasiswa DIY</div>
            <p class="hero-desc">
                Sistem berbasis <em>Machine Learning</em> untuk mengelompokkan pola pengeluaran bulanan mahasiswa
                (<strong>Relatif Rendah</strong>, <strong>Menengah</strong>, atau <strong>Relatif Tinggi</strong>)
                dengan <strong>K-Means Clustering</strong> dan memprediksi kategori pengeluaran menggunakan
                <strong>Linear SVM</strong> vs <strong>Gaussian Naive Bayes</strong>.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.header("1. Analisis K-Means Clustering (Unsupervised)")
    st.write(
        "Algoritma **K-Means Clustering** (*Unsupervised Learning* dengan inisialisasi **K-Means++** "
        "dan standardisasi *StandardScaler*) membentuk **3 segmen pengeluaran** dari **1.000 data sintetis** "
        "yang rata-rata delapan komponennya dikalibrasi terhadap **SBHM DIY 2024** (Bank Indonesia, Februari 2025)."
    )

    c1, c2 = st.columns(2)
    with c1:
        render_stat("Algoritma", "K-Means (k = 3)", "#10b981")
    with c2:
        render_stat("Jumlah Fitur", "8 Pos Biaya", "#0ea5e9")

    c3, c4 = st.columns(2)
    with c3:
        render_stat("Silhouette Score (k = 3)", km_sil_txt, "#a855f7")
    with c4:
        render_stat("Rata-rata SBHM 2024", fmt_rp(SBHM_MEAN), "#f59e0b")

    st.caption(
        f"Metrik evaluasi aktual pada {MODEL['n_data']} data sintetis "
        f"(Davies-Bouldin Index: {MODEL['db']:.4f}, Inertia: {MODEL['inertia']:.2f}). "
        "Pada uji k = 2 s.d. 8, Silhouette tertinggi tercatat pada k = 2 (0,2475)."
    )

    prof_cols = st.columns(3)
    for i, c in enumerate(range(3)):
        prof = MODEL["profiles"][c]
        label_c, color_c, _ = CLUSTER_INFO[c]
        with prof_cols[i]:
            with st.container(border=True):
                st.markdown(
                    f'<span class="pill" style="background:{color_c};">Cluster {c}</span>',
                    unsafe_allow_html=True,
                )
                st.caption(label_c)
                st.metric("Rata-rata", fmt_rp(prof["mean_total"]))
                st.caption(f"{prof['count']} mahasiswa")

    st.subheader("Visualisasi Sebaran Cluster (1.000 Data)")
    st.scatter_chart(
        pd.DataFrame(MODEL["scatter_rows"]),
        x="Makan & Minum (Ribu Rp)",
        y="Gaya Hidup & Hiburan (Ribu Rp)",
        color="Kelompok",
    )

    st.divider()
    st.header("2. Perbandingan Klasifikasi (Supervised)")
    gm, sm = CLS["gnb_metrics"], CLS["svm_metrics"]
    st.write(
        "Evaluasi menggunakan **3 fitur terbesar** (*Makan & Minum*, *Gaya Hidup & Hiburan*, *Sewa Kos / Kontrakan*) "
        "agar bebas *data leakage*, dengan split *Stratified* **80:20** "
        f"(`Train = {CLS['n_train']}`, `Test = {CLS['n_test']}`)."
    )
    st.dataframe(
        pd.DataFrame({
            "Metrik": ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1-Score"],
            "Linear SVM (OvO)": [
                f"{sm['accuracy']*100:.2f}%",
                f"{sm['macro_precision']:.4f}",
                f"{sm['macro_recall']:.4f}",
                f"{sm['macro_f1']:.4f}",
            ],
            "Gaussian Naive Bayes": [
                f"{gm['accuracy']*100:.2f}%",
                f"{gm['macro_precision']:.4f}",
                f"{gm['macro_recall']:.4f}",
                f"{gm['macro_f1']:.4f}",
            ],
        }),
        hide_index=True,
        use_container_width=True,
    )

    with st.expander("Lihat Confusion Matrix (Data Testing, n = 201)"):
        cm1, cm2 = st.columns(2)
        with cm1:
            st.markdown("**Linear SVM (OvO)**")
            st.dataframe(
                pd.DataFrame(
                    sm["confusion_matrix"],
                    index=[f"Aktual: {l}" for l in CLS_LABELS],
                    columns=[f"Pred: {l}" for l in CLS_LABELS],
                ),
                use_container_width=True,
            )
        with cm2:
            st.markdown("**Gaussian Naive Bayes**")
            st.dataframe(
                pd.DataFrame(
                    gm["confusion_matrix"],
                    index=[f"Aktual: {l}" for l in CLS_LABELS],
                    columns=[f"Pred: {l}" for l in CLS_LABELS],
                ),
                use_container_width=True,
            )

    st.header("Alur Penggunaan")
    with st.container(border=True):
        st.markdown(
            "1. Tekan tombol **Mulai Cek Pengeluaran** di bawah ini.\n"
            "2. Pilih algoritma klasifikasi (**Linear SVM** atau **Gaussian Naive Bayes**).\n"
            "3. Lengkapi **3 bagian formulir** (Informasi Keuangan, Aktivitas Perkuliahan, dan Kebiasaan Sehari-hari).\n"
            "4. Tekan **Prediksi Sekarang** untuk melihat hasil **K-Means Clustering**, prediksi klasifikasi, sisa uang saku, grafik perbandingan 8 komponen, dan posisi Anda di cluster."
        )

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    if st.button("Mulai Cek Pengeluaran", type="primary", use_container_width=True):
        st.session_state.page = "form"
        st.rerun()

    st.divider()
    st.caption(
        "Catatan: Aplikasi ini menggunakan dataset sintetis berbasis statistik agregat SBHM DIY 2024 "
        "untuk keperluan pembelajaran Machine Learning, bukan penilaian finansial resmi."
    )


# ============================================================
# HALAMAN 2: PILIH ALGORITMA + FORMULIR 3 KARTU (A, B, C) & HASIL
# ============================================================
else:
    st.markdown(
        """
        <div class="form-hero">
            <div class="form-hero-title">💰 DIY Student Expense Cluster</div>
            <p class="form-hero-sub">K-Means Clustering + Pilihan Algoritma Klasifikasi (Linear SVM vs Gaussian Naive Bayes)</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("← Kembali ke Beranda"):
        st.session_state.page = "home"
        st.rerun()

    st.divider()

    st.header("📋 Formulir Prediksi")
    st.write("Lengkapi profil keuangan, aktivitas kuliah, dan kebiasaan sehari-hari Anda.")

    # --- PILIH ALGORITMA KLASIFIKASI (DI ATAS BAGIAN A) ---
    opt_svm = f"Linear SVM (Akurasi {svm_acc_txt})"
    opt_gnb = f"Gaussian Naive Bayes (Akurasi {gnb_acc_txt})"

    with st.container(border=True):
        st.subheader("1. Pilih Algoritma Klasifikasi")
        algo_choice = st.radio(
            "Pilih algoritma klasifikasi",
            [opt_svm, opt_gnb],
            horizontal=True,
            label_visibility="collapsed",
        )
        st.caption("Otomatis dijalankan bersama **K-Means Clustering** untuk memetakan posisi cluster.")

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

    st.markdown("<div style='height:6px;'></div>", unsafe_allow_html=True)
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

            # 1) Analisis K-Means Clustering (8 fitur)
            x_raw = [mapped_inputs[c] for c in FITUR_COLS]
            x_scaled = [
                (x_raw[j] - MODEL["means"][j]) / MODEL["stds"][j]
                for j in range(len(FITUR_COLS))
            ]
            pred_cluster = min(
                range(3),
                key=lambda j: sq_euclidean(x_scaled, MODEL["centers"][j]),
            )

            # 2) Prediksi Klasifikasi (3 fitur utama)
            x3 = [
                mapped_inputs["makan_minum_rp"],
                mapped_inputs["lifestyle_rp"],
                mapped_inputs["sewa_tempat_tinggal_rp"],
            ]
            x3_scaled = transform_scaler(x3, CLS["means"], CLS["stds"])
            pred_gnb_lbl = CLS_LABELS[predict_gnb(CLS["gnb_model"], x3_scaled)]
            pred_svm_lbl = CLS_LABELS[predict_svm_ovo(CLS["svm_model"], x3_scaled)]

            if algo_choice == opt_svm:
                cls_name, cls_acc, pred_cls = "Linear SVM", svm_acc_txt, pred_svm_lbl
            else:
                cls_name, cls_acc, pred_cls = "Gaussian Naive Bayes", gnb_acc_txt, pred_gnb_lbl

            total_user = sum(x_raw)
            selisih_sbhm = total_user - SBHM_MEAN
            sisa_uang = float(pemasukan_rp) - total_user
            label_cluster, km_color, saran = CLUSTER_INFO[pred_cluster]
            cls_color = CLASS_COLOR[pred_cls]

            judul_periode = f" ({label_periode.strip()})" if label_periode.strip() else ""
            st.divider()
            st.subheader(f"Hasil Analisis{judul_periode}")

            # 2 Kartu hasil berdampingan dengan aksen warna kiri
            res1, res2 = st.columns(2)
            with res1:
                st.markdown(
                    f"""
                    <div class="result-box" style="--accent:{km_color};">
                        <div class="result-kicker">K-Means Clustering (8 Pos)</div>
                        <div class="result-title">Cluster {pred_cluster} — {label_cluster}</div>
                        <p class="result-sub">Rata-rata Cluster {pred_cluster}: <strong>{fmt_rp(MODEL['profiles'][pred_cluster]['mean_total'])}</strong></p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with res2:
                st.markdown(
                    f"""
                    <div class="result-box" style="--accent:{cls_color};">
                        <div class="result-kicker">Prediksi {cls_name} (Akurasi {cls_acc})</div>
                        <div class="result-title">Kategori: {pred_cls}</div>
                        <p class="result-sub">Pembanding — SVM: <strong>{pred_svm_lbl}</strong> &middot; GNB: <strong>{pred_gnb_lbl}</strong></p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
            m1, m2, m3 = st.columns(3)
            with m1:
                render_stat("Estimasi Total / Bulan", fmt_rp(total_user), "#10b981")
            with m2:
                render_stat("Rata-rata Cluster", fmt_rp(MODEL["profiles"][pred_cluster]["mean_total"]), "#0ea5e9")
            with m3:
                render_stat(
                    "Selisih vs SBHM 2024",
                    f"{'+' if selisih_sbhm >= 0 else '-'}{fmt_rp(abs(selisih_sbhm))}",
                    "#f59e0b" if selisih_sbhm > 0 else "#10b981",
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

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    if st.button("Kembali ke Beranda", use_container_width=True):
        st.session_state.page = "home"
        st.rerun()
