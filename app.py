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
    page_icon="📊",
    layout="centered",
)

# CSS minimal & natural (aman untuk dark mode maupun light mode)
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

    .block-container {
        padding-top: 2.2rem !important;
        padding-bottom: 3rem !important;
        max-width: 800px;
    }

    /* Tipografi judul halaman lebih rapi */
    h1 {
        letter-spacing: -0.02em;
        margin-bottom: 0.25rem !important;
    }
    h2 {
        letter-spacing: -0.015em;
        font-size: 1.38rem !important;
        margin-top: 0.6rem !important;
    }
    h3 {
        font-size: 1.12rem !important;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.5rem !important;
    }

    /* Container kartu yang halus & adaptif tema */
    [data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: 12px !important;
        border-color: rgba(128, 128, 128, 0.24) !important;
    }

    /* Label cluster sederhana (muted) */
    .tag {
        display: inline-block;
        font-size: 0.78rem;
        font-weight: 600;
        padding: 2px 10px;
        border-radius: 999px;
        margin-bottom: 4px;
    }
    .tag-low  { background: rgba(16, 185, 129, 0.14); color: #10b981; }
    .tag-mid  { background: rgba(59, 130, 246, 0.14); color: #3b82f6; }
    .tag-high { background: rgba(245, 158, 11, 0.16); color: #d97706; }

    /* Radio button horizontal lebih lega */
    div[data-testid="stRadio"] > div[role="radiogroup"] {
        gap: 14px;
        padding-top: 4px;
        padding-bottom: 2px;
    }

    /* Tombol utama tenang & rapi */
    div.stButton > button[kind="primary"] {
        border-radius: 10px !important;
        font-weight: 600 !important;
        padding: 0.58rem 1.1rem !important;
    }
    div.stButton > button[kind="secondary"] {
        border-radius: 10px !important;
    }

    /* Aksen tipis kiri untuk kotak hasil */
    .res-wrap {
        border: 1px solid rgba(128, 128, 128, 0.24);
        border-left-width: 4px;
        border-radius: 12px;
        padding: 15px 17px;
        height: 100%;
    }
    .res-label {
        font-size: 0.78rem;
        opacity: 0.72;
        margin-bottom: 4px;
    }
    .res-value {
        font-size: 1.2rem;
        font-weight: 700;
        line-height: 1.3;
        margin-bottom: 4px;
    }
    .res-note {
        font-size: 0.85rem;
        opacity: 0.8;
        margin: 0;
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
        "tag-low",
        "#10b981",
        "Pola belanja Anda berada di bawah rata-rata SBHM DIY 2024. Pertahankan alokasi hemat dan sisihkan selisihnya untuk tabungan atau dana darurat.",
    ),
    1: (
        "Pengeluaran Menengah",
        "tag-mid",
        "#3b82f6",
        "Pola belanja Anda sejalan dengan rata-rata mahasiswa DIY (SBHM 2024: Rp2.966.514/bulan). Pantau pos terbesar seperti makan dan gaya hidup agar tetap terkendali.",
    ),
    2: (
        "Pengeluaran Relatif Tinggi",
        "tag-high",
        "#d97706",
        "Pola belanja Anda berada jauh di atas rata-rata SBHM DIY 2024. Evaluasi pos gaya hidup/hiburan dan makan di luar jika ingin menghemat anggaran bulanan.",
    ),
}

CLASS_COLOR = {
    "Rendah": "#10b981",
    "Sedang": "#3b82f6",
    "Tinggi": "#d97706",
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
    st.title("DIY Student Expense Cluster")
    st.caption("Pengelompokan & Prediksi Pengeluaran Bulanan Mahasiswa DIY · Acuan SBHM 2024")
    st.write(
        "Aplikasi *Machine Learning* untuk mengelompokkan pola pengeluaran bulanan mahasiswa "
        "(**Relatif Rendah**, **Menengah**, atau **Relatif Tinggi**) dengan **K-Means Clustering** "
        "dan memprediksi kategori pengeluaran menggunakan **Linear SVM** vs **Gaussian Naive Bayes**."
    )
    st.divider()

    st.header("1. Analisis K-Means Clustering (Unsupervised)")
    st.write(
        "Algoritma **K-Means Clustering** (*K-Means++* dan standardisasi *StandardScaler*) membentuk "
        "**3 segmen pengeluaran** dari **1.000 data sintetis** yang rata-rata delapan komponennya "
        "dikalibrasi terhadap **SBHM DIY 2024** (Bank Indonesia, Februari 2025)."
    )

    c1, c2 = st.columns(2)
    c1.metric("Algoritma", "K-Means (k = 3)")
    c2.metric("Jumlah Fitur", "8 Pos Biaya")

    c3, c4 = st.columns(2)
    c3.metric("Silhouette Score (k = 3)", km_sil_txt)
    c4.metric("Rata-rata SBHM 2024", fmt_rp(SBHM_MEAN))

    st.caption(
        f"Evaluasi pada {MODEL['n_data']} data sintetis · Davies-Bouldin Index: {MODEL['db']:.4f} · "
        f"Inertia: {MODEL['inertia']:.2f}. Pada uji k = 2 s.d. 8, Silhouette tertinggi di k = 2 (0,2475)."
    )

    prof_cols = st.columns(3)
    for i, c in enumerate(range(3)):
        prof = MODEL["profiles"][c]
        label_c, tag_cls, _, _ = CLUSTER_INFO[c]
        with prof_cols[i]:
            with st.container(border=True):
                st.markdown(f'<span class="tag {tag_cls}">Cluster {c}</span>', unsafe_allow_html=True)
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
        "Pengujian memakai **3 fitur terbesar** (*Makan & Minum*, *Gaya Hidup & Hiburan*, *Sewa Kos / Kontrakan*) "
        "agar bebas *data leakage*, dengan pembagian *Stratified* **80:20** "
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

    st.divider()
    st.header("Alur Penggunaan")
    st.markdown(
        "1. Tekan tombol **Mulai Cek Pengeluaran** di bawah ini.\n"
        "2. Pilih algoritma klasifikasi (**Linear SVM** atau **Gaussian Naive Bayes**).\n"
        "3. Lengkapi **3 bagian formulir** (Informasi Keuangan, Aktivitas Perkuliahan, dan Kebiasaan Sehari-hari).\n"
        "4. Tekan **Prediksi Sekarang** untuk melihat hasil **K-Means Clustering**, prediksi klasifikasi, sisa uang saku, grafik perbandingan 8 komponen, dan posisi Anda di cluster."
    )

    st.markdown("<div style='height:6px;'></div>", unsafe_allow_html=True)
    if st.button("Mulai Cek Pengeluaran", type="primary", use_container_width=True):
        st.session_state.page = "form"
        st.rerun()

    st.caption(
        "Catatan: Dataset sintetis berbasis statistik agregat SBHM DIY 2024 untuk keperluan "
        "pembelajaran Machine Learning, bukan penilaian finansial resmi."
    )


# ============================================================
# HALAMAN 2: PILIH ALGORITMA + FORMULIR 3 KARTU (A, B, C) & HASIL
# ============================================================
else:
    st.title("DIY Student Expense Cluster")
    st.caption("K-Means Clustering + Pilihan Algoritma Klasifikasi (Linear SVM vs Gaussian Naive Bayes)")

    if st.button("← Kembali ke Beranda"):
        st.session_state.page = "home"
        st.rerun()

    st.divider()

    st.header("Formulir Prediksi")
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

    st.markdown("<div style='height:4px;'></div>", unsafe_allow_html=True)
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
            label_cluster, _, km_color, saran = CLUSTER_INFO[pred_cluster]
            cls_color = CLASS_COLOR[pred_cls]

            judul_periode = f" ({label_periode.strip()})" if label_periode.strip() else ""
            st.divider()
            st.subheader(f"Hasil Analisis{judul_periode}")

            res1, res2 = st.columns(2)
            with res1:
                st.markdown(
                    f"""
                    <div class="res-wrap" style="border-left-color:{km_color};">
                        <div class="res-label">K-Means Clustering (8 Pos Biaya)</div>
                        <div class="res-value">Cluster {pred_cluster} — {label_cluster}</div>
                        <p class="res-note">Rata-rata Cluster {pred_cluster}: {fmt_rp(MODEL['profiles'][pred_cluster]['mean_total'])}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with res2:
                st.markdown(
                    f"""
                    <div class="res-wrap" style="border-left-color:{cls_color};">
                        <div class="res-label">Prediksi {cls_name} (Akurasi {cls_acc})</div>
                        <div class="res-value">Kategori: {pred_cls}</div>
                        <p class="res-note">Pembanding — SVM: {pred_svm_lbl} · GNB: {pred_gnb_lbl}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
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

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    if st.button("Kembali ke Beranda", use_container_width=True):
        st.session_state.page = "home"
        st.rerun()
