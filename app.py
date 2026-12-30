"""
Aplikasi Web Streamlit: Peta Biaya Mahasiswa DIY
Dual Method:
  1. Unsupervised Learning — K-Means Clustering (8 pos biaya SBHM DIY 2024)
  2. Supervised Learning   — Gaussian Naive Bayes vs Linear SVM OvO (3 pos utama, split 80:20)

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
    page_title="Peta Biaya Mahasiswa DIY",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Tema visual: Emerald/Teal Accent + Deep Slate Card + sembunyikan +/- & hint Enter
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

    .hero-box {
        background: linear-gradient(135deg, #064e3b 0%, #0f172a 65%, #111827 100%);
        border: 1px solid rgba(16, 185, 129, 0.35);
        border-radius: 16px;
        padding: 26px 30px;
        margin-bottom: 20px;
    }
    .hero-tag {
        display: inline-block;
        background: rgba(16, 185, 129, 0.18);
        color: #6ee7b7;
        border: 1px solid rgba(16, 185, 129, 0.4);
        border-radius: 999px;
        padding: 4px 12px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        margin-bottom: 10px;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        color: #f8fafc;
        margin: 0 0 6px 0;
        line-height: 1.2;
    }
    .hero-sub {
        color: #cbd5e1;
        font-size: 0.98rem;
        margin: 0;
    }
    .kpi-card {
        background: rgba(15, 23, 42, 0.75);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-top: 3px solid #10b981;
        border-radius: 12px;
        padding: 14px 16px;
        margin-bottom: 12px;
    }
    .kpi-label {
        color: #94a3b8;
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }
    .kpi-value {
        color: #f8fafc;
        font-size: 1.45rem;
        font-weight: 700;
        margin-top: 4px;
    }
    .cluster-pill {
        display: inline-block;
        padding: 6px 14px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.88rem;
        color: #f8fafc;
        margin-bottom: 8px;
    }
    div.stButton > button[kind="primary"] {
        background-color: #10b981 !important;
        border-color: #10b981 !important;
        color: #022c22 !important;
        font-weight: 700 !important;
        border-radius: 10px !important;
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: #059669 !important;
        border-color: #059669 !important;
        color: #ecfdf5 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

SBHM_MEAN = 2_966_514

CLUSTER_INFO = {
    0: (
        "Pengeluaran Relatif Rendah",
        "#059669",
        "Pola belanja Anda berada di bawah rata-rata SBHM DIY 2024. Pertahankan alokasi hemat dan sisihkan selisihnya untuk tabungan atau dana darurat.",
    ),
    1: (
        "Pengeluaran Menengah",
        "#0284c7",
        "Pola belanja Anda sejalan dengan rata-rata mahasiswa DIY (SBHM 2024: Rp2.966.514/bulan). Pantau pos terbesar seperti makan dan gaya hidup agar tetap terkendali.",
    ),
    2: (
        "Pengeluaran Relatif Tinggi",
        "#d97706",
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


def render_kpi(label: str, value: str):
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def train_all_models():
    csv_path = ROOT_DIR / "dataset" / "dataset_sintetis_pengeluaran_mahasiswa_diy_2024_1000.csv"
    rows, _, _ = load_and_clean(csv_path)
    X_scaled, means, stds = scale_features(rows)

    labels, centers, inertia = fit_kmeans(X_scaled, k=3, random_state=42, n_init=8)
    sil = silhouette_score(X_scaled, labels)
    db = davies_bouldin_score(X_scaled, labels, centers)

    for r, lbl in zip(rows, labels):
        r["cluster"] = lbl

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


MODEL = train_all_models()
CLS = MODEL["cls"]
# SIDEBAR NAVIGASI ============================================================
with st.sidebar:
    st.markdown("### 📊 Peta Biaya DIY")
    st.caption("Dual Method ML · Acuan SBHM 2024")
    menu = st.radio(
        "Navigasi",
        [
            "Cek Cluster Saya",
            "Klasifikasi (GNB vs SVM)",
            "Ringkasan Model",
            "Tentang Data",
        ],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption(
        f"**Dataset:** {MODEL['n_data']} data sintetis\n\n"
        f"**Unsupervised:** K-Means (`k = 3`)\n\n"
        f"**Supervised:** Naive Bayes & SVM\n\n"
        f"**Acuan:** {fmt_rp(SBHM_MEAN)}/bln"
    )
    st.caption("Catatan: Proyek pembelajaran Machine Learning berbasis statistik agregat SBHM DIY 2024.")
# HERO HEADER + KPI STRIP
st.markdown(
    """
    <div class="hero-box">
        <div class="hero-tag">DUAL METHOD ML · K-MEANS &amp; GNB vs LINEAR SVM</div>
        <div class="hero-title">Peta Pola Pengeluaran Mahasiswa DIY</div>
        <p class="hero-sub">
            Analisis pengeluaran bulanan mahasiswa Yogyakarta menggunakan dua pendekatan Machine Learning:
            <strong>Unsupervised (K-Means Clustering)</strong> dan <strong>Supervised (Gaussian Naive Bayes vs Linear SVM)</strong>.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi("K-Means Silhouette", f"{MODEL['silhouette']:.4f}".replace(".", ","))
with k2:
    render_kpi("Akurasi Naive Bayes", f"{CLS['gnb_metrics']['accuracy']*100:.2f}%".replace(".", ","))
with k3:
    render_kpi("Akurasi Linear SVM", f"{CLS['svm_metrics']['accuracy']*100:.2f}%".replace(".", ","))
with k4:
    render_kpi("Acuan SBHM 2024", fmt_rp(SBHM_MEAN))
# MENU 1: CEK CLUSTER SAYA (FORM 3 KARTU A/B/C + HASIL TAB) ============================================================
if menu == "Cek Cluster Saya":
    st.subheader("Lengkapi Profil Pengeluaran Bulanan")
    col_a, col_b = st.columns(2)

    with col_a:
        with st.container(border=True):
            st.markdown("#### A. Informasi Keuangan")
            pemasukan_rp = st.number_input(
                "Pemasukan bulanan (Rp)",
                min_value=0,
                max_value=50_000_000,
                value=None,
                step=1,
                placeholder="Contoh: 2000000",
                help="Uang saku dan sumber pemasukan lain.",
            )
            biaya_tinggal_rp = st.number_input(
                "Biaya tempat tinggal (Rp)",
                min_value=0,
                max_value=20_000_000,
                value=None,
                step=1,
                placeholder="0 jika tidak ada",
                help="Kos / kontrakan / asrama per bulan.",
            )
            status_tinggal = st.selectbox(
                "Status tempat tinggal",
                ["Kos", "Kontrakan", "Asrama", "Bersama Orang Tua / Wali"],
                index=None,
                placeholder="Pilih status tempat tinggal...",
            )
            label_periode = st.text_input(
                "Label periode (opsional)",
                value="",
                placeholder="Contoh: Desember 2026",
            )

    with col_b:
        with st.container(border=True):
            st.markdown("#### B. Aktivitas Perkuliahan")
            hari_kampus = st.number_input(
                "Hari ke kampus per minggu",
                min_value=0,
                max_value=7,
                value=None,
                step=1,
                placeholder="0 sampai 7",
                help="Masukkan angka 0 sampai 7.",
            )
            transport_utama = st.selectbox(
                "Transportasi utama",
                ["Motor Pribadi", "Mobil Pribadi", "Transportasi Umum / Ojol", "Jalan Kaki / Sepeda"],
                index=None,
                placeholder="Pilih transportasi utama...",
            )
            makan_harian_rp = st.number_input(
                "Makan harian (Rp)",
                min_value=0,
                max_value=2_000_000,
                value=None,
                step=1,
                placeholder="Contoh: 30000",
                help="Otomatis dikalikan 30 hari.",
            )
            transport_bulanan_rp = st.number_input(
                "Transportasi bulanan (Rp)",
                min_value=0,
                max_value=20_000_000,
                value=None,
                step=1,
                placeholder="Contoh: 150000",
            )

    with st.container(border=True):
        st.markdown("#### C. Kebiasaan Sehari-hari")
        c1, c2, c3 = st.columns(3)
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
        hiburan_opsi = c3.selectbox(
            "Pengeluaran hiburan",
            list(HIBURAN_MAP.keys()),
            index=None,
            placeholder="Pilih kategori hiburan...",
        )
        d1, d2, d3 = st.columns(3)
        internet_rp = d1.number_input(
            "Internet / paket data (Rp)",
            min_value=0,
            max_value=20_000_000,
            value=None,
            step=1,
            placeholder="0 jika tidak ada",
        )
        tambahan_rp = d2.number_input(
            "Pengeluaran tambahan (Rp)",
            min_value=0,
            max_value=20_000_000,
            value=None,
            step=1,
            placeholder="0 jika tidak ada",
        )
        kesehatan_rp = d3.number_input(
            "Kesehatan / obat (Rp)",
            min_value=0,
            max_value=20_000_000,
            value=None,
            step=1,
            placeholder="0 jika tidak ada",
        )

    submitted = st.button("Analisis Pola Pengeluaran", type="primary", use_container_width=True)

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

            # Prediksi juga dengan model Supervised (3 fitur utama)
            x3 = [
                mapped_inputs["makan_minum_rp"],
                mapped_inputs["lifestyle_rp"],
                mapped_inputs["sewa_tempat_tinggal_rp"],
            ]
            x3_scaled = transform_scaler(x3, CLS["means"], CLS["stds"])
            pred_gnb_lbl = CLS_LABELS[predict_gnb(CLS["gnb_model"], x3_scaled)]
            pred_svm_lbl = CLS_LABELS[predict_svm_ovo(CLS["svm_model"], x3_scaled)]

            total_user = sum(x_raw)
            selisih_sbhm = total_user - SBHM_MEAN
            sisa_uang = float(pemasukan_rp) - total_user
            label_cluster, badge_color, saran = CLUSTER_INFO[pred_cluster]

            judul_periode = f" — {label_periode.strip()}" if label_periode.strip() else ""
            st.markdown(
                f'<span class="cluster-pill" style="background:{badge_color};">'
                f'K-Means: Cluster {pred_cluster} · {label_cluster}{judul_periode}</span>',
                unsafe_allow_html=True,
            )

            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Estimasi Total / Bulan", fmt_rp(total_user))
            r2.metric("Selisih vs SBHM 2024", f"{'+' if selisih_sbhm >= 0 else '-'}{fmt_rp(abs(selisih_sbhm))}")
            r3.metric("Klasifikasi Naive Bayes", pred_gnb_lbl)
            r4.metric("Klasifikasi Linear SVM", pred_svm_lbl)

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

            tab1, tab2 = st.tabs(["Posisi Anda di Cluster", "Perbandingan 8 Komponen"])
            with tab1:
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

            with tab2:
                chart_df = pd.DataFrame({
                    "Pengeluaran Anda": [round(mapped_inputs[c] / 1000) for c in FITUR_COLS],
                    f"Rata-rata Cluster {pred_cluster}": [
                        round(MODEL["profiles"][pred_cluster]["means"][c] / 1000)
                        for c in FITUR_COLS
                    ],
                }, index=[LABEL_KOMPONEN[c] for c in FITUR_COLS])
                st.bar_chart(chart_df, stack=False)

                tabel_df = pd.DataFrame({
                    "Komponen": [LABEL_KOMPONEN[c] for c in FITUR_COLS],
                    "Pengeluaran Anda": [fmt_rp(mapped_inputs[c]) for c in FITUR_COLS],
                    f"Rata-rata Cluster {pred_cluster}": [
                        fmt_rp(MODEL["profiles"][pred_cluster]["means"][c]) for c in FITUR_COLS
                    ],
                })
                st.dataframe(tabel_df, hide_index=True, use_container_width=True)
# MENU 2: KLASIFIKASI (GAUSSIAN NAIVE BAYES vs LINEAR SVM) ============================================================
elif menu == "Klasifikasi (GNB vs SVM)":
    st.subheader("Supervised Learning: Gaussian Naive Bayes vs Linear SVM (OvO)")
    st.write(
        "Pengujian klasifikasi menggunakan **3 fitur pengeluaran terbesar** "
        "(*Makan & Minum*, *Gaya Hidup & Hiburan*, *Sewa Kos / Kontrakan*) untuk menghindari *data leakage* "
        "terhadap label kategori **`Rendah` (<Rp2,6 jt)**, **`Sedang` (Rp2,6–3,2 jt)**, dan **`Tinggi` (>Rp3,2 jt)**. "
        f"Pembagian data: **Stratified Train/Test 80:20** (`Train = {CLS['n_train']}`, `Test = {CLS['n_test']}`)."
    )

    gm = CLS["gnb_metrics"]
    sm = CLS["svm_metrics"]

    comp_df = pd.DataFrame({
        "Metrik": ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1-Score"],
        "Gaussian Naive Bayes": [
            f"{gm['accuracy']*100:.2f}%",
            f"{gm['macro_precision']:.4f}",
            f"{gm['macro_recall']:.4f}",
            f"{gm['macro_f1']:.4f}",
        ],
        "Linear SVM (OvO)": [
            f"{sm['accuracy']*100:.2f}%",
            f"{sm['macro_precision']:.4f}",
            f"{sm['macro_recall']:.4f}",
            f"{sm['macro_f1']:.4f}",
        ],
    })
    st.dataframe(comp_df, hide_index=True, use_container_width=True)

    chart_comp = pd.DataFrame({
        "Gaussian Naive Bayes": [gm["accuracy"], gm["macro_precision"], gm["macro_recall"], gm["macro_f1"]],
        "Linear SVM (OvO)": [sm["accuracy"], sm["macro_precision"], sm["macro_recall"], sm["macro_f1"]],
    }, index=["Accuracy", "Macro Precision", "Macro Recall", "Macro F1"])
    st.bar_chart(chart_comp, stack=False)

    st.subheader("Confusion Matrix (Data Testing, n = 201)")
    cm_col1, cm_col2 = st.columns(2)
    with cm_col1:
        st.markdown("**Gaussian Naive Bayes**")
        st.dataframe(
            pd.DataFrame(
                gm["confusion_matrix"],
                index=[f"Aktual: {l}" for l in CLS_LABELS],
                columns=[f"Pred: {l}" for l in CLS_LABELS],
            ),
            use_container_width=True,
        )
    with cm_col2:
        st.markdown("**Linear SVM (One-vs-One)**")
        st.dataframe(
            pd.DataFrame(
                sm["confusion_matrix"],
                index=[f"Aktual: {l}" for l in CLS_LABELS],
                columns=[f"Pred: {l}" for l in CLS_LABELS],
            ),
            use_container_width=True,
        )

    st.success(
        "**Kesimpulan Evaluasi:** Linear SVM (OvO) unggul pada seluruh metrik "
        f"(**Accuracy {sm['accuracy']*100:.2f}%**, **Macro F1 {sm['macro_f1']:.4f}**) "
        f"dibanding Gaussian Naive Bayes (**Accuracy {gm['accuracy']*100:.2f}%**, **Macro F1 {gm['macro_f1']:.4f}**), "
        "dan **0 kesalahan ekstrem** antara kelas Rendah dan Tinggi."
    )
# MENU 3: RINGKASAN MODEL K-MEANS ============================================================
elif menu == "Ringkasan Model":
    st.subheader("Profil 3 Cluster K-Means (k = 3)")
    cols_prof = st.columns(3)
    for idx, c in enumerate(range(3)):
        label_c, color_c, _ = CLUSTER_INFO[c]
        prof = MODEL["profiles"][c]
        with cols_prof[idx]:
            with st.container(border=True):
                st.markdown(
                    f'<span class="cluster-pill" style="background:{color_c};">Cluster {c}</span>',
                    unsafe_allow_html=True,
                )
                st.markdown(f"**{label_c}**")
                st.metric("Rata-rata Total", fmt_rp(prof["mean_total"]))
                st.caption(f"Jumlah data: **{prof['count']} mahasiswa**")

    st.subheader("Visualisasi Sebaran Cluster (1.000 Data)")
    st.scatter_chart(
        pd.DataFrame(MODEL["scatter_rows"]),
        x="Makan & Minum (Ribu Rp)",
        y="Gaya Hidup & Hiburan (Ribu Rp)",
        color="Kelompok",
    )

    st.subheader("Evaluasi Internal K-Means")
    e1, e2, e3 = st.columns(3)
    e1.metric("Silhouette Score (k=3)", f"{MODEL['silhouette']:.4f}".replace(".", ","))
    e2.metric("Davies-Bouldin Index", f"{MODEL['db']:.4f}".replace(".", ","))
    e3.metric("Inertia", f"{MODEL['inertia']:.2f}".replace(".", ","))
    st.caption(
        "Pada pengujian k = 2 s.d. 8, Silhouette tertinggi tercatat pada k = 2 (0,2475). "
        "k = 3 dipilih agar profil mudah diinterpretasikan sebagai segmen Rendah, Menengah, dan Tinggi."
    )
# MENU 4: TENTANG DATA ============================================================
else:
    st.subheader("Sumber & Kalibrasi Dataset (SBHM DIY 2024)")
    st.write(
        "Dataset berisi **1.000 baris data sintetis** yang disimulasikan dengan distribusi *log-normal* "
        "(`seed=42`) dan dikalibrasi terhadap rata-rata agregat **Survei Biaya Hidup Mahasiswa (SBHM) DIY 2024** "
        "dari *Laporan Perekonomian Provinsi DIY (Bank Indonesia, Februari 2025, hlm. 26)*."
    )
    sbhm_rows = pd.DataFrame({
        "Komponen": [LABEL_KOMPONEN[c] for c in FITUR_COLS],
        "Rata-rata SBHM 2024": [
            fmt_rp(v)
            for v in [780_431, 685_824, 655_369, 241_406, 190_002, 161_263, 160_410, 91_809]
        ],
    })
    st.dataframe(sbhm_rows, hide_index=True, use_container_width=True)
    st.info(
        "Catatan metodologis:\n"
        "- Pada **K-Means (Unsupervised)**, seluruh 1.000 data dipakai tanpa *train/test split* karena tidak ada label target.\n"
        "- Pada **Gaussian Naive Bayes vs Linear SVM (Supervised)**, data dibagi *Stratified* 80:20 (`799 train / 201 test`) "
        "dan memakai 3 fitur utama agar bebas *data leakage*."
    )
