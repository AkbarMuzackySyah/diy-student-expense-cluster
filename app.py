"""
Aplikasi Web Streamlit: Peta Pengeluaran Mahasiswa DIY
- Pengelompokan (Unsupervised) : K-Means Clustering (8 pos biaya)
- Prediksi (Supervised)        : Linear SVM (OvO) vs Gaussian Naive Bayes (3 pos utama)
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
    page_title="Peta Pengeluaran Mahasiswa DIY",
    page_icon="📊",
    layout="wide",
)

# Minimal CSS: hanya sembunyikan tombol +/- dan teks "Press Enter to apply"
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

SBHM_MEAN = 2_966_514

CLUSTER_INFO = {
    0: (
        "Relatif Rendah",
        "Pengeluaran di bawah rata-rata SBHM DIY 2024. Pertahankan pola hemat.",
    ),
    1: (
        "Menengah",
        "Pengeluaran sejalan dengan rata-rata SBHM DIY 2024 (Rp2.966.514/bulan).",
    ),
    2: (
        "Relatif Tinggi",
        "Pengeluaran di atas rata-rata SBHM DIY 2024. Cek pos hiburan dan makan di luar.",
    ),
}

HIBURAN_MAP = {
    "Hemat (±Rp300.000/bln)": 300_000,
    "Sedang (±Rp685.000/bln)": 685_000,
    "Sering (±Rp1.050.000/bln)": 1_050_000,
    "Sangat Sering (±Rp1.500.000/bln)": 1_500_000,
}

BELANJA_MAP = {
    "Hemat (±Rp75.000/bln)": 75_000,
    "Sedang (±Rp160.000/bln)": 160_000,
    "Sering (±Rp300.000/bln)": 300_000,
    "Sangat Sering (±Rp500.000/bln)": 500_000,
}


def fmt_rp(angka: float) -> str:
    return f"Rp{angka:,.0f}".replace(",", ".")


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

svm_acc_txt = f"{CLS['svm_metrics']['accuracy']*100:.2f}%".replace(".", ",")
gnb_acc_txt = f"{CLS['gnb_metrics']['accuracy']*100:.2f}%".replace(".", ",")
km_sil_txt = f"{MODEL['silhouette']:.4f}".replace(".", ",")


# ============================================================
# SIDEBAR & JUDUL
# ============================================================
with st.sidebar:
    st.title("📊 Peta Biaya DIY")
    menu = st.radio(
        "Menu",
        ["Cek Pengeluaran", "Evaluasi Model", "Tentang Data"],
        label_visibility="collapsed",
    )
    st.caption(
        f"Data: {MODEL['n_data']} baris sintetis  \n"
        f"Acuan SBHM 2024: {fmt_rp(SBHM_MEAN)}/bln"
    )

st.title("Peta Pengeluaran Mahasiswa DIY")
st.caption("K-Means Clustering (pengelompokan 8 pos biaya) + pilihan prediksi Linear SVM vs Gaussian Naive Bayes.")

k1, k2, k3 = st.columns(3)
k1.metric("Linear SVM (OvO)", svm_acc_txt)
k2.metric("Gaussian Naive Bayes", gnb_acc_txt)
k3.metric("K-Means Silhouette (k=3)", km_sil_txt)
st.divider()


# ============================================================
# MENU 1: CEK PENGELUARAN
# ============================================================
if menu == "Cek Pengeluaran":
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

    st.subheader("2. Isi Pengeluaran Bulanan")
    col_l, col_r = st.columns(2)

    with col_l:
        pemasukan_rp = st.number_input("Pemasukan bulanan (Rp) *", 0, 50_000_000, value=None, step=1, placeholder="Contoh: 2500000")
        biaya_tinggal_rp = st.number_input("Sewa kos / tempat tinggal (Rp) *", 0, 20_000_000, value=None, step=1, placeholder="0 jika gratis")
        makan_harian_rp = st.number_input("Makan harian (Rp) *", 0, 2_000_000, value=None, step=1, placeholder="Otomatis × 30 hari")
        transport_bulanan_rp = st.number_input("Transportasi bulanan (Rp) *", 0, 20_000_000, value=None, step=1, placeholder="Contoh: 150000")

    with col_r:
        internet_rp = st.number_input("Pulsa & internet (Rp) *", 0, 20_000_000, value=None, step=1, placeholder="Contoh: 100000")
        hiburan_opsi = st.selectbox("Gaya hidup & hiburan *", list(HIBURAN_MAP.keys()), index=None, placeholder="Pilih kategori...")
        belanja_opsi = st.selectbox("Belanja barang *", list(BELANJA_MAP.keys()), index=None, placeholder="Pilih kategori...")
        kesehatan_rp = st.number_input("Kesehatan / obat (Rp)", 0, 20_000_000, value=None, step=1, placeholder="Opsional (0 jika tidak ada)")
        tambahan_rp = st.number_input("Lainnya (Rp)", 0, 20_000_000, value=None, step=1, placeholder="Opsional (0 jika tidak ada)")

    if st.button("Analisis", type="primary", use_container_width=True):
        wajib = {
            "Pemasukan": pemasukan_rp,
            "Sewa kos": biaya_tinggal_rp,
            "Makan harian": makan_harian_rp,
            "Transportasi": transport_bulanan_rp,
            "Pulsa & internet": internet_rp,
            "Gaya hidup & hiburan": hiburan_opsi,
            "Belanja barang": belanja_opsi,
        }
        kosong = [k for k, v in wajib.items() if v is None]

        if kosong:
            st.warning("Lengkapi kolom wajib: **" + ", ".join(kosong) + "**.")
        else:
            mapped = {
                "makan_minum_rp": float(makan_harian_rp) * 30.0,
                "lifestyle_rp": float(HIBURAN_MAP[hiburan_opsi]),
                "sewa_tempat_tinggal_rp": float(biaya_tinggal_rp),
                "lainnya_rp": float(tambahan_rp or 0),
                "transportasi_rp": float(transport_bulanan_rp),
                "shopping_goods_rp": float(BELANJA_MAP[belanja_opsi]),
                "komunikasi_rp": float(internet_rp),
                "kesehatan_rp": float(kesehatan_rp or 0),
            }

            # K-Means (8 fitur)
            x_raw = [mapped[c] for c in FITUR_COLS]
            x_scaled = [(x_raw[j] - MODEL["means"][j]) / MODEL["stds"][j] for j in range(len(FITUR_COLS))]
            pred_cluster = min(range(3), key=lambda j: sq_euclidean(x_scaled, MODEL["centers"][j]))

            # Klasifikasi (3 fitur utama)
            x3 = [mapped["makan_minum_rp"], mapped["lifestyle_rp"], mapped["sewa_tempat_tinggal_rp"]]
            x3_scaled = transform_scaler(x3, CLS["means"], CLS["stds"])
            pred_gnb_lbl = CLS_LABELS[predict_gnb(CLS["gnb_model"], x3_scaled)]
            pred_svm_lbl = CLS_LABELS[predict_svm_ovo(CLS["svm_model"], x3_scaled)]

            if algo_choice == opt_svm:
                cls_name, pred_cls = "Linear SVM", pred_svm_lbl
            else:
                cls_name, pred_cls = "Gaussian Naive Bayes", pred_gnb_lbl

            total_user = sum(x_raw)
            selisih = total_user - SBHM_MEAN
            sisa = float(pemasukan_rp) - total_user
            lbl_c, saran_c = CLUSTER_INFO[pred_cluster]

            st.subheader("3. Hasil Analisis")
            r1, r2 = st.columns(2)
            with r1:
                with st.container(border=True):
                    st.caption("K-Means Clustering (Pengelompokan)")
                    st.markdown(f"### Cluster {pred_cluster} — {lbl_c}")
                    st.write(saran_c)
            with r2:
                with st.container(border=True):
                    st.caption(f"Prediksi {cls_name}")
                    st.markdown(f"### Kategori: {pred_cls}")
                    st.write(f"Pembanding — Linear SVM: **{pred_svm_lbl}** | Naive Bayes: **{pred_gnb_lbl}**")

            m1, m2, m3 = st.columns(3)
            m1.metric("Total Pengeluaran / Bulan", fmt_rp(total_user))
            m2.metric("Selisih vs SBHM 2024", f"{'+' if selisih >= 0 else '-'}{fmt_rp(abs(selisih))}")
            m3.metric("Sisa / Defisit", f"{'+' if sisa >= 0 else '-'}{fmt_rp(abs(sisa))}")

            if sisa >= 0:
                st.success(f"Surplus sekitar **{fmt_rp(sisa)}/bulan**.")
            else:
                st.error(f"Defisit sekitar **{fmt_rp(abs(sisa))}/bulan**.")

            tab1, tab2 = st.tabs(["Posisi di Cluster", "Perbandingan 8 Pos"])
            with tab1:
                pts = MODEL["scatter_rows"] + [{
                    "Makan & Minum (Ribu Rp)": round(mapped["makan_minum_rp"] / 1000, 1),
                    "Gaya Hidup & Hiburan (Ribu Rp)": round(mapped["lifestyle_rp"] / 1000, 1),
                    "Kelompok": "Posisi Anda",
                }]
                st.scatter_chart(
                    pd.DataFrame(pts),
                    x="Makan & Minum (Ribu Rp)",
                    y="Gaya Hidup & Hiburan (Ribu Rp)",
                    color="Kelompok",
                )
            with tab2:
                df_bar = pd.DataFrame({
                    "Anda": [round(mapped[c] / 1000) for c in FITUR_COLS],
                    f"Cluster {pred_cluster}": [round(MODEL["profiles"][pred_cluster]["means"][c] / 1000) for c in FITUR_COLS],
                }, index=[LABEL_KOMPONEN[c] for c in FITUR_COLS])
                st.bar_chart(df_bar, stack=False)

                df_tbl = pd.DataFrame({
                    "Komponen": [LABEL_KOMPONEN[c] for c in FITUR_COLS],
                    "Pengeluaran Anda": [fmt_rp(mapped[c]) for c in FITUR_COLS],
                    f"Rata-rata Cluster {pred_cluster}": [fmt_rp(MODEL["profiles"][pred_cluster]["means"][c]) for c in FITUR_COLS],
                })
                st.dataframe(df_tbl, hide_index=True, use_container_width=True)


# ============================================================
# MENU 2: EVALUASI MODEL
# ============================================================
elif menu == "Evaluasi Model":
    gm, sm = CLS["gnb_metrics"], CLS["svm_metrics"]

    st.subheader("Supervised: Linear SVM (OvO) vs Gaussian Naive Bayes")
    st.write(
        "Menggunakan 3 fitur terbesar (*Makan & Minum*, *Gaya Hidup*, *Sewa*) "
        f"dengan split *Stratified* 80:20 (`Train = {CLS['n_train']}`, `Test = {CLS['n_test']}`)."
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

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Confusion Matrix — Linear SVM**")
        st.dataframe(
            pd.DataFrame(
                sm["confusion_matrix"],
                index=[f"Aktual: {l}" for l in CLS_LABELS],
                columns=[f"Pred: {l}" for l in CLS_LABELS],
            ),
            use_container_width=True,
        )
    with c2:
        st.markdown("**Confusion Matrix — Gaussian Naive Bayes**")
        st.dataframe(
            pd.DataFrame(
                gm["confusion_matrix"],
                index=[f"Aktual: {l}" for l in CLS_LABELS],
                columns=[f"Pred: {l}" for l in CLS_LABELS],
            ),
            use_container_width=True,
        )

    st.divider()
    st.subheader("Unsupervised: K-Means Clustering (k = 3)")
    e1, e2, e3 = st.columns(3)
    e1.metric("Silhouette Score", km_sil_txt)
    e2.metric("Davies-Bouldin Index", f"{MODEL['db']:.4f}".replace(".", ","))
    e3.metric("Inertia", f"{MODEL['inertia']:.2f}".replace(".", ","))

    cols = st.columns(3)
    for i, c in enumerate(range(3)):
        prof = MODEL["profiles"][c]
        with cols[i]:
            with st.container(border=True):
                st.markdown(f"**Cluster {c} — {CLUSTER_INFO[c][0]}**")
                st.metric("Rata-rata Total", fmt_rp(prof["mean_total"]))
                st.caption(f"{prof['count']} mahasiswa")


# ============================================================
# MENU 3: TENTANG DATA
# ============================================================
else:
    st.subheader("Dataset & Acuan SBHM DIY 2024")
    st.write(
        "Dataset berisi **1.000 baris data sintetis** (*log-normal*, `seed=42`) "
        "yang dikalibrasi terhadap rata-rata **Survei Biaya Hidup Mahasiswa (SBHM) DIY 2024** "
        "(Laporan Perekonomian Provinsi DIY, Bank Indonesia, Februari 2025, hlm. 26)."
    )
    st.dataframe(
        pd.DataFrame({
            "Komponen": [LABEL_KOMPONEN[c] for c in FITUR_COLS],
            "Rata-rata SBHM 2024": [
                fmt_rp(v)
                for v in [780_431, 685_824, 655_369, 241_406, 190_002, 161_263, 160_410, 91_809]
            ],
        }),
        hide_index=True,
        use_container_width=True,
    )
