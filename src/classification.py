import csv
import math
import random
from pathlib import Path

CLS_FEATURES = ["makan_minum_rp", "lifestyle_rp", "sewa_tempat_tinggal_rp"]
CLS_LABELS = ["Rendah", "Sedang", "Tinggi"]


def label_from_total(total_rp: float) -> int:
    if total_rp < 2_600_000:
        return 0
    if total_rp <= 3_200_000:
        return 1
    return 2


def load_supervised_data(csv_path: Path):
    rows = []
    with open(csv_path, mode="r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            tot = float(r["total_pengeluaran_rp"])
            x = [float(r[c]) for c in CLS_FEATURES]
            rows.append((x, label_from_total(tot)))
    return rows


def stratified_split(rows, train_ratio=0.8, random_state=42):
    rng = random.Random(random_state)
    by_cls = {0: [], 1: [], 2: []}
    for item in rows:
        by_cls[item[1]].append(item)

    train, test = [], []
    for c in (0, 1, 2):
        arr = by_cls[c][:]
        rng.shuffle(arr)
        cut = int(len(arr) * train_ratio)
        train.extend(arr[:cut])
        test.extend(arr[cut:])
    return train, test


def fit_scaler(X_train):
    n, d = len(X_train), len(X_train[0])
    means = [sum(x[j] for x in X_train) / n for j in range(d)]
    stds = [
        math.sqrt(sum((x[j] - means[j]) ** 2 for x in X_train) / n) or 1.0
        for j in range(d)
    ]
    return means, stds


def transform_scaler(x, means, stds):
    return [(x[j] - means[j]) / stds[j] for j in range(len(means))]


def fit_gnb(X_tr, y_tr):
    d = len(X_tr[0])
    priors, c_mean, c_var = [], [], []
    for c in (0, 1, 2):
        sub = [X_tr[i] for i in range(len(X_tr)) if y_tr[i] == c]
        priors.append(len(sub) / len(X_tr))
        m = [sum(v[j] for v in sub) / len(sub) for j in range(d)]
        v = [
            (sum((row[j] - m[j]) ** 2 for row in sub) / len(sub)) + 1e-6
            for j in range(d)
        ]
        c_mean.append(m)
        c_var.append(v)
    return {"priors": priors, "means": c_mean, "vars": c_var}


def predict_gnb(model, x):
    d = len(x)
    scores = []
    for c in (0, 1, 2):
        lp = math.log(model["priors"][c])
        for j in range(d):
            var = model["vars"][c][j]
            diff = x[j] - model["means"][c][j]
            lp += -0.5 * (math.log(2 * math.pi * var) + (diff * diff) / var)
        scores.append(lp)
    return max(range(3), key=lambda k: scores[k])


def _train_binary_svm(X, y, c_neg, c_pos, C=2.0, lr=0.05, epochs=150):
    d = len(X[0])
    pairs = [
        (xi, -1.0 if yi == c_neg else 1.0)
        for xi, yi in zip(X, y)
        if yi in (c_neg, c_pos)
    ]
    n = len(pairs)
    w = [0.0] * d
    b = 0.0
    for ep in range(epochs):
        eta = lr / (1.0 + 0.015 * ep)
        grad_w = [wj / (C * n) for wj in w]
        grad_b = 0.0
        for xi, t in pairs:
            if t * (sum(w[j] * xi[j] for j in range(d)) + b) < 1.0:
                for j in range(d):
                    grad_w[j] -= t * xi[j] / n
                grad_b -= t / n
        w = [w[j] - eta * grad_w[j] * 10.0 for j in range(d)]
        b -= eta * grad_b * 10.0
    return w, b


def fit_svm_ovo(X_tr, y_tr, C=2.0):
    return {
        (0, 1): _train_binary_svm(X_tr, y_tr, 0, 1, C=C),
        (0, 2): _train_binary_svm(X_tr, y_tr, 0, 2, C=C),
        (1, 2): _train_binary_svm(X_tr, y_tr, 1, 2, C=C),
    }


def predict_svm_ovo(svms, x):
    d = len(x)
    votes = [0, 0, 0]
    margins = [0.0, 0.0, 0.0]
    for (c_neg, c_pos), (w, b) in svms.items():
        s = sum(w[j] * x[j] for j in range(d)) + b
        if s >= 0:
            votes[c_pos] += 1
            margins[c_pos] += s
        else:
            votes[c_neg] += 1
            margins[c_neg] -= s
    return max(range(3), key=lambda k: (votes[k], margins[k]))


def compute_metrics(y_true, y_pred):
    cm = [[0] * 3 for _ in range(3)]
    for t, p in zip(y_true, y_pred):
        cm[t][p] += 1
    acc = sum(cm[i][i] for i in range(3)) / len(y_true)
    per_class = []
    for c in range(3):
        tp = cm[c][c]
        fp = sum(cm[r][c] for r in range(3)) - tp
        fn = sum(cm[c][k] for k in range(3)) - tp
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        per_class.append({"label": CLS_LABELS[c], "precision": prec, "recall": rec, "f1": f1})
    return {
        "accuracy": acc,
        "correct": sum(cm[i][i] for i in range(3)),
        "total": len(y_true),
        "macro_precision": sum(x["precision"] for x in per_class) / 3,
        "macro_recall": sum(x["recall"] for x in per_class) / 3,
        "macro_f1": sum(x["f1"] for x in per_class) / 3,
        "confusion_matrix": cm,
        "per_class": per_class,
    }


def train_and_evaluate(csv_path: Path):
    rows = load_supervised_data(csv_path)
    train, test = stratified_split(rows, train_ratio=0.8, random_state=42)
    means, stds = fit_scaler([x for x, _ in train])

    X_tr = [transform_scaler(x, means, stds) for x, _ in train]
    y_tr = [y for _, y in train]
    X_te = [transform_scaler(x, means, stds) for x, _ in test]
    y_te = [y for _, y in test]

    gnb_model = fit_gnb(X_tr, y_tr)
    svm_model = fit_svm_ovo(X_tr, y_tr)

    gnb_metrics = compute_metrics(y_te, [predict_gnb(gnb_model, x) for x in X_te])
    svm_metrics = compute_metrics(y_te, [predict_svm_ovo(svm_model, x) for x in X_te])

    return {
        "n_train": len(train),
        "n_test": len(test),
        "means": means,
        "stds": stds,
        "gnb_model": gnb_model,
        "svm_model": svm_model,
        "gnb_metrics": gnb_metrics,
        "svm_metrics": svm_metrics,
    }


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    res = train_and_evaluate(base / "dataset" / "dataset_sintetis_pengeluaran_mahasiswa_diy_2024_1000.csv")
    print(f"Split Stratified 80:20 -> Train: {res['n_train']}, Test: {res['n_test']}")
    for title, key in [("Gaussian Naive Bayes", "gnb_metrics"), ("Linear SVM (OvO)", "svm_metrics")]:
        m = res[key]
        print(f"\n=== {title} ===")
        print(f"Accuracy : {m['accuracy']*100:.2f}% ({m['correct']}/{m['total']})")
        print(f"Macro P  : {m['macro_precision']:.4f}")
        print(f"Macro R  : {m['macro_recall']:.4f}")
        print(f"Macro F1 : {m['macro_f1']:.4f}")
        print("Confusion Matrix (baris=Aktual, kolom=Prediksi):", m["confusion_matrix"])
