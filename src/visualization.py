"""Modul pembuatan grafik SVG murni (tanpa matplotlib)."""

import math
from pathlib import Path
from preprocessing import FITUR_COLS, LABEL_KOMPONEN

COLORS = ["#10B981", "#3B82F6", "#EF4444"]


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _mat_vec(M, v):
    return [_dot(row, v) for row in M]


def _normalize(v):
    norm = math.sqrt(_dot(v, v))
    return [x / norm for x in v] if norm > 0 else v


def _power_iteration(M, iters=120):
    v = _normalize([1.0 / (i + 1.0) for i in range(len(M))])
    for _ in range(iters):
        v = _normalize(_mat_vec(M, v))
    return _dot(v, _mat_vec(M, v)), v


def pca_2d(X):
    n, d = len(X), len(X[0])
    means = [sum(X[i][j] for i in range(n)) / n for j in range(d)]
    Xc = [[X[i][j] - means[j] for j in range(d)] for i in range(n)]
    cov = [[sum(Xc[k][i] * Xc[k][j] for k in range(n)) / (n - 1) for j in range(d)] for i in range(d)]
    total_var = sum(cov[i][i] for i in range(d))
    e1, v1 = _power_iteration(cov)
    cov2 = [[cov[i][j] - e1 * v1[i] * v1[j] for j in range(d)] for i in range(d)]
    e2, v2 = _power_iteration(cov2)
    proj = [[_dot(row, v1), _dot(row, v2)] for row in Xc]
    return proj, v1, v2, (100.0 * e1 / total_var, 100.0 * e2 / total_var)


def _svg_header(w, h, title=""):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'style="font-family: Arial, sans-serif; background:#ffffff;">\n<title>{title}</title>\n'
    )


def _save_elbow_svg(k_range, inertias, sil_scores, best_k, path: Path):
    parts = [_svg_header(960, 400, "Elbow dan Silhouette Score")]
    panels = [
        (70, 420, inertias, "Metode Elbow (Inertia / WCSS)", "#2563EB", "Inertia", False),
        (530, 880, sil_scores, "Evaluasi Silhouette Score", "#10B981", "Silhouette", True),
    ]
    top, bottom = 70, 325
    for x0, x1, vals, title, color, ylabel, mark_best in panels:
        ymin, ymax = min(vals), max(vals)
        pad = (ymax - ymin) * 0.14 if ymax > ymin else 1.0
        ymin -= pad; ymax += pad
        parts.append(f'<text x="{(x0+x1)/2:.1f}" y="38" text-anchor="middle" font-size="15" font-weight="bold" fill="#111827">{title}</text>')
        for g in range(5):
            f = g / 4
            yv = ymin + f * (ymax - ymin)
            yp = bottom - f * (bottom - top)
            parts.append(f'<line x1="{x0}" y1="{yp:.1f}" x2="{x1}" y2="{yp:.1f}" stroke="#E5E7EB"/>')
            lbl = f"{yv:.0f}" if ylabel == "Inertia" else f"{yv:.3f}"
            parts.append(f'<text x="{x0-8}" y="{yp+4:.1f}" text-anchor="end" font-size="11" fill="#4B5563">{lbl}</text>')
        parts.append(f'<line x1="{x0}" y1="{top}" x2="{x0}" y2="{bottom}" stroke="#374151" stroke-width="1.3"/>')
        parts.append(f'<line x1="{x0}" y1="{bottom}" x2="{x1}" y2="{bottom}" stroke="#374151" stroke-width="1.3"/>')
        pts = []
        for idx, (k, v) in enumerate(zip(k_range, vals)):
            px = x0 + (idx / (len(k_range) - 1)) * (x1 - x0)
            py = bottom - ((v - ymin) / (ymax - ymin)) * (bottom - top)
            pts.append((k, v, px, py))
            parts.append(f'<text x="{px:.1f}" y="{bottom+20}" text-anchor="middle" font-size="11">{k}</text>')
            if k == 3:
                parts.append(f'<line x1="{px:.1f}" y1="{top}" x2="{px:.1f}" y2="{bottom}" stroke="#EF4444" stroke-dasharray="5,4"/>')
            if mark_best and k == best_k:
                parts.append(f'<line x1="{px:.1f}" y1="{top}" x2="{px:.1f}" y2="{bottom}" stroke="#F59E0B" stroke-dasharray="5,4"/>')
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{" ".join(f"{px:.1f},{py:.1f}" for _, _, px, py in pts)}"/>')
        for k, v, px, py in pts:
            parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="{color}"/>')
            txt = f"{v:.0f}" if ylabel == "Inertia" else f"{v:.3f}"
            parts.append(f'<text x="{px:.1f}" y="{py-9:.1f}" text-anchor="middle" font-size="9.5">{txt}</text>')
        parts.append(f'<text x="{(x0+x1)/2:.1f}" y="{bottom+44}" text-anchor="middle" font-size="12">Jumlah Cluster (k)</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def _save_cluster_pca_svg(rows, X_scaled, means, stds, path: Path):
    proj, v1, v2, var_pct = pca_2d(X_scaled)
    x0, x1, y0, y1 = 75, 815, 65, 470
    xs, ys = [p[0] for p in proj], [p[1] for p in proj]
    xmin, xmax = min(xs) - (max(xs) - min(xs)) * 0.06, max(xs) + (max(xs) - min(xs)) * 0.06
    ymin, ymax = min(ys) - (max(ys) - min(ys)) * 0.08, max(ys) + (max(ys) - min(ys)) * 0.08
    mx = lambda v: x0 + (v - xmin) / (xmax - xmin) * (x1 - x0)
    my = lambda v: y1 - (v - ymin) / (ymax - ymin) * (y1 - y0)

    parts = [_svg_header(860, 560, "Visualisasi Cluster PCA 2D")]
    parts.append('<text x="445" y="34" text-anchor="middle" font-size="16" font-weight="bold">Visualisasi Cluster Pengeluaran Mahasiswa DIY (PCA 2D, k = 3)</text>')
    parts.append(f'<rect x="{x0}" y="{y0}" width="{x1-x0}" height="{y1-y0}" fill="#FAFAFA" stroke="#D1D5DB"/>')
    for r, (px, py) in zip(rows, proj):
        parts.append(f'<circle cx="{mx(px):.1f}" cy="{my(py):.1f}" r="3.4" fill="{COLORS[r["cluster"]]}" fill-opacity="0.68"/>')
    for c in range(3):
        members = [r for r in rows if r["cluster"] == c]
        m_tot = sum(r["total_pengeluaran_rp"] for r in members) / len(members)
        c_orig = [sum(r[col] for r in members) / len(members) for col in FITUR_COLS]
        c_sc = [(c_orig[j] - means[j]) / stds[j] for j in range(len(FITUR_COLS))]
        cx, cy = mx(_dot(c_sc, v1)), my(_dot(c_sc, v2))
        parts.append(f'<path d="M {cx-8:.1f},{cy-8:.1f} L {cx+8:.1f},{cy+8:.1f} M {cx+8:.1f},{cy-8:.1f} L {cx-8:.1f},{cy+8:.1f}" stroke="#111827" stroke-width="3.2"/>')
        parts.append(f'<circle cx="{x0 + 10 + c*255:.1f}" cy="532" r="5" fill="{COLORS[c]}"/>')
        parts.append(f'<text x="{x0 + 21 + c*255:.1f}" y="536" font-size="11.5">Cluster {c} (n={len(members)}, Rp{m_tot:,.0f})</text>')
    parts.append(f'<text x="{(x0+x1)/2:.1f}" y="502" text-anchor="middle" font-size="12">PC1 ({var_pct[0]:.1f}% variansi)</text>')
    parts.append(f'<text x="26" y="{(y0+y1)/2:.1f}" text-anchor="middle" font-size="12" transform="rotate(-90 26 {(y0+y1)/2:.1f})">PC2 ({var_pct[1]:.1f}% variansi)</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def _save_profile_svg(rows, path: Path):
    x0, x1, y0, y1 = 80, 920, 68, 390
    comp_means, max_val = {}, 0.0
    for col in FITUR_COLS:
        vals = [sum(r[col] / 1000.0 for r in rows if r["cluster"] == c) / sum(1 for r in rows if r["cluster"] == c) for c in range(3)]
        comp_means[col] = vals
        max_val = max(max_val, max(vals))
    ymax = max_val * 1.12
    parts = [_svg_header(960, 480, "Profil 8 Komponen per Cluster")]
    parts.append('<text x="480" y="34" text-anchor="middle" font-size="16" font-weight="bold">Profil Rata-Rata 8 Komponen Pengeluaran per Cluster (k = 3)</text>')
    for g in range(6):
        f = g / 5
        py = y1 - f * (y1 - y0)
        parts.append(f'<line x1="{x0}" y1="{py:.1f}" x2="{x1}" y2="{py:.1f}" stroke="#E5E7EB"/>')
        parts.append(f'<text x="{x0-8}" y="{py+4:.1f}" text-anchor="end" font-size="11">{f*ymax:,.0f}</text>')
    gw = (x1 - x0) / len(FITUR_COLS)
    bw = gw * 0.24
    for idx, col in enumerate(FITUR_COLS):
        gx = x0 + idx * gw + gw * 0.14
        for c in range(3):
            bh = (comp_means[col][c] / ymax) * (y1 - y0)
            parts.append(f'<rect x="{gx + c*(bw+2):.1f}" y="{y1-bh:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{COLORS[c]}"/>')
        parts.append(f'<text x="{x0 + (idx+0.5)*gw:.1f}" y="{y1+20}" text-anchor="middle" font-size="10.5">{LABEL_KOMPONEN[col]}</text>')
    parts.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" stroke="#374151" stroke-width="1.3"/>')
    parts.append(f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" stroke="#374151" stroke-width="1.3"/>')
    for c in range(3):
        lx = 330 + c * 120
        parts.append(f'<rect x="{lx}" y="440" width="12" height="12" fill="{COLORS[c]}"/><text x="{lx+18}" y="451" font-size="12">Cluster {c}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def _quantile(sv, q):
    pos = q * (len(sv) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sv) - 1)
    return sv[lo] + (pos - lo) * (sv[hi] - sv[lo])


def _save_boxplot_svg(rows, path: Path):
    x0, x1, y0, y1 = 80, 710, 65, 365
    all_t = [r["total_pengeluaran_rp"] / 1_000_000.0 for r in rows]
    ymin, ymax = min(all_t) * 0.9, max(all_t) * 1.05
    my = lambda v: y1 - (v - ymin) / (ymax - ymin) * (y1 - y0)
    parts = [_svg_header(760, 440, "Boxplot Total Pengeluaran per Cluster")]
    parts.append('<text x="395" y="34" text-anchor="middle" font-size="15" font-weight="bold">Sebaran Total Pengeluaran Bulanan per Cluster (k = 3)</text>')
    ref_y = my(2.966514)
    parts.append(f'<line x1="{x0}" y1="{ref_y:.1f}" x2="{x1}" y2="{ref_y:.1f}" stroke="#111827" stroke-dasharray="6,4" stroke-width="1.4"/>')
    parts.append(f'<text x="{x1-6}" y="{ref_y-6:.1f}" text-anchor="end" font-size="10.5">Rata-rata SBHM 2024 (Rp2,97 jt)</text>')
    slot = (x1 - x0) / 3
    for c in range(3):
        vals = sorted(r["total_pengeluaran_rp"] / 1_000_000.0 for r in rows if r["cluster"] == c)
        q1, med, q3 = _quantile(vals, 0.25), _quantile(vals, 0.5), _quantile(vals, 0.75)
        iqr = q3 - q1
        lo = min(v for v in vals if v >= q1 - 1.5 * iqr)
        hi = max(v for v in vals if v <= q3 + 1.5 * iqr)
        cx, bw = x0 + (c + 0.5) * slot, 74
        parts.append(f'<line x1="{cx:.1f}" y1="{my(lo):.1f}" x2="{cx:.1f}" y2="{my(hi):.1f}" stroke="#374151" stroke-width="1.5"/>')
        parts.append(f'<rect x="{cx-bw/2:.1f}" y="{my(q3):.1f}" width="{bw}" height="{my(q1)-my(q3):.1f}" fill="{COLORS[c]}" fill-opacity="0.75" stroke="#1F2937"/>')
        parts.append(f'<line x1="{cx-bw/2:.1f}" y1="{my(med):.1f}" x2="{cx+bw/2:.1f}" y2="{my(med):.1f}" stroke="#111827" stroke-width="2.4"/>')
        parts.append(f'<text x="{cx:.1f}" y="{y1+22}" text-anchor="middle" font-size="12">Cluster {c} (n={len(vals)})</text>')
    parts.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" stroke="#374151" stroke-width="1.3"/>')
    parts.append(f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" stroke="#374151" stroke-width="1.3"/>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def save_visualizations(rows, X_scaled, means, stds, k_range, inertias, sil_scores, best_k, output_dir: Path):
    grafik_dir = output_dir / "grafik"
    grafik_dir.mkdir(parents=True, exist_ok=True)
    _save_elbow_svg(k_range, inertias, sil_scores, best_k, output_dir / "elbow_method.svg")
    _save_cluster_pca_svg(rows, X_scaled, means, stds, output_dir / "cluster_visualization.svg")
    _save_profile_svg(rows, grafik_dir / "profil_komponen_cluster.svg")
    _save_boxplot_svg(rows, grafik_dir / "boxplot_total_cluster.svg")