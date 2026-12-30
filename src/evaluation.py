"""Modul evaluasi clustering (Pure Python): Silhouette, Davies-Bouldin, Calinski-Harabasz."""

import math


def euclidean(a, b) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def sq_euclidean(a, b) -> float:
    return sum((x - y) ** 2 for x, y in zip(a, b))


def silhouette_score(X, labels) -> float:
    n = len(X)
    clusters = sorted(set(labels))
    dist = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            d = euclidean(X[i], X[j])
            dist[i][j] = d
            dist[j][i] = d

    cluster_indices = {c: [i for i, lbl in enumerate(labels) if lbl == c] for c in clusters}
    total_sil = 0.0
    for i in range(n):
        c_i = labels[i]
        same = cluster_indices[c_i]
        if len(same) <= 1:
            continue
        a_i = sum(dist[i][j] for j in same if j != i) / (len(same) - 1)
        b_i = min(
            sum(dist[i][j] for j in cluster_indices[c_o]) / len(cluster_indices[c_o])
            for c_o in clusters if c_o != c_i
        )
        total_sil += (b_i - a_i) / max(a_i, b_i)
    return total_sil / n


def davies_bouldin_score(X, labels, centers) -> float:
    k = len(centers)
    s = [
        sum(euclidean(X[i], centers[j]) for i, lbl in enumerate(labels) if lbl == j) /
        max(1, sum(1 for lbl in labels if lbl == j))
        for j in range(k)
    ]
    db_sum = 0.0
    for i in range(k):
        max_r = 0.0
        for j in range(k):
            if i == j:
                continue
            d_ij = euclidean(centers[i], centers[j])
            if d_ij > 0:
                max_r = max(max_r, (s[i] + s[j]) / d_ij)
        db_sum += max_r
    return db_sum / k


def calinski_harabasz_score(X, labels, centers) -> float:
    n, k, d = len(X), len(centers), len(X[0])
    overall_mean = [sum(X[i][col] for i in range(n)) / n for col in range(d)]
    bcss, wcss = 0.0, 0.0
    for j in range(k):
        members = [X[i] for i, lbl in enumerate(labels) if lbl == j]
        if members:
            bcss += len(members) * sq_euclidean(centers[j], overall_mean)
            wcss += sum(sq_euclidean(p, centers[j]) for p in members)
    return (bcss / (k - 1)) / (wcss / (n - k))