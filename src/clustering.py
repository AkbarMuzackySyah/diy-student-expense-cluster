"""Modul algoritma K-Means Clustering dengan K-Means++ (Pure Python)."""

import math
import random


def sq_euclidean(a, b) -> float:
    return sum((x - y) ** 2 for x, y in zip(a, b))


def _kmeans_pp_init(X, k: int, rng: random.Random):
    n = len(X)
    centers = [X[rng.randrange(n)][:]]
    for _ in range(1, k):
        dists_sq = [min(sq_euclidean(p, c) for c in centers) for p in X]
        total = sum(dists_sq)
        if total == 0:
            centers.append(X[rng.randrange(n)][:])
            continue
        r = rng.random() * total
        cum = 0.0
        chosen = X[-1]
        for p, d_sq in zip(X, dists_sq):
            cum += d_sq
            if cum >= r:
                chosen = p
                break
        centers.append(chosen[:])
    return centers


def fit_kmeans(X, k: int, random_state: int = 42, n_init: int = 8, max_iter: int = 100):
    rng = random.Random(random_state)
    d = len(X[0])
    best_inertia = math.inf
    best_labels, best_centers = None, None

    for _ in range(n_init):
        centers = _kmeans_pp_init(X, k, rng)
        labels = [0] * len(X)

        for _ in range(max_iter):
            new_labels = []
            for p in X:
                best_j = min(range(k), key=lambda j: sq_euclidean(p, centers[j]))
                new_labels.append(best_j)

            new_centers = []
            for j in range(k):
                members = [X[i] for i, lbl in enumerate(new_labels) if lbl == j]
                if members:
                    m = len(members)
                    new_centers.append([sum(p[col] for p in members) / m for col in range(d)])
                else:
                    new_centers.append(centers[j][:])

            max_shift = max(sq_euclidean(new_centers[j], centers[j]) for j in range(k))
            centers, labels = new_centers, new_labels
            if max_shift < 1e-10:
                break

        inertia = sum(sq_euclidean(X[i], centers[labels[i]]) for i in range(len(X)))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels[:]
            best_centers = [c[:] for c in centers]

    return best_labels, best_centers, best_inertia