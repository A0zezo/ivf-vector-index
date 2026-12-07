"""A FAISS-style IVF (inverted file) index in NumPy.

fit() runs k-means to get `nlist` coarse centroids and puts every vector in
the list of its nearest centroid. search() scans only the lists of the
`nprobe` nearest centroids, so it evaluates far fewer distances than a full
scan while usually keeping most of the true neighbours.
"""
from __future__ import annotations

import numpy as np


def _sq_dists(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Squared euclidean distances, (n, k), via the expansion trick to avoid an n*k*d tensor."""
    d = (X * X).sum(1)[:, None] + (C * C).sum(1)[None, :] - 2.0 * X @ C.T
    return np.clip(d, 0.0, None)


def kmeans(X, n_clusters: int = 32, n_iter: int = 25, seed: int = 0):
    """k-means with k-means++ seeding. Returns (centroids, labels, inertia_history)."""
    X = np.asarray(X, dtype=float)
    n = len(X)
    if n_clusters < 1:
        raise ValueError("n_clusters must be >= 1")
    if n_clusters > n:
        raise ValueError(f"cannot build {n_clusters} clusters from {n} points")
    rng = np.random.default_rng(seed)

    centers = [X[rng.integers(n)]]
    for _ in range(1, n_clusters):
        d2 = _sq_dists(X, np.asarray(centers)).min(axis=1)
        total = d2.sum()
        probs = np.full(n, 1.0 / n) if total <= 0 else d2 / total
        centers.append(X[rng.choice(n, p=probs)])
    C = np.asarray(centers, dtype=float)

    history = []
    for _ in range(n_iter):
        d2 = _sq_dists(X, C)
        labels = d2.argmin(axis=1)
        history.append(float(d2[np.arange(n), labels].sum()))
        newC = C.copy()
        for j in range(n_clusters):
            members = X[labels == j]
            if len(members):
                newC[j] = members.mean(axis=0)
        if np.allclose(newC, C):
            C = newC
            break
        C = newC
    labels = _sq_dists(X, C).argmin(axis=1)
    return C, labels, history


def brute_force(X, queries, k: int = 10):
    """Exact top-k by full scan. Returns (ids, sq_dists)."""
    X = np.asarray(X, dtype=float)
    out_ids = np.empty((len(queries), k), dtype=int)
    out_d = np.empty((len(queries), k), dtype=float)
    for i, q in enumerate(np.asarray(queries, dtype=float)):
        d = _sq_dists(X, q[None, :])[:, 0]
        order = np.argsort(d, kind="stable")[:k]
        out_ids[i] = order
        out_d[i] = d[order]
    return out_ids, out_d


class IVFIndex:
    def __init__(self, nlist: int = 32, nprobe: int = 4, n_iter: int = 25, seed: int = 0):
        if nlist < 1:
            raise ValueError("nlist must be >= 1")
        if nprobe < 1:
            raise ValueError("nprobe must be >= 1")
        self.nlist = nlist
        self.nprobe = nprobe
        self.n_iter = n_iter
        self.seed = seed
        self.centroids_ = None
        self.lists_: list[np.ndarray] = []
        self.vectors_: np.ndarray | None = None
        self.inertia_: list[float] = []
        self.distance_evals_ = 0

    # ---------- build ----------
    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if len(X) < self.nlist:
            raise ValueError(f"need at least nlist={self.nlist} vectors, got {len(X)}")
        self.vectors_ = X
        self.centroids_, labels, self.inertia_ = kmeans(X, self.nlist, self.n_iter, self.seed)
        self.lists_ = [np.where(labels == j)[0] for j in range(self.nlist)]
        return self

    @property
    def list_sizes(self) -> list[int]:
        return [len(ids) for ids in self.lists_]

    # ---------- query ----------
    def search(self, queries, k: int = 10, nprobe: int | None = None):
        """Returns (ids, sq_dists, stats). stats has the mean vectors scanned per query."""
        if self.vectors_ is None:
            raise RuntimeError("call fit before search")
        nprobe = min(self.nprobe if nprobe is None else nprobe, self.nlist)
        queries = np.atleast_2d(np.asarray(queries, dtype=float))
        out_ids, out_d = [], []
        scanned = 0
        for q in queries:
            probe = np.argsort(_sq_dists(q[None, :], self.centroids_)[0], kind="stable")[:nprobe]
            cand = np.concatenate([self.lists_[j] for j in probe]) if len(probe) else np.array([], dtype=int)
            if len(cand) == 0:
                out_ids.append(np.array([], dtype=int))
                out_d.append(np.array([], dtype=float))
                continue
            d = _sq_dists(self.vectors_[cand], q[None, :])[:, 0]
            self.distance_evals_ += len(cand)
            scanned += len(cand)
            order = np.argsort(d, kind="stable")[:k]
            out_ids.append(cand[order])
            out_d.append(d[order])
        stats = {
            "nprobe": nprobe,
            "mean_scanned": scanned / max(len(queries), 1),
            "distance_evals": self.distance_evals_,
        }
        return out_ids, out_d, stats
