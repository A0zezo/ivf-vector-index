import numpy as np
import pytest

from ivf import IVFIndex, brute_force, kmeans


def clustered(n=1200, dim=8, n_centers=12, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(scale=6.0, size=(n_centers, dim))
    labels = rng.integers(0, n_centers, size=n)
    return centers[labels] + rng.normal(scale=1.0, size=(n, dim))


def test_kmeans_reduces_inertia():
    X = clustered()
    C, labels, history = kmeans(X, n_clusters=8, n_iter=20, seed=0)
    assert C.shape == (8, X.shape[1])
    assert len(labels) == len(X)
    assert history[-1] < history[0] * 0.5


def test_kmeans_assigns_each_point_to_its_nearest_centroid():
    X = clustered(n=400)
    C, labels, _ = kmeans(X, n_clusters=6, n_iter=15, seed=1)
    d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
    assert (d.argmin(axis=1) == labels).all()


def test_kmeans_rejects_impossible_cluster_counts():
    X = np.zeros((3, 2))
    with pytest.raises(ValueError):
        kmeans(X, n_clusters=0)
    with pytest.raises(ValueError):
        kmeans(X, n_clusters=5)


def test_lists_cover_every_vector_once():
    X = clustered(n=500)
    index = IVFIndex(nlist=10, nprobe=3).fit(X)
    flat = np.concatenate(index.lists_)
    assert len(flat) == len(X)
    assert sorted(flat.tolist()) == list(range(len(X)))
    assert sum(index.list_sizes) == len(X)


def test_nprobe_equal_to_nlist_matches_brute_force():
    X = clustered(n=600)
    queries = X[:20] + 0.01
    index = IVFIndex(nlist=12, nprobe=12).fit(X)
    ids, dists, _ = index.search(queries, k=10)
    exact_ids, exact_d = brute_force(X, queries, k=10)
    for a, b in zip(ids, exact_ids):
        assert np.array_equal(a, b)
    for a, b in zip(dists, exact_d):
        assert np.allclose(a, b)


def test_recall_grows_with_nprobe():
    X = clustered(n=2000, dim=16, n_centers=20, seed=3)
    queries = clustered(n=50, dim=16, n_centers=20, seed=99)
    index = IVFIndex(nlist=32).fit(X)
    exact, _ = brute_force(X, queries, k=10)
    recalls = []
    for nprobe in (1, 2, 4, 8, 16, 32):
        ids, _, stats = index.search(queries, k=10, nprobe=nprobe)
        hits = sum(len(set(a.tolist()) & set(b.tolist())) for a, b in zip(ids, exact))
        recalls.append(hits / (len(queries) * 10))
        assert stats["mean_scanned"] <= len(X)
    assert recalls[-1] == pytest.approx(1.0)
    assert recalls[0] < recalls[-1]
    assert all(b >= a - 1e-12 for a, b in zip(recalls, recalls[1:]))


def test_results_are_sorted_and_unique():
    X = clustered(n=400)
    index = IVFIndex(nlist=8, nprobe=8).fit(X)
    ids, dists, _ = index.search(X[:5], k=7)
    for a, d in zip(ids, dists):
        assert len(a) == 7
        assert len(set(a.tolist())) == 7
        assert (np.diff(d) >= -1e-12).all()


def test_search_before_fit_raises():
    with pytest.raises(RuntimeError):
        IVFIndex().search(np.zeros((1, 4)))


def test_fit_needs_enough_vectors():
    with pytest.raises(ValueError):
        IVFIndex(nlist=10).fit(np.zeros((4, 3)))


def test_bad_params_raise():
    with pytest.raises(ValueError):
        IVFIndex(nlist=0)
    with pytest.raises(ValueError):
        IVFIndex(nprobe=0)


def test_nprobe_is_clamped_to_nlist():
    X = clustered(n=300)
    index = IVFIndex(nlist=5, nprobe=50).fit(X)
    _, _, stats = index.search(X[:3], k=3)
    assert stats["nprobe"] == 5
