import time

import numpy as np

from ivf import IVFIndex, brute_force, kmeans

rng = np.random.default_rng(0)
n, dim, n_centers = 20000, 32, 40
centers = rng.normal(scale=8.0, size=(n_centers, dim))
labels = rng.integers(0, n_centers, size=n)
X = centers[labels] + rng.normal(scale=1.0, size=(n, dim))
Q = centers[rng.integers(0, n_centers, size=50)] + rng.normal(scale=1.0, size=(50, dim))
print(f"data: {n} vectors, dim {dim}, {n_centers} gaussian clusters; {len(Q)} queries, k=10")

t0 = time.perf_counter()
C, lab, history = kmeans(X, n_clusters=64, n_iter=20, seed=0)
kmeans_s = time.perf_counter() - t0
print(f"k-means: 64 lists in {kmeans_s:.2f}s, inertia {history[0]:,.0f} -> {history[-1]:,.0f} "
      f"over {len(history)} iterations")

index = IVFIndex(nlist=64).fit(X)
sizes = np.array(index.list_sizes)
print(f"inverted lists: min {sizes.min()}, mean {sizes.mean():.0f}, max {sizes.max()} vectors")

t0 = time.perf_counter()
exact, _ = brute_force(X, Q, k=10)
bf_ms = (time.perf_counter() - t0) / len(Q) * 1000

print(f"\nbrute force: {n} distance evals per query, {bf_ms:.2f} ms/query")
print(f"\n{'nprobe':>7} {'lists':>6} {'scanned':>9} {'recall@10':>10} {'ms/query':>9} {'evals saved':>12}")
for nprobe in (1, 2, 4, 8, 16, 32, 64):
    before = index.distance_evals_
    t0 = time.perf_counter()
    ids, dists, stats = index.search(Q, k=10, nprobe=nprobe)
    ms = (time.perf_counter() - t0) / len(Q) * 1000
    hits = sum(len(set(a.tolist()) & set(b.tolist())) for a, b in zip(ids, exact))
    recall = hits / (len(Q) * 10)
    evals = (index.distance_evals_ - before) / len(Q)
    print(f"{nprobe:>7} {nprobe:>6} {stats['mean_scanned']:>9.0f} {recall:>10.3f} "
          f"{ms:>9.2f} {1 - evals / n:>11.1%}")

ids, dists, _ = index.search(Q[:1], k=3, nprobe=8)
print(f"\nfirst query, 3 nearest (id, sq distance): "
      f"{[(int(i), round(float(d), 2)) for i, d in zip(ids[0], dists[0])]}")
