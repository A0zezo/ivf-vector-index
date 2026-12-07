# ivf-vector-index

A FAISS-style IVF (inverted file) index in NumPy: k-means builds `nlist` coarse centroids, every vector goes into the list of its nearest centroid, and a query scans only the `nprobe` nearest lists. Squared euclidean distance throughout.

## What is here

- `ivf/index.py` - `kmeans` with k-means++ seeding and an inertia history, `IVFIndex` (`fit`, `search`, `list_sizes`, a distance-evaluation counter), and `brute_force` as the exact reference.
- `tests/test_ivf.py` - k-means lowers inertia and assigns points to their nearest centroid, the lists partition the data exactly, `nprobe == nlist` reproduces brute force id-for-id, recall rises with `nprobe`, results are sorted and unique, parameter and state validation.
- `demo.py` - 20k vectors in 32 dimensions, a `nprobe` sweep with recall, distance evaluations and wall time.

## Run it

```
pip install numpy pytest
python3 -m pytest -q
python3 demo.py
```

## Real output (`python3 demo.py`, this machine)

```
data: 20000 vectors, dim 32, 40 gaussian clusters; 50 queries, k=10
k-means: 64 lists in 1.40s, inertia 1,263,916 -> 629,754 over 20 iterations
inverted lists: min 96, mean 312, max 552 vectors

brute force: 20000 distance evals per query, 3.30 ms/query

 nprobe  lists   scanned  recall@10  ms/query  evals saved
      1      1       417      0.854      0.10       97.9%
      2      2       769      0.956      0.14       96.2%
      4      4      1500      1.000      0.26       92.5%
      8      8      2747      1.000      0.47       86.3%
     16     16      5257      1.000      0.99       73.7%
     32     32     10190      1.000      2.09       49.1%
     64     64     20000      1.000      4.91        0.0%

first query, 3 nearest (id, sq distance): [(11546, 29.69), (11466, 29.8), (13259, 30.19)]
```

Tests: `11 passed in 0.15s`

## What the numbers say

- `nprobe=1` already gives recall@10 of 0.854 while evaluating 417 distances instead of 20,000 (97.9% fewer). `nprobe=2` reaches 0.956, and from `nprobe=4` the result is exact on this data.
- Wall time follows: 0.26 ms per query at `nprobe=4` against 3.30 ms for the full scan, about 13x faster.
- At `nprobe=64` (every list) the index is *slower* than brute force, 4.91 ms against 3.30 ms, even though it evaluates the same 20,000 distances. The Python loop over lists plus the centroid distance computation costs more than one vectorised matrix product. The saving only pays off while `nprobe` stays small.
- Recall hitting 1.000 at `nprobe=4` is flattered by the setup: queries are drawn from the same Gaussian clusters as the data, so they land inside a single list. Out-of-distribution queries need a larger `nprobe`; that is the trade-off the sweep exists to measure.
- List sizes are uneven (96 to 552, mean 312) because the 40 data clusters do not line up with the 64 coarse centroids. A production index rebalances, or picks `nlist` from the data.

## Limits

- No product quantisation, so memory is the full float vectors; real IVF-PQ compresses each vector to a few bytes and that is where the memory win comes from.
- Single-threaded k-means, no rebalancing, no deletion or update of vectors after `fit`.
- Squared euclidean only; cosine or inner-product search needs normalised vectors and a different score.
- One index build, one data set. The recall numbers describe this generator, not a general guarantee.
