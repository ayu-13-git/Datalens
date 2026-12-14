"""Cluster segmentation helpers (Wave 7).

Pure numpy / pandas - no streamlit, no sklearn. K-means with k-means++
initialization (deterministic via a seed), an elbow / knee detector to
suggest a value of k, and a per-cluster profiler. Importable both from
the ``datalens`` package and as a standalone module next to ``app.py``.

All public functions return plain dicts so they can be unit-tested
without a Streamlit context. ``kmeans`` operates on whatever array it is
given (no internal standardization); callers standardize first if they
need scale-invariant clustering and back-transform centers themselves, or
use the high-level ``cluster_dataframe`` helper which does that for them.
"""

import numpy as np
import pandas as pd

__all__ = [
    "kmeans",
    "elbow_inertia",
    "suggest_k",
    "profile_clusters",
    "standardize_matrix",
    "cluster_dataframe",
]


def _sq_dist(points, centers):
    """Squared euclidean distances, shape (n_points, k_centers)."""
    return ((points[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)


def _kpp_init(points, k, rng):
    """k-means++ seeding: spread initial centers, then pick by distance."""
    n = points.shape[0]
    idx = [int(rng.integers(n))]
    for _ in range(1, k):
        d2 = _sq_dist(points, points[idx]).min(axis=1)
        total = float(d2.sum())
        if total <= 0:
            idx.append(int(rng.integers(n)))
        else:
            idx.append(int(rng.choice(n, p=d2 / total)))
    return points[idx].copy()


def kmeans(points, k, max_iter=100, seed=0):
    """K-means clustering on a 2D array (n samples x d features).

    Operates in the space of the given array - standardize first if your
    columns have very different scales. Returns a dict with ``labels``
    (int array, length n), ``centers`` (k x d, in the input space),
    ``inertia`` (sum of squared distances to the assigned center),
    ``n_iter``, ``k``. On bad input returns ``{"error": <msg>}``.
    """
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2:
        return {"error": "points must be a 2D array."}
    n = pts.shape[0]
    if n < 1:
        return {"error": "Need at least one row."}
    if k < 1:
        return {"error": "k must be >= 1."}
    if k > n:
        return {"error": f"k ({k}) exceeds number of rows ({n})."}
    if max_iter < 1:
        return {"error": "max_iter must be >= 1."}

    rng = np.random.default_rng(seed)
    centers = _kpp_init(pts, k, rng)
    labels = np.full(n, -1, dtype=int)

    for it in range(max_iter):
        dists = _sq_dist(pts, centers)            # (n, k)
        new_labels = dists.argmin(axis=1)
        new_centers = centers.copy()
        for c in range(k):
            mask = new_labels == c
            if mask.any():
                new_centers[c] = pts[mask].mean(axis=0)
            else:
                # empty cluster: re-seed to the farthest point
                far = int(np.argmax(dists.min(axis=1)))
                new_centers[c] = pts[far]
                new_labels[far] = c
        if np.array_equal(new_labels, labels):
            labels = new_labels
            centers = new_centers
            break
        labels = new_labels
        centers = new_centers

    inertia = float(np.sum((pts - centers[labels]) ** 2))
    return {
        "labels": labels,
        "centers": centers,
        "inertia": inertia,
        "n_iter": it + 1,
        "k": int(k),
    }


def standardize_matrix(points):
    """Center to mean 0 and scale to unit population std (per column).

    Returns ``(standardized, mean, std)`` so callers can back-transform
    cluster centers to the original space. Zero-variance columns are left
    at 0 (std is set to 1 to avoid division by zero).
    """
    pts = np.asarray(points, dtype=float)
    mu = pts.mean(axis=0)
    sd = pts.std(axis=0, ddof=0)
    sd = np.where(sd == 0, 1.0, sd)
    return (pts - mu) / sd, mu, sd


def elbow_inertia(points, k_max=10, seed=0):
    """Inertia for k = 1 .. min(k_max, n). Returns list of ``(k, inertia)``."""
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2:
        return []
    upper = min(k_max, pts.shape[0])
    out = []
    for k in range(1, upper + 1):
        r = kmeans(pts, k, seed=seed)
        if "error" not in r:
            out.append((k, r["inertia"]))
    return out


def suggest_k(points, k_max=10, seed=0):
    """Knee detection on the inertia curve.

    Picks the k whose point on the inertia curve is farthest (perpendicular
    distance) from the straight line joining the first and last points -
    the classic "elbow". Returns a dict with ``curve`` (list of
    ``(k, inertia)``) and ``suggested`` (int). Falls back to 2 when the
    curve is too short to detect a knee.
    """
    curve = elbow_inertia(points, k_max=k_max, seed=seed)
    if len(curve) < 3:
        suggested = curve[0][0] if curve else 2
        return {"curve": curve, "suggested": int(suggested)}

    ks = np.array([c[0] for c in curve], dtype=float)
    vals = np.array([c[1] for c in curve], dtype=float)
    p1 = np.array([ks[0], vals[0]])
    p2 = np.array([ks[-1], vals[-1]])
    line = p2 - p1
    line_len = float(np.linalg.norm(line))
    if line_len == 0:
        dists = np.zeros(len(ks))
    else:
        # perpendicular distance from each point to the p1->p2 line
        dx = ks - p1[0]
        dy = vals - p1[1]
        dists = np.abs(line[1] * dx - line[0] * dy) / line_len
    # exclude the endpoints (they sit on the line by construction)
    knee_idx = int(np.argmax(dists[1:-1])) + 1
    return {"curve": curve, "suggested": int(ks[knee_idx])}


def profile_clusters(df, columns, labels):
    """Per-cluster mean of each selected column + cluster size.

    Returns a DataFrame with a ``cluster`` column, one row per cluster.
    """
    work = df.copy()
    work["_cluster"] = np.asarray(labels)
    grouped = work.groupby("_cluster")
    prof = grouped[columns].mean(numeric_only=True)
    prof["size"] = grouped.size()
    prof = prof.reset_index().rename(columns={"_cluster": "cluster"})
    prof["cluster"] = prof["cluster"].astype(int)
    return prof.sort_values("cluster").reset_index(drop=True)


def cluster_dataframe(df, columns, k, standardize=True, seed=0):
    """High-level helper: cluster a DataFrame on the given columns.

    Drops rows with non-numeric / missing values in the selected columns,
    optionally standardizes, runs k-means, and returns centers in the
    ORIGINAL space (for display) while reporting inertia in the clustering
    space (so the elbow is consistent across k). Returns a dict with
    ``labels`` (aligned to the cleaned sub-frame's index), ``centers``
    (k x len(columns), original space), ``inertia``, ``n_iter``, ``k``,
    ``rows_used``, ``dropped``, ``columns``, ``standardized``,
    ``row_index`` (the pandas Index of the rows that were clustered).
    """
    if not columns:
        return {"error": "Select at least one column."}
    missing = [c for c in columns if c not in df.columns]
    if missing:
        return {"error": f"Columns not in dataset: {missing}"}
    if k < 1:
        return {"error": "k must be >= 1."}

    sub = df[columns].apply(pd.to_numeric, errors="coerce").dropna()
    if len(sub) < k:
        return {"error": (
            f"Only {len(sub)} usable rows; need at least k={k}."
        )}
    if len(sub) < 2:
        return {"error": "Need at least 2 usable rows."}

    X = sub.to_numpy(dtype=float)
    mu = sd = None
    work = X
    if standardize:
        work, mu, sd = standardize_matrix(X)

    r = kmeans(work, k, seed=seed)
    if "error" in r:
        return r

    centers_orig = r["centers"]
    if standardize:
        centers_orig = r["centers"] * sd + mu

    return {
        "labels": r["labels"],
        "row_index": sub.index,
        "centers": centers_orig,
        "inertia": r["inertia"],
        "n_iter": r["n_iter"],
        "k": r["k"],
        "rows_used": int(len(sub)),
        "dropped": int(len(df) - len(sub)),
        "columns": list(columns),
        "standardized": bool(standardize),
    }
