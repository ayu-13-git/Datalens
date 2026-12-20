"""Dimensionality reduction helpers (Wave 8).

Pure numpy / pandas - no streamlit, no sklearn. Principal component
analysis via eigendecomposition of the covariance matrix
(``numpy.linalg.eigh``, stable for symmetric matrices), with a scree /
explained-variance table, a loadings table, and a high-level DataFrame
helper. Importable both from the ``datalens`` package and as a
standalone module next to ``app.py``.

All public functions return plain dicts / DataFrames so they can be
unit-tested without a Streamlit context. ``pca_fit`` always mean-centers
and optionally scales to unit variance; the deterministic sign convention
(largest-magnitude entry of each principal axis is positive) makes
results reproducible across runs.
"""

import numpy as np
import pandas as pd

__all__ = [
    "pca_fit",
    "pca_transform",
    "explained_variance_table",
    "loadings_table",
    "pca_dataframe",
]


def pca_fit(points, n_components=2, standardize=True):
    """Fit PCA on a 2D array (n samples x d features).

    Always mean-centers; scales to unit population std when
    ``standardize`` is on (recommended when columns have different
    scales). Returns a dict with ``scores`` (n x k projections),
    ``components`` (k x d principal axes in the fitting space),
    ``explained_variance`` (k eigenvalues), ``explained_variance_ratio``
    (fraction of TOTAL variance across all d axes), ``mean`` / ``std``
    (for ``pca_transform``), and metadata. On bad input returns
    ``{"error": <msg>}``.
    """
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2:
        return {"error": "points must be a 2D array."}
    n, d = pts.shape
    if n < 2:
        return {"error": "Need at least 2 rows."}
    if n_components < 1:
        return {"error": "n_components must be >= 1."}
    if n_components > d:
        return {"error": (
            f"n_components ({n_components}) exceeds number of "
            f"columns ({d})."
        )}

    mu = pts.mean(axis=0)
    work = pts - mu
    sd = None
    if standardize:
        sd = work.std(axis=0, ddof=0)
        sd = np.where(sd == 0, 1.0, sd)
        work = work / sd

    # population covariance (ddof=0) so a standardized matrix has total
    # variance exactly d; np.cov returns a scalar for d=1 -> atleast_2d
    cov = np.atleast_2d(np.cov(work, rowvar=False, ddof=0))
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]          # descending
    eigvals = np.clip(eigvals[order], 0.0, None)
    eigvecs = eigvecs[:, order]
    # deterministic sign: largest-magnitude entry of each axis is positive
    for j in range(eigvecs.shape[1]):
        i = int(np.argmax(np.abs(eigvecs[:, j])))
        if eigvecs[i, j] < 0:
            eigvecs[:, j] = -eigvecs[:, j]

    V = eigvecs[:, :n_components]              # (d, k)
    total = float(eigvals.sum())
    if total > 0:
        evr = eigvals[:n_components] / total
    else:
        evr = np.zeros(n_components)

    return {
        "scores": work @ V,                    # (n, k)
        "components": V.T,                     # (k, d)
        "explained_variance": eigvals[:n_components],
        "explained_variance_ratio": evr,
        "mean": mu,
        "std": sd,
        "n_components": int(n_components),
        "n_features": int(d),
        "n_samples": int(n),
        "standardized": bool(standardize),
        "total_variance": total,
    }


def pca_transform(new_points, fit):
    """Project new points with a fitted PCA model.

    Returns ``{"scores": (n, k)}``. On bad input returns
    ``{"error": <msg>}``.
    """
    pts = np.asarray(new_points, dtype=float)
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)
    if pts.ndim != 2:
        return {"error": "points must be a 2D array."}
    if "error" in fit:
        return {"error": "fit contains an error."}
    if pts.shape[1] != fit["n_features"]:
        return {"error": (
            f"expected {fit['n_features']} features, got {pts.shape[1]}."
        )}
    work = pts - fit["mean"]
    if fit["standardized"]:
        work = work / fit["std"]
    return {"scores": work @ fit["components"].T}


def explained_variance_table(fit):
    """Scree table: component, explained variance, ratio, cumulative."""
    if "error" in fit:
        return pd.DataFrame()
    ev = np.asarray(fit["explained_variance"], dtype=float)
    evr = np.asarray(fit["explained_variance_ratio"], dtype=float)
    return pd.DataFrame({
        "component": [f"PC{i + 1}" for i in range(len(ev))],
        "explained_variance": ev,
        "ratio": evr,
        "cumulative": np.cumsum(evr),
    })


def loadings_table(fit, columns):
    """How much each original column contributes to each principal axis.

    Rows are the input columns, columns are PC1..PCk. Loadings live in
    the fitting space (standardized space when standardization is on).
    """
    if "error" in fit:
        return pd.DataFrame()
    comps = np.asarray(fit["components"], dtype=float)   # (k, d)
    k = comps.shape[0]
    tbl = pd.DataFrame(
        comps.T,
        index=list(columns),
        columns=[f"PC{i + 1}" for i in range(k)],
    )
    return tbl.reset_index().rename(columns={"index": "column"})


def pca_dataframe(df, columns, n_components=2, standardize=True):
    """High-level helper: run PCA on a DataFrame's selected columns.

    Drops rows with non-numeric / missing values in the selected columns,
    fits PCA, and returns a dict with ``scores``, ``scores_df`` (PC1..PCk
    aligned to ``row_index``), ``fit``, ``rows_used``, ``dropped``,
    ``columns``, ``standardized``.
    """
    if not columns:
        return {"error": "Select at least one column."}
    missing = [c for c in columns if c not in df.columns]
    if missing:
        return {"error": f"Columns not in dataset: {missing}"}
    if n_components < 1:
        return {"error": "n_components must be >= 1."}

    sub = df[columns].apply(pd.to_numeric, errors="coerce").dropna()
    if len(sub) < 2:
        return {"error": "Need at least 2 usable rows."}

    X = sub.to_numpy(dtype=float)
    if n_components > X.shape[1]:
        return {"error": (
            f"n_components ({n_components}) exceeds number of usable "
            f"columns ({X.shape[1]})."
        )}
    fit = pca_fit(X, n_components=n_components,
                  standardize=standardize)
    if "error" in fit:
        return fit

    scores_df = pd.DataFrame(
        fit["scores"],
        index=sub.index,
        columns=[f"PC{i + 1}" for i in range(fit["n_components"])],
    )
    return {
        "scores": fit["scores"],
        "scores_df": scores_df,
        "row_index": sub.index,
        "fit": fit,
        "rows_used": int(len(sub)),
        "dropped": int(len(df) - len(sub)),
        "columns": list(columns),
        "standardized": bool(standardize),
    }
