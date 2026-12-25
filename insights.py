"""Smart Insights engine for DataLens (v1.17.0).

Pure pandas/numpy — no Streamlit imports — so it can be unit-tested
directly and loaded through the same self-contained module loader as
the other DataLens engines (assistant.py, predictive.py, ...).

build_insights(df) returns a list of dicts:
    {"level": "info" | "tip" | "warn",
     "title": "<emoji> short headline",
     "detail": "concrete numbers + a practical suggestion"}
The app renders warn -> st.warning, tip -> st.success, info -> st.info.
"""

import numpy as np
import pandas as pd


def _pct(v):
    return f"{v * 100:.0f}%"


def build_insights(df):
    """Scan a DataFrame and return plain-language insights."""
    insights = []
    rows, cols = df.shape
    if rows == 0 or cols == 0:
        insights.append({
            "level": "warn",
            "title": "⚠️ Empty dataset",
            "detail": "No rows or no columns — upload a dataset that "
                      "actually contains data.",
        })
        return insights

    # 1) Overview: size, memory footprint, duplicate rows
    dup = int(df.duplicated().sum())
    mem_mb = df.memory_usage(deep=True).sum() / (1024 * 1024)
    insights.append({
        "level": "info",
        "title": "📋 Dataset at a glance",
        "detail": (f"{rows:,} rows × {cols:,} columns, about "
                   f"{mem_mb:.1f} MB in memory; {dup:,} fully duplicated "
                   f"rows ({_pct(dup / rows)})."
                   + (" Consider removing them on the Data Cleaning page."
                      if dup else "")),
    })

    numeric = df.select_dtypes(include=[np.number])
    categorical = df.select_dtypes(exclude=[np.number])
    nunique = df.nunique(dropna=False)

    # 2) Missing values
    miss = df.isna().mean().sort_values(ascending=False)
    heavy = miss[miss > 0.2]
    if len(heavy):
        items = ", ".join(f"{c} ({_pct(heavy[c])})" for c in heavy.index[:5])
        more = f" … and {len(heavy) - 5} more" if len(heavy) > 5 else ""
        insights.append({
            "level": "warn",
            "title": "🕳️ Heavy missing values",
            "detail": f"{len(heavy)} column(s) are more than 20% empty: "
                      f"{items}{more}. Drop or impute them on the "
                      f"Data Cleaning page.",
        })
    elif (miss > 0).any():
        insights.append({
            "level": "info",
            "title": "🩹 Minor gaps only",
            "detail": f"Largest gap is {miss.index[0]} with "
                      f"{_pct(miss.iloc[0])} missing — well within "
                      f"safe limits.",
        })

    # 3) Constant columns (zero information)
    constant = nunique[nunique <= 1].index.tolist()
    if constant:
        insights.append({
            "level": "warn",
            "title": "🧱 Constant columns",
            "detail": (f"{', '.join(constant[:6])} never change value "
                       f"(zero information). Strong candidates for "
                       f"removal before modeling."),
        })

    # 4) Likely identifier columns (unique on every row)
    id_like = [c for c in df.columns if nunique[c] == rows and rows > 10]
    if id_like:
        insights.append({
            "level": "info",
            "title": "🔑 Likely identifiers",
            "detail": (f"{', '.join(id_like[:4])} is/are unique on every "
                       f"row — treat as keys and exclude them from "
                       f"correlations, modeling and aggregation."),
        })

    # 5) Strongest numeric relationships (|r| >= 0.5, top 3)
    if numeric.shape[1] >= 2:
        corr = numeric.corr()
        pairs = []
        names = list(corr.columns)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                r_signed = corr.loc[a, b]
                if pd.isna(r_signed):
                    continue
                if abs(r_signed) >= 0.5:
                    pairs.append((abs(r_signed), r_signed, a, b))
        pairs.sort(reverse=True)
        if pairs:
            top = "; ".join(f"{a} ↔ {b}: r = {r:+.2f}"
                            for _r, r, a, b in pairs[:3])
            insights.append({
                "level": "info",
                "title": "🔗 Strongest numeric relationships",
                "detail": (f"{top}. Pairs with |r| ≥ 0.9 are near-duplicates "
                           f"of each other — drop one to avoid double "
                           f"counting. (Correlation ≠ causation.)"),
            })

    # 6) Heavily skewed numeric distributions (|skew| > 1)
    if numeric.shape[1]:
        skew = numeric.skew().dropna()
        skewed = skew[skew.abs() > 1].abs().sort_values(ascending=False)
        if len(skewed):
            items = ", ".join(f"{c} ({skew[c]:+.1f})"
                              for c in skewed.index[:3])
            insights.append({
                "level": "tip",
                "title": "📐 Skewed distributions",
                "detail": (f"Heavily skewed columns: {items}. Means and "
                           f"standard deviations mislead here — consider a "
                           f"log or quantile transform on the "
                           f"Transformation Studio page."),
            })

    # 7) Notable outliers (> 5% of values beyond 1.5 × IQR fences)
    outlier_cols = []
    for col in numeric.columns:
        series = numeric[col].dropna()
        if len(series) < 8 or series.nunique() < 3:
            continue
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        spread = q3 - q1
        if spread == 0:
            continue
        lo, hi = q1 - 1.5 * spread, q3 + 1.5 * spread
        frac = float(((series < lo) | (series > hi)).mean())
        if frac > 0.05:
            outlier_cols.append((frac, col))
    if outlier_cols:
        outlier_cols.sort(reverse=True)
        items = ", ".join(f"{c} ({_pct(f)})" for f, c in outlier_cols[:3])
        insights.append({
            "level": "warn",
            "title": "🎯 Notable outliers",
            "detail": (f"More than 5% of values sit outside the 1.5×IQR "
                       f"fences in: {items}. Inspect them on the Outlier "
                       f"Detection page before trusting averages."),
        })

    # 8) Dominant categories (top value covers > 80%)
    dominant = []
    for col in categorical.columns:
        shares = df[col].value_counts(normalize=True, dropna=True)
        if 2 <= len(shares) <= 20 and shares.iloc[0] > 0.8:
            dominant.append((col, shares.index[0], shares.iloc[0]))
    if dominant:
        items = ", ".join(f"{c} ('{v}' covers {_pct(s)})"
                          for c, v, s in dominant[:3])
        insights.append({
            "level": "info",
            "title": "⚖️ Dominant categories",
            "detail": (f"Strong imbalance: {items}. Balance or stratify "
                       f"before drawing conclusions from these groups."),
        })

    # 9) High-cardinality text columns
    wide = [(c, int(nunique[c])) for c in categorical.columns
            if nunique[c] > 50]
    if wide:
        items = ", ".join(f"{c} ({v:,} values)" for c, v in wide[:3])
        insights.append({
            "level": "tip",
            "title": "🗂️ High-cardinality text columns",
            "detail": (f"{items} — grouping or encoding them will be "
                       f"needed before any categorical analysis "
                       f"is meaningful."),
        })

    return insights