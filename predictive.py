"""Predictive analytics helpers (Wave 6).

Pure numpy / pandas - no streamlit, no sklearn, no statsmodels. Designed
to be importable both from the ``datalens`` package and as a standalone
module placed next to ``app.py`` (the loader in ``app.py`` resolves it via
``__file__``). Every public function returns a plain dict so it can be
unit-tested without a Streamlit context.

Models are intentionally simple (linear / polynomial trend, IQR / z-score
outliers). Treat their output as directional, not certified forecasts.
"""

import numpy as np
import pandas as pd

__all__ = [
    "forecast_column",
    "linear_regression",
    "predict_value",
    "detect_outliers",
]

# Trend-model -> polynomial degree. "moving_avg" is handled separately
# (flat projection of the trailing moving average, not a polynomial).
_DEGREES = {"linear": 1, "poly2": 2, "poly3": 3}


def _numeric_series(series):
    """Coerce a column to float, dropping non-numeric / NaN rows."""
    s = pd.to_numeric(series, errors="coerce").dropna()
    return s.astype(float)


def forecast_column(series, horizon=5, method="linear"):
    """Forecast ``series`` forward ``horizon`` periods.

    Row order is treated as the time axis (period 0..n-1). Returns a dict
    with: ``history``, ``forecast``, ``band`` (±1 residual sigma), ``full``
    (history + future with actual/forecast columns for plotting),
    ``slope``, ``intercept``, ``r2``, ``residual_std``, ``method``,
    ``horizon``. On bad input, returns ``{"error": <msg>}``.
    """
    s = _numeric_series(series)
    if len(s) < 3:
        return {"error": "Need at least 3 numeric rows to fit a trend."}
    if horizon < 1:
        return {"error": "Forecast horizon must be >= 1."}
    if method not in _DEGREES and method != "moving_avg":
        return {"error": f"Unknown method: {method}"}

    n = len(s)
    x = np.arange(n, dtype=float)
    y = s.to_numpy(dtype=float)
    y_mean = float(y.mean())
    ss_tot = float(((y - y_mean) ** 2).sum())  # total sum of squares

    if method == "moving_avg":
        window = min(3, n)
        fitted = (pd.Series(y).rolling(window, min_periods=1)
                  .mean().to_numpy())
        resid = y - fitted
        level = float(y[-window:].mean())
        future_y = np.full(horizon, level, dtype=float)
        slope = 0.0
        intercept = level
    else:
        deg = _DEGREES[method]
        coeffs = np.polyfit(x, y, deg)
        fitted = np.polyval(coeffs, x)
        resid = y - fitted
        future_x = np.arange(n, n + horizon, dtype=float)
        future_y = np.polyval(coeffs, future_x)
        slope = float(coeffs[0])           # leading coefficient
        intercept = float(coeffs[-1])      # constant term

    ss_res = float((resid ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot != 0 else 0.0
    std = float(resid.std(ddof=0))

    hist_idx = list(range(n))
    fut_idx = list(range(n, n + horizon))
    history = pd.DataFrame({"period": hist_idx, "actual": y})
    forecast = pd.DataFrame({"period": fut_idx, "forecast": future_y})
    band = pd.DataFrame({
        "period": fut_idx,
        "lower": future_y - std,
        "upper": future_y + std,
    })
    full = pd.DataFrame({"period": list(range(n + horizon))})
    full["actual"] = list(y) + [np.nan] * horizon
    full["forecast"] = list(fitted) + list(future_y)

    return {
        "history": history,
        "forecast": forecast,
        "band": band,
        "full": full,
        "slope": slope,
        "intercept": intercept,
        "r2": float(r2),
        "residual_std": std,
        "method": method,
        "horizon": int(horizon),
    }


def linear_regression(df, x_col, y_col):
    """Fit ``y = slope * x + intercept`` for two numeric columns.

    Returns a dict with ``slope``, ``intercept``, ``r2``, ``mse``, ``n``,
    ``scatter`` (DataFrame of x, y, fitted for plotting), ``x_col``,
    ``y_col``. On bad input, returns ``{"error": <msg>}``.
    """
    if x_col not in df.columns or y_col not in df.columns:
        return {"error": "Both columns must exist in the dataset."}
    if x_col == y_col:
        return {"error": "Pick two different columns for X and Y."}
    sub = df[[x_col, y_col]].apply(
        pd.to_numeric, errors="coerce"
    ).dropna()
    if len(sub) < 3:
        return {"error": "Need at least 3 paired numeric rows."}

    x = sub[x_col].to_numpy(dtype=float)
    y = sub[y_col].to_numpy(dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    fitted = slope * x + intercept
    resid = y - fitted
    ss_res = float((resid ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot != 0 else 0.0
    mse = ss_res / len(y) if len(y) else 0.0

    scatter = sub.copy()
    scatter["fitted"] = fitted
    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "r2": float(r2),
        "mse": float(mse),
        "n": int(len(sub)),
        "scatter": scatter,
        "x_col": x_col,
        "y_col": y_col,
    }


def predict_value(model, x_new):
    """Predict y for a new x using a ``linear_regression`` model dict."""
    if not isinstance(model, dict) or "slope" not in model:
        raise ValueError("Invalid regression model.")
    if "error" in model:
        raise ValueError(model["error"])
    return float(model["slope"] * float(x_new) + model["intercept"])


def detect_outliers(series, method="iqr"):
    """Flag outliers in a numeric series.

    ``method="iqr"``: values outside ``[Q1 - 1.5*IQR, Q3 + 1.5*IQR]``.
    ``method="zscore"``: ``|z| > 3`` (population std).
    Returns a dict with ``mask`` (bool Series aligned to the original
    index), ``lower``, ``upper``, ``count``, ``flagged`` (Series of the
    flagged values), ``method``. On bad input, ``{"error": <msg>}``.
    """
    s = pd.to_numeric(series, errors="coerce")
    valid = s.dropna()
    if len(valid) < 4:
        return {"error": "Need at least 4 numeric rows for outlier analysis."}
    if method not in ("iqr", "zscore"):
        return {"error": f"Unknown method: {method}"}

    if method == "iqr":
        q1 = float(valid.quantile(0.25))
        q3 = float(valid.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        mask = (s < lower) | (s > upper)
    else:  # zscore
        mu = float(valid.mean())
        sd = float(valid.std(ddof=0))
        if sd == 0:
            return {
                "mask": pd.Series(False, index=s.index),
                "lower": mu, "upper": mu, "count": 0,
                "flagged": valid.iloc[0:0], "method": method,
            }
        lower = mu - 3 * sd
        upper = mu + 3 * sd
        z = (s - mu) / sd
        mask = z.abs() > 3

    mask = mask.fillna(False)
    flagged = s[mask]
    return {
        "mask": mask,
        "lower": float(lower),
        "upper": float(upper),
        "count": int(mask.sum()),
        "flagged": flagged,
        "method": method,
    }
