"""Pure-pandas/numpy styling helpers shared across DataLens pages.

No matplotlib / plotly / streamlit imports here on purpose: this module
must stay importable by the test suite without the Streamlit runtime,
and every visual it produces must work without optional dependencies
(the Correlation Matrix bug in v1.12.0 came from
``Styler.background_gradient``, which hard-requires matplotlib).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Brand diverging scale (Wave 11 palette): violet for negative
# correlation, near-white for neutral, teal for positive.
LOW_RGB = (124, 58, 237)     # violet-600
MID_RGB = (247, 249, 252)    # near-white
HIGH_RGB = (15, 118, 110)    # teal-600

_DARK_TEXT = "#1f2933"
_LIGHT_TEXT = "#ffffff"


def _luminance(rgb):
    """Perceived brightness of an (r, g, b) triple, 0-255 scale."""
    r, g, b = rgb
    return 0.299 * r + 0.587 * g + 0.114 * b


def diverging_heatmap_css(frame, low=LOW_RGB, mid=MID_RGB, high=HIGH_RGB,
                          vmin=None, vmax=None):
    """Return a DataFrame of per-cell CSS strings for a diverging heatmap.

    Drop-in replacement for ``Styler.background_gradient`` (which
    requires matplotlib): linear interpolation between three color
    stops, computed with numpy only. NaN cells fall back to the neutral
    mid color and a constant (zero-variance) frame maps entirely to the
    mid color. Text color per cell is chosen by background luminance so
    every cell stays legible in Streamlit light AND dark themes.

    Use with ``df.style.apply(diverging_heatmap_css, axis=None)``.
    """
    arr = frame.to_numpy(dtype=float)
    filled = np.nan_to_num(arr, nan=0.0)
    vmin = float(np.min(filled)) if vmin is None else float(vmin)
    vmax = float(np.max(filled)) if vmax is None else float(vmax)

    if vmax > vmin:
        t = np.clip((filled - vmin) / (vmax - vmin), 0.0, 1.0)
    else:
        t = np.full_like(filled, 0.5)

    low_a = np.asarray(low, dtype=float)
    mid_a = np.asarray(mid, dtype=float)
    high_a = np.asarray(high, dtype=float)
    lower_half = (t < 0.5)[..., None]
    rgb = np.where(
        lower_half,
        low_a + (mid_a - low_a) * (t[..., None] / 0.5),
        mid_a + (high_a - mid_a) * ((t[..., None] - 0.5) / 0.5),
    )
    rgb = np.clip(rgb, 0, 255)

    css_rows = []
    for row, nans in zip(rgb, np.isnan(arr)):
        cells = []
        for cell, is_nan in zip(row, nans):
            triple = (tuple(mid) if is_nan
                      else (int(cell[0]), int(cell[1]), int(cell[2])))
            text = _LIGHT_TEXT if _luminance(triple) < 140 else _DARK_TEXT
            cells.append(
                f"background-color: rgb({triple[0]}, {triple[1]}, "
                f"{triple[2]}); color: {text}"
            )
        css_rows.append(cells)

    return pd.DataFrame(css_rows, index=frame.index, columns=frame.columns)
