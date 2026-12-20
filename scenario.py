"""What-if scenario helpers (Wave 9).

Pure numpy / pandas - no streamlit, no sklearn, no external API. Users
write small arithmetic formulas over dataset columns (e.g.
``price * qty - cost``) which are evaluated SAFELY: the text is parsed
with ``ast`` and executed by a whitelist interpreter - there is NO call
to ``eval`` or ``exec`` anywhere in this module. Supported syntax:

* operators ``+  -  *  /  //  %  **`` with normal precedence,
* unary ``+`` / ``-``,
* parentheses,
* numeric constants,
* column names (plain identifiers matching dataset columns),
* ``abs(x)``, ``min(...)``, ``max(...)``, ``round(x, n=0)``.

Anything else (strings, attribute access, subscripts, comparisons,
lambdas, unknown calls, keywords) is rejected with a readable error.
Division by zero yields NaN rows rather than a crash, and the number of
non-finite results is reported so the UI can flag them.

Public functions return plain dicts / DataFrames so they can be
unit-tested without a Streamlit context.
"""

import ast
import operator

import numpy as np
import pandas as pd

__all__ = [
    "validate_formula",
    "evaluate_formula",
    "run_scenario",
    "scenario_summary",
]

MAX_FORMULA_LENGTH = 500

_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


class FormulaError(ValueError):
    """Raised internally for any disallowed or malformed formula."""


def _fn_abs(*args):
    if len(args) != 1:
        raise FormulaError("abs() takes exactly 1 argument.")
    return np.abs(args[0])


def _fn_min(*args):
    if not args:
        raise FormulaError("min() needs at least 1 argument.")
    out = args[0]
    for a in args[1:]:
        out = np.minimum(out, a)
    return out


def _fn_max(*args):
    if not args:
        raise FormulaError("max() needs at least 1 argument.")
    out = args[0]
    for a in args[1:]:
        out = np.maximum(out, a)
    return out


def _fn_round(*args):
    if not args or len(args) > 2:
        raise FormulaError("round() takes 1 or 2 arguments.")
    if len(args) == 1:
        return np.round(args[0])
    ndigits = args[1]
    if isinstance(ndigits, np.ndarray):
        raise FormulaError(
            "round()'s second argument must be a plain number."
        )
    ndf = float(ndigits)
    if ndf != int(ndf):
        raise FormulaError(
            "round()'s second argument must be a whole number."
        )
    return np.round(args[0], int(ndf))


_FUNCS = {
    "abs": _fn_abs,
    "min": _fn_min,
    "max": _fn_max,
    "round": _fn_round,
}


def _node_label(node):
    return type(node).__name__


def _eval_node(node, names):
    """Recursive whitelist interpreter (no eval / exec)."""
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, names)
    if isinstance(node, ast.Constant):
        v = node.value
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise FormulaError(
                "Only plain numbers are allowed as constants "
                f"(got {v!r})."
            )
        return float(v)
    if isinstance(node, ast.Name):
        if node.id in names:
            return names[node.id]
        raise FormulaError(f"Unknown column reference: {node.id!r}.")
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        left = _eval_node(node.left, names)
        right = _eval_node(node.right, names)
        return _BINOPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval_node(node.operand, names))
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) \
                or node.func.id not in _FUNCS:
            raise FormulaError(
                "Only abs/min/max/round functions are allowed."
            )
        if node.keywords:
            raise FormulaError(
                "Keyword arguments are not allowed in formulas."
            )
        args = [_eval_node(a, names) for a in node.args]
        return _FUNCS[node.func.id](*args)
    raise FormulaError(
        f"Unsupported syntax in formula ({_node_label(node)})."
    )


def _check_node(node, cols, used):
    """Validate-only walk; collects referenced columns in order."""
    if isinstance(node, ast.Expression):
        _check_node(node.body, cols, used)
        return
    if isinstance(node, ast.Constant):
        v = node.value
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise FormulaError(
                "Only plain numbers are allowed as constants "
                f"(got {v!r})."
            )
        return
    if isinstance(node, ast.Name):
        if node.id not in cols:
            raise FormulaError(
                f"Unknown column reference: {node.id!r}."
            )
        if node.id not in used:
            used.append(node.id)
        return
    if isinstance(node, ast.BinOp):
        if type(node.op) not in _BINOPS:
            raise FormulaError(
                f"Operator {_node_label(node.op)} is not supported."
            )
        _check_node(node.left, cols, used)
        _check_node(node.right, cols, used)
        return
    if isinstance(node, ast.UnaryOp):
        if type(node.op) not in _UNARY:
            raise FormulaError(
                f"Operator {_node_label(node.op)} is not supported."
            )
        _check_node(node.operand, cols, used)
        return
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) \
                or node.func.id not in _FUNCS:
            raise FormulaError(
                "Only abs/min/max/round functions are allowed."
            )
        if node.keywords:
            raise FormulaError(
                "Keyword arguments are not allowed in formulas."
            )
        for a in node.args:
            _check_node(a, cols, used)
        return
    if isinstance(node, ast.Compare):
        raise FormulaError(
            "Comparisons are not supported in formulas."
        )
    raise FormulaError(
        f"Unsupported syntax in formula ({_node_label(node)})."
    )


def validate_formula(expr, columns):
    """Parse and whitelist-check a formula without executing it.

    Returns ``{"ok": True, "used_columns": [...]}`` on success or
    ``{"error": <msg>}`` on failure.
    """
    if not isinstance(expr, str) or not expr.strip():
        return {"error": "Enter a formula."}
    if len(expr) > MAX_FORMULA_LENGTH:
        return {"error": (
            f"Formula too long (max {MAX_FORMULA_LENGTH} characters)."
        )}
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as e:
        return {"error": f"Syntax error in formula: {e.msg}"}
    except (RecursionError, MemoryError):
        return {"error": "Formula too complex to parse."}
    cols = set(columns)
    used = []
    try:
        _check_node(tree, cols, used)
    except FormulaError as e:
        return {"error": str(e)}
    return {"ok": True, "used_columns": used}


def evaluate_formula(df, expr):
    """Evaluate a validated formula row-wise over a DataFrame.

    Columns are coerced to numeric (bad cells become NaN); division by
    zero and other numeric accidents produce NaN rows, counted as
    ``nonfinite``. Returns ``{"values": Series, "used_columns": [...],
    "nonfinite": int}`` or ``{"error": <msg>}``.
    """
    chk = validate_formula(expr, list(df.columns))
    if "error" in chk:
        return chk
    used = chk["used_columns"]
    if len(df) == 0:
        return {"error": "Dataset has no rows to evaluate."}

    names = {}
    for c in used:
        arr = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)
        if np.isfinite(arr).sum() == 0:
            return {"error": (
                f"Column {c!r} has no numeric values to use in the "
                f"formula."
            )}
        names[c] = arr

    try:
        with np.errstate(all="ignore"):
            vals = _eval_node(ast.parse(expr.strip(), mode="eval"),
                              names)
    except FormulaError as e:
        return {"error": str(e)}
    except RecursionError:
        return {"error": "Formula too deeply nested."}
    except (TypeError, ValueError, ZeroDivisionError, OverflowError) as e:
        # numpy 2 rejects non-integer decimals, scalar 5 % 0 raises, ...
        return {"error": f"Formula produced a numeric error: {e}"}

    vals = np.asarray(vals, dtype=float)
    if vals.ndim == 0:
        vals = np.full(len(df), float(vals))
    nonfinite = int(np.count_nonzero(~np.isfinite(vals)))
    vals = np.where(np.isfinite(vals), vals, np.nan)

    return {
        "values": pd.Series(vals, index=df.index),
        "used_columns": used,
        "nonfinite": nonfinite,
    }


def scenario_summary(base_vals, scen_vals):
    """Base vs scenario stats: mean / median / sum / min / max.

    Percentage change uses the absolute base value as denominator
    (``change / |base| * 100``) so negative bases stay meaningful; it
    is NaN when the base stat is 0 or non-finite.
    """
    rows = []
    stats = [
        ("mean", np.nanmean),
        ("median", np.nanmedian),
        ("sum", np.nansum),
        ("min", np.nanmin),
        ("max", np.nanmax),
    ]
    for name, fn in stats:
        if np.isfinite(base_vals).any():
            b = float(fn(base_vals))
        else:
            b = float("nan")
        if np.isfinite(scen_vals).any():
            s = float(fn(scen_vals))
        else:
            s = float("nan")
        change = s - b
        pct = float("nan")
        if np.isfinite(b) and np.isfinite(s) and b != 0:
            pct = change / abs(b) * 100.0
        rows.append({
            "stat": name,
            "base": b,
            "scenario": s,
            "change": change,
            "pct_change": pct,
        })
    return pd.DataFrame(rows)


def run_scenario(df, expr, shifts=None):
    """Full what-if run: shift input columns, re-evaluate, compare.

    ``shifts`` maps a column used by the formula to a percent change
    (``+10`` multiplies that column by 1.10). Returns base and scenario
    value Series plus a summary DataFrame, or ``{"error": <msg>}``.
    """
    chk = validate_formula(expr, list(df.columns))
    if "error" in chk:
        return chk
    used = chk["used_columns"]
    if len(df) == 0:
        return {"error": "Dataset has no rows to evaluate."}

    shifts = dict(shifts or {})
    bad = [c for c in shifts if c not in used]
    if bad:
        return {"error": (
            "Shifts reference columns not used in the formula: "
            f"{bad}."
        )}
    for c, pct in shifts.items():
        try:
            float(pct)
        except (TypeError, ValueError):
            return {"error": (
                f"Shift for {c!r} must be a number (percent change)."
            )}

    base = evaluate_formula(df, expr)
    if "error" in base:
        return base

    work = pd.DataFrame({
        c: pd.to_numeric(df[c], errors="coerce") for c in used
    })
    for c, pct in shifts.items():
        if float(pct) != 0.0:
            work[c] = work[c] * (1.0 + float(pct) / 100.0)
    scen = evaluate_formula(work, expr)
    if "error" in scen:
        return scen

    summary = scenario_summary(
        base["values"].to_numpy(dtype=float),
        scen["values"].to_numpy(dtype=float),
    )
    return {
        "base": base["values"],
        "scenario": scen["values"],
        "base_nonfinite": base["nonfinite"],
        "scen_nonfinite": scen["nonfinite"],
        "used_columns": used,
        "shifts": {c: float(p) for c, p in shifts.items()},
        "n": int(len(df)),
        "summary": summary,
    }
