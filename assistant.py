"""Natural-language query interpreter for the DataLens AI Data Assistant.

Pure-pandas (deliberately no Streamlit import) so the logic can be unit-tested
in isolation. Maps a small but useful family of analytics questions to pandas
operations against the loaded DataFrame and returns a structured result that
the page renders as a metric, table and/or chart.

Supported intents:
  - agg_by_group   : "average <numeric> by <category>", "sum of <numeric> per <category>"
  - agg_simple     : "average <numeric>", "max <numeric>", "median <numeric>"
  - count_by_group : "count by <category>", "how many rows by <category>"
  - count_rows     : "count", "how many rows"
  - top_n          : "top 10 by <numeric>", "bottom 5 by <numeric>"
  - sort           : "sort by <column>", "order by <column> descending"
  - head           : "first 10 rows", "head"
  - filter         : "rows where <column> > <value>", "<column> = <value>"
  - distribution   : "distribution of <category>", "value counts <category>"
  - describe       : "describe", "summary", "statistics"
  - correlation    : "correlation", "correlate <numeric> and <numeric>"
"""
import re

import pandas as pd


AGG_KEYWORDS = {
    "average": "mean", "avg": "mean", "mean": "mean",
    "sum": "sum",
    "min": "min", "minimum": "min",
    "max": "max", "maximum": "max",
    "median": "median",
    "count": "count",
}

# Order matters: longer separators matched first so "grouped by" wins over "by".
GROUP_SEPARATORS = [
    "grouped by", "group by", "for each", "for every",
    "per", "across", "by",
]

FILLER_WORDS = {
    "show", "me", "give", "get", "list", "tell", "what", "whats",
    "what's", "is", "are", "the", "of", "a", "an", "in", "for", "to",
    "with", "rows", "row", "records", "values", "value", "column",
    "columns", "number", "many", "much", "how", "please", "us", "all",
    "each", "every", "there", "that", "this", "these", "those",
}

_TOP_WORDS = ["top", "bottom", "highest", "lowest", "largest",
              "smallest", "best", "worst"]


def _numeric_cols(df):
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]


def _find_column(text, columns):
    """Find the best column-name match for a free-text phrase."""
    if not text:
        return None
    t = " ".join(str(text).strip().lower().split())
    if not t:
        return None
    # exact (case-insensitive)
    for c in columns:
        if str(c).lower() == t:
            return c
    # column name fully contained in the phrase (prefer longest match)
    for c in sorted(columns, key=lambda x: len(str(x)), reverse=True):
        cs = str(c).lower()
        if cs and cs in t:
            return c
    # phrase contained in a column name (partial / typo), min length 3
    for c in sorted(columns, key=lambda x: len(str(x)), reverse=True):
        cs = str(c).lower()
        if len(t) >= 3 and cs and t in cs:
            return c
    return None


def _extract_number(text, default=None):
    m = re.search(r"\b(\d+)\b", text)
    if m:
        return int(m.group(1))
    words = {
        "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
        "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    }
    for w, n in words.items():
        if re.search(r"\b" + w + r"\b", text):
            return n
    return default


def _split_group(query):
    """Split a query into (left, group_text) on the first group separator."""
    for sep in GROUP_SEPARATORS:
        idx = query.find(sep)
        if idx >= 0:
            return (query[:idx].strip(),
                    query[idx + len(sep):].strip())
    return query.strip(), None


def _result(intent, explanation, table=None, metric=None,
            chart=None, chart_table=None):
    return {
        "intent": intent,
        "explanation": explanation,
        "table": table,
        "metric": metric,
        "chart": chart,
        "chart_table": chart_table,
    }


def _fallback(columns=None):
    msg = (
        "I couldn't parse that query. Try one of:\n"
        "- average <numeric> by <category>\n"
        "- sum of <numeric> by <category>\n"
        "- count by <category>\n"
        "- top 10 by <numeric>\n"
        "- distribution of <category>\n"
        "- rows where <column> > <value>\n"
        "- describe / correlation"
    )
    if columns:
        msg += (
            "\n\nAvailable columns: "
            + ", ".join(f"`{c}`" for c in columns)
        )
    return _result("unknown", msg)


def interpret_query(query, df):
    """Interpret a natural-language analytics query against df.

    Returns a result dict with keys: intent, explanation, table, metric,
    chart ('bar' | 'pie' | None), chart_table.
    """
    if df is None or getattr(df, "empty", True):
        return _result("error", "No dataset loaded.")
    if not query or not query.strip():
        return _result("error", "Please enter a question.")

    columns = list(df.columns)
    numeric_cols = _numeric_cols(df)
    q = " ".join(query.strip().lower().rstrip(".?!").split())

    # 0. placeholder/template syntax (e.g. "average <column> by <category>")
    #    The angle brackets would otherwise be misread as comparison
    #    operators and send the query down the filter path; redirect
    #    before any intent parsing runs. Matches `<word>` but NOT a real
    #    filter like "sales < 100" (no closing '>' after a word).
    if re.search(r"<[a-zA-Z_][a-zA-Z_0-9]*>", query):
        return _result(
            "error",
            "It looks like you typed an example template with "
            "placeholders like `<column>` or `<numeric>`. Replace "
            "them with real column names from your dataset, then ask "
            "again.\n\nAvailable columns: "
            + ", ".join(f"`{c}`" for c in columns),
        )

    # 1. describe / summary
    if any(k in q for k in
           ["describe", "summary", "statistics", "overview", "summarize"]):
        try:
            table = df.describe(include="all")
        except (ValueError, TypeError):
            table = df.describe()
        return _result("describe",
                       "Statistical summary of the dataset.",
                       table=table)

    # 2. correlation
    if "correlat" in q:
        if len(numeric_cols) < 2:
            return _fallback(columns)
        m = re.search(
            r"correlat\w*\s+(.+?)\s+(?:and|vs|versus|with)\s+(.+)$", q
        )
        if m:
            c1 = _find_column(m.group(1), columns)
            c2 = _find_column(m.group(2), columns)
            if (c1 and c2 and c1 in numeric_cols and c2 in numeric_cols
                    and c1 != c2):
                val = float(df[[c1, c2]].corr().iloc[0, 1])
                return _result(
                    "correlation_pair",
                    f"Pearson correlation between "
                    f"{c1} and {c2}: {val:.3f}.",
                    metric=f"{val:.3f}",
                )
        table = df[numeric_cols].corr()
        return _result("correlation",
                       "Correlation matrix of numeric columns.",
                       table=table)

    # 3. distribution / value counts
    if any(k in q for k in
           ["distribution", "value count", "count of", "breakdown",
            "frequency"]):
        col = _find_column(q, columns)
        if col:
            vc = (df[col].value_counts().rename("count").reset_index())
            vc.columns = [col, "count"]
            chart = "pie" if len(vc) <= 6 else "bar"
            return _result(
                "distribution",
                f"Distribution of {col} "
                f"({len(vc)} unique values).",
                table=vc, chart=chart, chart_table=vc,
            )
        return _fallback(columns)

    # 4. top / bottom / highest / lowest
    if any(q.startswith(w) or (" " + w + " ") in (" " + q + " ")
           for w in _TOP_WORDS):
        n = _extract_number(q, default=5)
        ascending = any(w in q for w in
                        ["bottom", "lowest", "smallest", "worst"])
        rest = re.sub(
            r"^(top|bottom|highest|lowest|largest|smallest|best|worst)\s*",
            "", q,
        )
        rest = re.sub(r"^\d+\s*", "", rest)
        rest = re.sub(r"^(rows|records)\s*", "", rest)
        sort_col = None
        mb = re.search(r"\b(?:by|of)\s+(.+)$", rest)
        if mb:
            sort_col = _find_column(mb.group(1), columns)
        if not sort_col:
            sort_col = _find_column(rest, columns)
        if sort_col and sort_col in numeric_cols:
            if ascending:
                result_df = df.nsmallest(n, sort_col)
            else:
                result_df = df.nlargest(n, sort_col)
            label = "Bottom" if ascending else "Top"
            return _result(
                "top_n",
                f"{label} {n} rows by {sort_col}.",
                table=result_df,
            )
        result_df = df.head(n)
        return _result(
            "head", f"First {n} rows of the dataset.", table=result_df,
        )

    # 5. sort / order
    if "sort" in q or "order" in q:
        col = _find_column(q, columns)
        if col:
            descending = any(w in q for w in
                             ["desc", "descending", "reverse", "highest"])
            result_df = df.sort_values(col, ascending=not descending)
            direction = "descending" if descending else "ascending"
            return _result(
                "sort",
                f"Rows sorted by {col} ({direction}).",
                table=result_df,
            )
        return _fallback(columns)

    # 6. head / first N
    if "head" in q or q.startswith("first") or " first " in (" " + q + " "):
        n = _extract_number(q, default=5)
        return _result(
            "head", f"First {n} rows of the dataset.", table=df.head(n),
        )

    # 7. filter (comparison operator or where/filter keyword)
    op_match = re.search(r"(>=|<=|!=|==|=|>|<)", q)
    has_filter_word = any(w in q for w in ["where", "filter"])
    if op_match and (has_filter_word or any(
            op in q for op in [">", "<", "=", "!="])):
        op = op_match.group(1)
        pos = op_match.start()
        left_part = q[:pos].strip()
        for w in ["show", "rows", "filter", "where", "records", "give"]:
            if left_part.startswith(w + " "):
                left_part = left_part[len(w) + 1:]
        val_match = re.search(r"[\w.-]+$", q[pos + len(op):])
        if val_match:
            raw = val_match.group(0)
            col = _find_column(left_part, columns)
            if col:
                series = df[col]
                try:
                    val = float(raw)
                except ValueError:
                    val = raw
                if series.dtype.kind in "biufc" and not isinstance(val, str):
                    pass
                elif series.dtype.kind in "biufc":
                    try:
                        val = float(val)
                    except (ValueError, TypeError):
                        val = raw
                ops = {
                    ">": lambda s: s > val, "<": lambda s: s < val,
                    ">=": lambda s: s >= val, "<=": lambda s: s <= val,
                    "=": lambda s: s == val, "==": lambda s: s == val,
                    "!=": lambda s: s != val,
                }
                fn = ops.get(op)
                if fn is not None:
                    try:
                        # String columns: compare case-insensitively so a
                        # query like "region = N" matches a stored value
                        # of "N" even though the query was lowercased to
                        # "n" before reaching here.
                        if (isinstance(val, str)
                                and series.dtype.kind == "O"
                                and op in ("=", "==", "!=")):
                            s_low = series.astype(str).str.lower()
                            if op == "!=":
                                mask = s_low != val.lower()
                            else:
                                mask = s_low == val.lower()
                        else:
                            mask = fn(series)
                    except Exception:
                        mask = pd.Series(False, index=series.index)
                    result_df = df[mask]
                    disp = (f"{val:.2f}" if isinstance(val, float)
                            else str(val))
                    return _result(
                        "filter",
                        f"Rows where {col} {op} {disp} "
                        f"({len(result_df)} matches).",
                        table=result_df,
                    )
            else:
                return _result(
                    "error",
                    f"I couldn't find a column matching "
                    f"'{left_part.strip()}'. Available columns: "
                    + ", ".join(f"`{c}`" for c in columns) + ".",
                )
        else:
            return _result(
                "error",
                "I detected a filter but couldn't find a value to "
                "compare against. Try: '<column> > <value>'.",
            )

    # 8. aggregation (with or without a group)
    left, group_text = _split_group(q)
    left_clean = (left.replace("how many", " count ")
                  .replace("how much", " sum "))
    agg = None
    agg_word = None
    for word in left_clean.split():
        if word in AGG_KEYWORDS:
            agg = AGG_KEYWORDS[word]
            agg_word = word
            break

    if agg:
        tokens = [w for w in left_clean.split()
                  if w != agg_word and w not in FILLER_WORDS]
        remainder = " ".join(tokens)
        numcol = _find_column(remainder, columns) if remainder else None

        if agg == "count" and numcol is None:
            if group_text:
                gcol = _find_column(group_text, columns)
                if gcol:
                    vc = (df[gcol].value_counts()
                          .rename("count").reset_index())
                    vc.columns = [gcol, "count"]
                    return _result(
                        "count_by_group",
                        f"Row count by {gcol}.",
                        table=vc, chart="bar", chart_table=vc,
                    )
                return _result(
                    "error",
                    f"I found `by {group_text}` but `{group_text}` "
                    f"isn't a column. Available columns: "
                    + ", ".join(f"`{c}`" for c in columns) + ".",
                )
            return _result(
                "count_rows",
                f"Total row count: {len(df):,}.",
                metric=f"{len(df):,}",
            )

        if numcol is None:
            num_list = (", ".join(f"`{c}`" for c in numeric_cols)
                        or "(none)")
            if remainder.strip():
                hint = (f"`{remainder.strip()}` isn't a column in "
                        f"your data - you aggregate a column, "
                        f"not a literal value.")
            else:
                hint = "no column was given after the aggregation."
            return _result(
                "error",
                f"I found the aggregation `{agg}` but {hint} "
                f"Numeric columns you can {agg}: {num_list}.",
            )
        if numcol not in numeric_cols:
            return _result(
                "error",
                f"'{numcol}' is not numeric; cannot compute {agg}.",
            )

        if group_text:
            gcol = _find_column(group_text, columns)
            if gcol:
                if agg == "median":
                    res = df.groupby(gcol)[numcol].median()
                else:
                    res = df.groupby(gcol)[numcol].agg(agg)
                res = res.reset_index()
                res.columns = [gcol, numcol]
                res = res.sort_values(numcol, ascending=False)
                return _result(
                    "agg_by_group",
                    f"{agg.title()} of {numcol} by {gcol}.",
                    table=res, chart="bar", chart_table=res,
                )
            return _result(
                "error",
                f"I found `by {group_text}` but `{group_text}` "
                f"isn't a column. Available columns: "
                + ", ".join(f"`{c}`" for c in columns) + ".",
            )

        s = df[numcol].dropna()
        if agg == "count":
            val = int(s.count())
            return _result("agg_simple", f"Count of {numcol}.",
                           metric=f"{val:,}")
        val = float(getattr(s, agg)())
        return _result(
            "agg_simple", f"{agg.title()} of {numcol}: {val:,.2f}.",
            metric=f"{val:,.2f}",
        )

    return _fallback(columns)
