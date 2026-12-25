DataLens
An interactive data cleaning, analysis and visualization dashboard built on
Streamlit. Upload a CSV / Excel / JSON / TSV / Parquet
file — or load a built-in sample dataset — and DataLens walks you through a
complete data-quality workflow: transform, clean, filter, visualize, profile
statistics, find correlations, detect outliers, and export a PDF / Excel / CSV
report.

The dashboard's UI and content are in English. This README follows the same
convention so the project reads consistently as a Python package.

What's new in 1.13.0
Wave 13 — a theme option that always exists.

In-app theme selector (top of the sidebar): choose System /
Light / Dark. "System" injects nothing and keeps Streamlit's
automatic behavior untouched — exactly the pre-1.12.1 behavior.
"Light" and "Dark" re-theme the main surfaces (background, text,
cards, inputs, borders, brand accents) through Streamlit's own CSS
custom properties, so the choice works on any Streamlit version,
with or without the built-in theme picker. The sidebar keeps its
cosmic dark brand look in every mode, and the selection persists
for the session.
Pylance warning fixed: the fallback import of the heatmap helper
(datalens.styling) is now marked # type: ignore, so VS Code no
longer reports Import "datalens:styling" could not be resolved in
flat-folder deployments (the warning was static analysis only — the
app always ran the correct branch).
What's new in 1.12.2
Theme option restored. The .streamlit/config.toml shipped in
1.12.1 locked the app to base = "dark", which removed Streamlit's
own Light / Dark / System theme switch and the automatic
system-preference detection you had in earlier versions. The app now
ships without any theme config file: delete the .streamlit
folder from your project if you copied it, restart Streamlit, and the
theme option behaves exactly as before. Every v1.12.1 legibility fix
(theme-aware cards, the matplotlib-free correlation heatmap) is pure
CSS and keeps working in light and dark.

Optional: if you want the teal brand accent on widgets (slider, radio,
buttons) while keeping the theme switch, create
.streamlit/config.toml next to app.py containing only:

toml
[theme]
primaryColor = "#14b8a6"
On some Streamlit versions a custom theme replaces the in-app theme
picker; if you prefer the untouched default behavior, simply skip
that file.

What's new in 1.12.1
Hotfix release — dark-theme legibility and a removed hidden dependency:

Correlation Matrix fixed: Styler.background_gradient requires
matplotlib and crashed with ImportError on machines without it. It
is replaced by a pure numpy diverging heatmap
(datalens/styling.py — brand violet → white → teal scale, NaN-safe,
per-cell text color chosen by background luminance so every cell is
legible in light AND dark themes). Copy the new styling.py next to
app.py.
Dark theme legibility fixed: the v1.12.0 card styling hardcoded
white backgrounds on expanders, metrics and the upload dropzone,
which made white text invisible under Streamlit's dark theme. Those
cards now follow var(--secondary-background-color) /
var(--border-color) and adapt to either theme, and the slider
handle/thumb value are recolored to the brand teal.
Brand accent everywhere: a shipped .streamlit/config.toml
(dark base, teal primaryColor, cosmic background colors) removes
the default red slider/radio accents at the source. Copy the
.streamlit folder next to app.py — into the folder you launch
streamlit run app.py from.
What's new in 1.12.0
Wave 11 — new brand identity & design system:

New DataLens logo — an inline SVG mark (gradient lens ring with an
aperture gap and handle, three ascending data bars inside) paired
with a gradient "Lens" wordmark; replaces the emoji sidebar title.
The mark also ships as a standalone asset (datalens_logo.svg) and
the browser-tab icon is now a lens (🔍).
Dark cosmic sidebar — the navigation sidebar now uses the same
deep-space gradient as the 3D welcome hero, with light ink, teal
active/hover states and tinted inputs and dividers.
Design system for the content area — card-style metrics, rounded
expanders / dataframes / uploaders, gradient primary buttons with a
hover lift, teal brand accent for interactive widgets (via the
--primary-color theme variable), styled scrollbars and focus rings.
All pure CSS: still zero JavaScript and zero CDN/font dependencies
(the regression test asserts no <script>, @import or <link>).
What's new in 1.11.0
Wave 10 — 3D animated welcome screen:

The Dashboard's welcome is now an animated 3D scene — a rotating
wireframe cube (real CSS 3D: perspective + preserve-3d + six
translateZ faces), tilted orbit rings with glowing satellite dots,
drifting particles, a mini equalizer of data bars, an animated
gradient backdrop and a shimmering gradient headline.
Zero dependencies: the scene is pure HTML/CSS injected through
the existing st.markdown(..., unsafe_allow_html=True) pattern — no
JavaScript, no CDN, no Three.js, works fully offline (the regression
test asserts the app contains no <script> tags and no cdn
references).
Responsive and accessible: scene sizes scale with clamp(), the
equalizer and outer ring collapse below 640px, and
prefers-reduced-motion users get a still hero.
What's new in 1.10.0
Wave 9 — Scenario Lab:

Scenario Lab (new page) — define a what-if formula over your
dataset's columns (e.g. price * qty - cost or (price - cost) / price * 100), then shift any used column by a percent change and see
how the result moves. Formulas run through a safe arithmetic
interpreter: the text is parsed with Python's ast module and
evaluated by a whitelist walker — there is no eval/exec/compile
anywhere, and strings, attribute access, subscripts, comparisons,
lambdas and unknown calls are rejected with readable errors.
Supported: + - * / // % **, unary minus, parentheses, numbers,
column names, and abs/min/max/round. Results show base vs scenario
metrics (mean / median / sum / min / max with change and % change),
an overlaid distribution histogram, a warning when division by zero
produces non-finite rows, and a download of the per-row results. The
engine lives in a pure module (datalens/scenario.py) shipped
alongside the app.
What's new in 1.9.1
Bugfix release:

Fixed a crash on the Dimensionality Reduction page — selecting
exactly 2 columns made the components slider range empty
(min == max, which Streamlit rejects). The slider is now shown only
when more than 2 components are possible; otherwise the page states
the fixed value. The same guard was added to the clustering page's
k slider (fires on datasets with ≤2 usable rows), and the elbow chart
is skipped with an info message when no usable rows exist. All 14
sliders in the app were audited; the only other computed-bounds slider
(numeric range filter) was already guarded.
What's new in 1.9.0
Wave 8 — Dimensionality Reduction:

Dimensionality Reduction (new page) — project many numeric columns
onto a few principal components with PCA (eigendecomposition of the
covariance matrix, deterministic sign convention, pure numpy). Pick
the columns, optionally standardize them, choose how many components,
and optionally color the PC1 vs PC2 scatter by a low-cardinality
column. Results show a scree chart (per-component and cumulative
variance share), the explained-variance table, the component loadings
(how each column drives each axis), and a download of the dataset
with its PC scores. No sklearn, no external API — the engine lives in
a pure module (datalens/pca.py) shipped alongside the app.
What's new in 1.8.0
Wave 7 — Cluster Segmentation:

Cluster Segmentation (new page) — group rows with similar values
using k-means (k-means++ initialization, deterministic, pure numpy).
Pick the numeric columns to cluster on, optionally standardize them,
and an elbow chart suggests a value of k. Results show a colored
scatter with cluster centers, a per-cluster profile (mean + size), and
a download of the dataset with a cluster-label column. No sklearn, no
external API — the engine lives in a pure module
(datalens/clustering.py) shipped alongside the app.
What's new in 1.7.0
Wave 6 — Predictive Analytics:

Predictive Analytics (new page) — forecast any numeric column forward
using a linear, quadratic or cubic trend (or a flat trailing moving
average) with a ±1σ confidence band; fit a y = a·x + b regression
between two numeric columns and predict Y for a new X (with R²); and
flag outliers via IQR (1.5×) or z-score (|z|>3). All computation runs
locally with numpy/pandas — no sklearn/statsmodels, no external API —
in a pure module (datalens/predictive.py) shipped alongside the app.
What's new in 1.6.0
Wave 5 — an AI Data Assistant:

AI Data Assistant (new page) — ask questions about your data in plain
English ("average sales by region", "top 10 by revenue", "rows where profit
< 0", "describe", "correlation") and a local, offline interpreter maps them
to pandas operations, returning a metric, table or chart. No external
service or API key required; the interpreter lives in a pure-pandas module
(datalens/assistant.py) shipped alongside the app.
What's new in 1.5.0
Wave 4 — a Custom Dashboard Builder:

Dashboard Builder (new page) — compose your own dashboard from eight
reusable widget types (KPI card, bar / line / pie / scatter chart,
histogram, data table, summary stats), arranged in a configurable 1–4 column
grid. Reorder or remove widgets, save and reload named layouts, and export /
import a layout as JSON.
What's new in 1.4.0
Wave 3 — multi-dataset workspace + a new Data Profiling page:

Dataset Workspace — save the current dataset under a name, then switch
between or delete saved datasets from the sidebar without re-uploading.
Data Profiling (new page) — an automated, ydata-style profile of every
column: inferred type, count, missingness, uniqueness, sample values,
numeric quantiles, top values for categoricals, a column-type distribution
chart, quality warnings (constants, near-unique ID columns, high-missing,
duplicates) and a downloadable CSV / Excel profile report.
What's new in 1.3.0
Wave 2B — upgraded the analysis & output sections (7–11):

Visualizations — new Violin plot type and a Chart Gallery (save named
charts as thumbnails, view, download or remove them).
Statistical Summary — user-selectable percentiles (1–99) and an
Automatic Statistical Insights table (skew direction, mean-vs-median shift,
IQR outlier count, tail weight).
Correlation Analysis — new Correlation Interpretation table that turns
each top relationship into a plain-language sentence (direction, strength,
multicollinearity warning).
Outlier Detection — box-plot visualization of the selected column with
outlier-bound reference lines (IQR limits or mean ± 3σ).
Report Generation — PDF reports now have custom section checkboxes
(overview / columns / statistics / missing values / chart) and can embed a
distribution chart image (via Kaleido).
What's new in 1.2.0
Wave 2A — upgraded the data-prep sections (2–6):

Data Preview — global cross-column search, show/hide columns and a
one-click CSV export of the current view.
Data Quality Overview — missing-values bar chart, data-type validation
(flags object columns that look numeric/date-like) and a unique-value
distribution / cardinality report.
Data Transformation Studio — new Mathematical Transformations panel
(log, square root, square, cube, absolute, reciprocal, z-score, min-max).
Data Cleaning — new Outlier Treatment panel (IQR 1.5× or Z-score |z|>3,
cap-to-bounds or remove rows).
Data Filtering — save / load / delete named filter presets.
What's new in 1.1.0
Multi-format upload — CSV, Excel (.xlsx/.xls), JSON, TSV, Parquet via a
cached reader (@st.cache_data).
Built-in sample datasets — Retail Sales, HR Attrition and Iris load with
one click, so every feature is demoable without a file.
Modern Dashboard — icon KPI cards with health chips, a visual dataset
health score, expanded automatic insights, two overview charts and recent
upload history.
Features — 18 sections
#	Section	What it does
1	Dashboard	New brand identity: SVG lens logo + dark cosmic sidebar + design-system widgets (v1.12.0); animated pure-CSS 3D welcome scene (rotating cube, orbit rings, data-bar equalizer); load a sample or upload CSV/Excel/JSON/TSV/Parquet; modern KPI cards, visual health score, smart insights, overview charts, upload history and preview.
2	Data Preview	Cross-column search, show/hide columns, column info table and CSV export of the current view.
3	Data Quality Overview	Quality score, column-wise missingness, duplicates, missing-values chart, type validation, unique-value distribution and a downloadable report.
4	Data Transformation Studio	Rename, change dtypes, calculated columns, drop columns and mathematical transforms (log/sqrt/standardize/min-max).
5	Data Cleaning	Missing values, duplicates, empty rows/columns, text cleaning and outlier treatment (IQR/Z-score, cap or remove).
6	Data Filtering	Text/numeric/date filters, AND/OR logic, live preview, export and saved filter presets.
7	Visualizations	Bar, line, area, scatter, pie, histogram, box and violin charts with palettes, labels, PNG export and a saved-chart gallery.
8	Statistical Summary	Descriptive stats, custom percentiles, distribution charts, column comparison and automatic statistical insights.
9	Correlation Analysis	Pearson / Spearman / Kendall matrices, heatmap, strongest pairs, strength classification, pair scatter with trendline and plain-language interpretation.
10	Outlier Detection	IQR / Z-score detection, per-column and cross-column analysis, box-plot visualization with bounds and record export.
11	Report Generation	CSV / Excel (multi-sheet) / PDF export with custom report sections and embedded distribution chart.
12	Data Profiling	Automated per-column profile (types, missingness, uniqueness, quantiles, top values), type chart, quality warnings and CSV/Excel report.
13	Dashboard Builder	Compose a custom dashboard from 8 reusable widget types in a configurable grid; save/load named layouts and export/import as JSON.
14	AI Data Assistant	Ask plain-English questions (average/sum/count by group, top N, filter, describe, correlation, distribution) and get a metric, table or chart via a local offline interpreter.
15	Predictive Analytics	Forecast a numeric column (linear / polynomial / moving-average trend with a ±1σ band), fit a two-column linear regression with R² and predict Y for a new X, and flag outliers via IQR (1.5×) or z-score (
16	Cluster Segmentation	K-means clustering (k-means++ init, pure numpy) on 2+ numeric columns with optional standardization; an elbow chart suggests k; results show a colored scatter with cluster centers, a per-cluster profile (mean + size), and a download of the dataset with a cluster-label column. Local numpy, no sklearn/API.
17	Dimensionality Reduction	PCA via eigendecomposition of the covariance matrix (pure numpy, deterministic) on 2+ numeric columns with optional standardization; scree chart with cumulative variance share, PC1 vs PC2 scatter (optionally colored by a low-cardinality column), explained-variance and loadings tables, and a download of the data with PC scores. Local numpy, no sklearn/API.
18	Scenario Lab	What-if modeling: write an arithmetic formula over dataset columns (safe ast-based interpreter — no eval, whitelisted operators and abs/min/max/round), shift any used column by a percent change, and compare base vs scenario via metrics, a stats table (mean/median/sum/min/max with change and % change), an overlaid distribution histogram, and a CSV download of per-row results. Division-by-zero rows become NaN and are flagged.
Quick start
Option A — install as a package (recommended)
bash
pip install -r requirements.txt      # or: pip install .
datalens                             # launches the dashboard at http://localhost:8501
Pass extra streamlit run flags after --:

bash
datalens -- --server.port 8502 --server.address 0.0.0.0
Option B — run the script directly
bash
pip install -r requirements.txt
streamlit run datalens/app.py
Option C — run without installing
bash
python -m datalens
Requires Python 3.10+ (developed on 3.12).

Project structure
text
datalens/
├── pyproject.toml          # PEP 621 metadata, deps, `datalens` CLI entry point
├── requirements.txt        # pinned runtime dependencies
├── README.md
├── LICENSE                 # MIT
├── Makefile                # install / run / test / build shortcuts
├── .streamlit/config.toml  # theme + server defaults
├── .gitignore
├── datalens/               # the installable package
│   ├── __init__.py         # version + APP_PATH
│   ├── __main__.py         # `python -m datalens`
│   ├── cli.py              # `datalens` console script
│   └── app.py              # the Streamlit dashboard (4072 lines, 11 pages)
└── tests/
    └── test_smoke.py       # import + parse + 11-page invariant
Development
bash
make dev      # install with the dev extras (pytest, build, twine)
make test     # run the smoke tests
make run      # launch the dashboard
make build    # build sdist + wheel into dist/
Smoke tests
The tests verify that the package imports, the bundled app.py parses as valid
Python, and the navigation invariant (exactly 11 page == branches, no
duplicates) holds. They do not require Streamlit to be installed, so they
run in any CI environment:

bash
pytest -q
Notes
All processing happens in memory; uploaded CSVs are never written to disk.
The dataset lives in st.session_state and persists across pages until a new
file is uploaded or the session ends.
The app body is intentionally kept as a single cohesive module (app.py) so
the top-to-bottom Streamlit execution model is preserved.