# Ecommerce Intelligence

A historical business intelligence application built on the Olist Brazilian e-commerce public dataset. It answers **what happened**, highlights **where to investigate**, and offers **evidence-backed next steps**. The dashboard displays monetary values in Indian rupees (INR) while preserving the source and analytical API values in Brazilian reals (BRL). This is a portfolio application, not a live or production-validated decision system.

## Dataset and scope

The local raw and processed CSVs are the Olist public dataset. The observed order period is **2016-09-04 through 2018-10-17**. The application labels this historical period in the UI. Raw data is excluded from Git.

Analytics count only delivered orders for fulfilled sales and delivery analysis. Customer identity is `customer_unique_id`. Item prices are **product sales value**; freight is distinct, and summed payment values are shown separately. The dashboard converts BRL values using a fixed approximate mid-market rate of **1 BRL = ₹16.72** (checked 30 Nov 2026); it is a display conversion, not historical FX accounting. Raw analytics and API field names/values remain BRL. No product costs are available, so the project does not calculate profit or margins. Review scores and delivery observations are descriptive, and seller delay outcomes are not attributed to seller causation.

**Technology:** Python, pandas, NumPy, Flask, SQLAlchemy, PostgreSQL, scikit-learn, Joblib, Plotly.js, Bootstrap, pytest, and Jupyter.

## Architecture

```mermaid
flowchart LR
  A[Olist CSV tables] --> B[Reusable analytics pipeline]
  B --> C[Processed analytics tables and summary]
  C --> D[Flask JSON API]
  D --> E[Responsive dashboard]
  A --> F[Chronological repeat purchase experiment]
  F --> G[Joblib pipeline and metrics]
  A --> H[(Optional PostgreSQL source tables)]
```

The reusable logic lives in `src/analytics/engine.py`; notebooks are educational entry points. Analytics are generated offline and served from files, so HTTP requests do not train models. PostgreSQL is optional; the Flask dashboard runs without it.

## Implemented modules

- **Product and revenue:** product/category sales value, units, average selling price, monthly trends, partial-month growth handling, sales concentration and product unit/price segments.
- **Delivery and seller:** order-grain delivery duration and delay, late rates by state, seller sales/review/delivery metrics, 20-order comparison threshold.
- **Customer voice:** order-level review distribution and trend, category ratings, Portuguese-compatible exploratory word counts for review comments. Word counts are not a sentiment model.
- **Customers:** delivered-order customer features keyed by `customer_unique_id`, percentile/discrete RFM scoring and six rule-based segments. K-Means compares K=2–6 after clipping/log scaling, measures silhouette and seed stability, and profiles clusters.
- **Repeat purchase ML experiment:** one customer per held-out 2017-09 snapshot, 180-day next-purchase target, pre-snapshot-only features, logistic regression, random forest and histogram gradient boosting compared with a prevalence baseline. Selection, calibration and threshold choice use validation data only.
- **Operational prediction experiments:** checkout-time late-delivery risk and order-level low-review risk use chronological splits, validation-selected/calibrated models, held-out metrics, PR curves, confusion matrices, Brier scores and permutation importance. The delivery model is historical-demo-only; dissatisfaction is exploratory-only.
- **Decision engine:** descriptive and rule-based recommendations with priority, evidence, affected entity, action, and limitations. No financial outcome is invented.
- **Dashboard:** branded Ecommerce Intelligence interface with executive overview, customers, products/revenue, sellers, delivery, customer voice, recommendations, and INR display conversion; charts and tables use generated local analytics outputs.

## Data and methods

The pipeline aggregates order payments and reviews to order grain before combination, and aggregates item prices only over delivered items. Delivery metrics use one observation per delivered order. A delivered order with missing dates is omitted from delay rates. Monthly growth excludes the first two and final boundary months because comparisons involve incomplete calendar months. Seller ranking is explicitly qualified by a 20-order minimum. Customer segments are descriptive; K-Means is not forced on this strongly single-order population.

Repeat purchase target: at least one delivered order during the 180 days following a snapshot. Features use only history before the snapshot. A single 2017-09-01 held-out cohort has 21,665 customers and 1.63% prevalence. The validation-selected histogram gradient boosting model achieved test PR-AUC **0.0180**, ROC-AUC **0.521**, and precision-at-top-1% **2.76%** (1.69× prevalence); this is too weak for operational targeting. The thresholded test precision was 1.73% at 28.5% recall. The model is not recommended for targeting, and no repeat in the window does not mean confirmed churn.

The K-Means solution selected K=2 (silhouette 0.729, median pairwise seed ARI 1.0). It separates a small repeat/high-spend group from the mostly single-order group; RFM segments retain the more interpretable customer labels. RFM group counts are recorded in `data/processed/analytics/customers.csv`.

The checkout-time delivery model achieved test PR-AUC **0.132** versus **0.088** prevalence and ROC-AUC **0.628**, but at its validation-selected threshold it generated **29,376 false alerts** against 3,432 true alerts. This is a historical dashboard demonstration only, not a service intervention recommendation. The dissatisfaction model achieved PR-AUC **0.199** versus **0.123** prevalence, but ROC-AUC **0.599** and is marked exploratory-only. Both targets inherit limits from historical operations; review outcomes are observed only for reviewed orders. Reports in `models/` include split definitions, candidate validation results, test metrics and permutation importance. No financial benefit or causality is inferred.

## Database

`database/schema.sql` describes PostgreSQL source and analytical tables with keys, checks, and indexes. The app supports explicit `DATA_BACKEND=file` (default) and `DATA_BACKEND=postgres` modes. PostgreSQL mode serves API queries from the database and returns a clear 503 if unavailable; it never silently falls back to CSV. The loader intentionally accepts only a local host and a database named exactly `olist_bdi`.

## REST API

All API responses are JSON. Analytics endpoints return HTTP 503 with a setup instruction before the pipeline has generated outputs.

| Endpoint | Description |
|---|---|
| `GET /api/health` | Health and analytics-ready status |
| `GET /api/overview` | Dataset period, business KPIs and recommendations |
| `GET /api/recommendations` | Evidence, priority, action and limitations |
| `GET /api/customers/segments` | Customer group profiles |
| `GET /api/customers/geography` | Customer count and repeat rate by state |
| `GET /api/customers?page=1&page_size=25&segment=...&sort=-monetary_brl` | Search/filter/sort/paginated customer rows |
| `GET /api/customers/{customer_unique_id}` | One customer profile |
| `GET /api/products` | Paginated product results; filters `category`, sort `sales_value_brl`, `units`, `avg_selling_price_brl` |
| `GET /api/categories` | Paginated category performance |
| `GET /api/revenue/monthly` | Month-level product sales value and growth |
| `GET /api/revenue/categories/monthly` | Category sales and volume by month |
| `GET /api/sellers` | Seller results; filter by state and performance group |
| `GET /api/delivery` | Delivery metrics by customer state |
| `GET /api/delivery/satisfaction` | Descriptive review scores for on-time/late orders |
| `GET /api/reviews` | Review distribution, mean, and monthly trend |
| `GET /api/reviews/categories` | Review score by category |
| `GET /api/reviews/comments` | Portuguese-oriented common word counts by review score group |
| `GET /api/ml` | Repeat-purchase experiment report |
| `GET /api/customers/clusters` | K-Means profiles, diagnostics and PCA sample |
| `GET /api/ml/delivery_delay` | Delivery model report |
| `GET /api/ml/review_dissatisfaction` | Review dissatisfaction report |

Paginated endpoints accept `page`, `page_size` (1–100), supported filters, and supported `sort` fields. Invalid sort fields or integer parameters return HTTP 400.

## Install and run locally

Use Python 3.10+ and a project virtual environment. The current workspace already has its processed CSVs.

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/run_analytics.py
python scripts/run_ml_experiments.py
python run.py
```

Open `http://127.0.0.1:5000`. Analytics are written under `data/processed/analytics/`; the optional experiment report and model go under `models/`. This historical dataset is intentionally not committed; place the original Olist source tables under `data/raw/`, then run the cleaning/integration notebooks to create expected `data/processed/*.csv` inputs before running the pipeline.

### PostgreSQL setup

Create a local PostgreSQL database, run analytics first, then configure the URL in your shell (never commit `.env`):

```bash
export DATABASE_URL='postgresql+psycopg://user:password@localhost:5432/olist_bdi'
```

Create a local database named `olist_bdi`, then set `DATABASE_URL` to its connection string. Run `python scripts/load_database.py` to create the schema and transactionally refresh source and analytics tables, then launch with `DATA_BACKEND=postgres python run.py`. The loader replaces data only in that named local database. Set `DATA_BACKEND=file` for the CSV backend. Never commit credentials.

### Tests

```bash
pytest -q
```

The test suite covers analytics grain and edge cases, RFM ties, ML feature leakage, decision-engine gating, non-finite values in API JSON, file/SQLite API behavior, pagination and sorting. Final run: **13 passed**. All six original and six added notebooks were executed successfully. PostgreSQL mode was loaded into an isolated local `olist_bdi` database; all 20 API routes returned HTTP 200 and its KPI response reported 93,358 customers and 96,478 delivered orders. Visual browser E2E could not be run because the CUA browser host was unavailable in this session.

## Notebook guide

The original notebooks (`01_dataset_understanding` through `06_customer_intelligence`) are preserved. New notebooks:

- `07_product_revenue_intelligence.ipynb`
- `08_delivery_seller_review_intelligence.ipynb`
- `09_machine_learning_experiments.ipynb`
- `10_customer_rfm_and_kmeans.ipynb`
- `11_delivery_delay_prediction.ipynb`
- `12_review_dissatisfaction_prediction.ipynb`

Run in order after installing dependencies and generating processed data. The newer notebooks call reusable code so notebook and application analytics share logic. Existing notebook outputs may reflect earlier calculations; re-run them after pipeline changes.

## Deployment and limitations

For a WSGI deployment, use the included `Procfile` and `gunicorn.conf.py`; configure `DATA_BACKEND` explicitly, provide the database URL for PostgreSQL mode, and package analytics/model artifacts through the build or persistent artifact storage. `GET /api/health` is the health check. Analytics and model training do not run during HTTP startup. No secrets are embedded and no public deployment has been performed. Frontend Bootstrap and Plotly are loaded from public CDNs. The dataset is historical, comments are predominantly Portuguese, review selection is biased, and correlation does not establish cause. Revalidate on current first-party data before operational use.
