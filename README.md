# Ecommerce Intelligence

A full-stack business intelligence and machine learning project built on the [Olist Brazilian E-Commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce). It turns historical order data into a Flask API and an interactive dashboard for customer, product, revenue, seller, delivery, and review analysis.

The dashboard is branded **Ecommerce Intelligence** and displays money in INR. The source data and API retain BRL values; the dashboard converts them at a fixed approximate rate of **1 BRL = ₹16.72**, checked on 30 Nov 2026 ([Xe mid-market rate](https://www.xe.com/en-us/currencyconverter/convert/?Amount=1&From=BRL&To=INR)). This is a presentation conversion, not a historical exchange-rate calculation. To change it, update `BRL_TO_INR` in `app/static/dashboard.js` and the matching rate badge in `app/templates/index.html`.

## What the project does

- **Business dashboard:** eight sections for executive KPIs, customers, products and revenue, sellers, delivery, reviews, machine learning, and recommendations.
- **Customer intelligence:** six rule-based RFM segments plus a K-Means comparison with cluster profiles and a PCA view. Recency and monetary scores use rank-based quintiles; frequency uses discrete scores because about 97% of customers have one delivered order.
- **Product and revenue:** category and product sales, monthly trends, unit and price groups, and sales concentration. Product prices, freight, and payment totals remain distinct.
- **Operations and customer voice:** order-level delivery performance, seller summaries, review distributions, category ratings, and exploratory review-comment terms.
- **Predictive experiments:** temporally evaluated repeat purchase, delivery delay, and low review-score models. Reports include model comparisons, PR-AUC, ROC-AUC, calibration, confusion matrices, and permutation importance.
- **Decision engine:** evidence-backed descriptive and rule-based recommendations, plus a clearly labelled retrospective delivery-model demonstration.
- **Database option:** file-backed API by default or explicitly selected PostgreSQL mode, with server-side filtering, sorting, and pagination.

**Stack:** Python, pandas, NumPy, scikit-learn, Flask, SQLAlchemy, PostgreSQL, HTML/CSS, Plotly.js, Bootstrap, Jupyter, Matplotlib, Seaborn, Joblib, and pytest.

## Architecture

```mermaid
flowchart LR
    A[Olist source CSVs] --> B[Preparation notebooks 01–05]
    B --> C[Processed business tables]
    C --> D[Analytics and ML scripts]
    D --> E[CSV and model artifacts]
    D --> F[(Optional PostgreSQL)]
    E --> G[Flask JSON API]
    F --> G
    G --> H[Plotly dashboard]
```

Analytics and model training run offline. The web app loads generated outputs when it starts; requests do not train models. `DATA_BACKEND=file` reads the generated local analytics files. `DATA_BACKEND=postgres` queries PostgreSQL and returns an error if the database is unavailable; it does not silently switch to files.

## Data preparation

The observed Olist order period is **4 Sep 2016–17 Oct 2018**. Raw and processed datasets are not included in this repository. Download the CSV archive from [Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce). From the repository root, create the input folders and extract the files into `data/raw/`:

```bash
mkdir -p data/raw data/processed
```

Then run notebooks 01–05 in order. They create the cleaned and integrated inputs under `data/processed/`.

The preparation notebooks expect the original filenames, including:

- `olist_customers_dataset.csv`
- `olist_orders_dataset.csv`
- `olist_order_items_dataset.csv`
- `olist_order_payments_dataset.csv`
- `olist_order_reviews_dataset.csv`
- `olist_products_dataset.csv`
- `olist_sellers_dataset.csv`
- `olist_geolocation_dataset.csv`
- `product_category_name_translation.csv`

Orders, items, payments, and reviews have different row grains. The analytics pipeline aggregates them before joining so item counts do not multiply order-level payment or review values. Fulfilled-sales and delivery analysis use delivered orders. The source has no product costs, so the project reports sales value rather than profit or margin.

## Machine learning methodology and results

All supervised models use chronological train/validation/test splits. Repeat-purchase training uses snapshots before June 2017, validation uses June–August 2017, and test uses one 1 Sep 2017 cohort with complete 180-day outcomes. Delivery and review experiments train before Jan 2018, validate on Jan–Feb 2018, and test from Mar 2018 onward. Preprocessing is fitted on training data; model selection, calibration, and thresholds use validation data. Final figures below are from the held-out test sets.

Repeat-purchase candidates are Logistic Regression, Random Forest, and HistGradientBoosting. Delivery and review candidates are Dummy, Logistic Regression, Random Forest, Gradient Boosting, and HistGradientBoosting.

| Experiment | Features available at prediction time | Selected model | Test results | Use in the app |
|---|---|---|---|---|
| Repeat purchase within 180 days | `order_count`, `recency_days`, `monetary_brl`, `customer_tenure_days` | HistGradientBoosting | Prevalence 1.63%; PR-AUC 0.0180 vs 0.0163 baseline; ROC-AUC 0.521; threshold precision 1.73%, recall 28.5%; top-1% precision 2.76% | Experiment only; too little lift for targeting |
| Delivery later than estimate | `customer_state`, `seller_state`, `category`, `item_count`, `seller_count`, `product_value_brl`, `freight_brl`, `mean_weight_g`, `estimated_days`, `purchase_weekday`, `purchase_month` | Logistic Regression | Prevalence 8.77%; PR-AUC 0.132 vs 0.088 baseline; ROC-AUC 0.628; precision 9.63%, recall 91.2%; 29,376 false alerts and 3,129 true alerts | Retrospective dashboard demonstration; no automated intervention |
| Review score 1–2 | Same 11 checkout-time features as the delivery model; review information excluded | Logistic Regression | Prevalence 12.29%; PR-AUC 0.199 vs 0.123 baseline; ROC-AUC 0.599; precision 13.5%, recall 79.6% | Exploratory only; reviews are a selective sample |
| Customer grouping | Recency, order count, monetary value | K-Means, K=2 | Silhouette 0.729; median seed ARI 1.0 | Descriptive comparison alongside interpretable RFM labels |

The repeat-purchase experiment uses one held-out customer cohort with complete 180-day outcomes. The delivery model predicts at checkout and excludes actual delivery outcomes. The review model is framed before review submission and excludes review score/text. These are historical experiments, not proof of future performance or business impact. A missing repeat purchase does not establish churn; correlations and feature importance do not establish causes.

## Run locally

Use Python 3.10 or newer. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

After downloading and preparing the Olist CSVs as described above, generate analytics and model reports:

```bash
cd notebooks
jupyter notebook
```

Run notebooks 01–05 in order. Stop Jupyter with `Ctrl+C`, then return to the repository root with `cd ..`. If you already have the processed Olist CSVs, skip this notebook preparation step.

Generate analytics and model reports:

```bash
python scripts/run_analytics.py
python scripts/run_ml_experiments.py
```

Start the dashboard:

```bash
python run.py
```

Open <http://127.0.0.1:5000>. Stop the server with `Ctrl+C` in its terminal. Analytics are saved under `data/processed/analytics/`; model pipelines and reports are saved under `models/`.

After analytics and ML reports exist, the exploratory notebooks 06–12 can be run from `notebooks/`. Notebooks 10–12 use the generated analytics/model reports.

## PostgreSQL mode (optional)

The default file mode needs no database. For a local PostgreSQL installation, create a database named `olist_bdi`, then configure `DATABASE_URL` in your shell. The loader accepts only localhost and that exact database name.

```bash
createdb olist_bdi
export DATABASE_URL='postgresql+psycopg://USER:PASSWORD@localhost:5432/olist_bdi'
python scripts/load_database.py
DATA_BACKEND=postgres python run.py
```

Never commit real credentials. `.env.example` contains placeholders only. The loader transactionally refreshes source and analytical tables in the local database.

## API

All routes are under `/api`; pagination supports `page` and `page_size` (maximum 100), with route-specific filters and sort fields.

| Endpoint | Purpose |
|---|---|
| `/api/health`, `/api/overview`, `/api/recommendations` | Health, KPIs, and recommendations |
| `/api/customers`, `/api/customers/<id>`, `/api/customers/segments`, `/api/customers/geography`, `/api/customers/clusters` | Customer records, segments, geography, and clusters |
| `/api/products`, `/api/categories`, `/api/revenue/monthly`, `/api/revenue/categories/monthly` | Product, category, and time-series sales |
| `/api/sellers`, `/api/delivery`, `/api/delivery/satisfaction` | Seller and delivery analysis |
| `/api/reviews`, `/api/reviews/categories`, `/api/reviews/comments` | Review summaries and exploratory terms |
| `/api/ml`, `/api/ml/delivery_delay`, `/api/ml/review_dissatisfaction` | Model reports and evaluation results |

Monetary API fields and sort keys are in BRL (for example, `sales_value_brl`); INR conversion is applied by the dashboard.

## Notebooks and code map

| Path | Contents |
|---|---|
| `notebooks/01`–`05` | Data understanding, cleaning, integration, EDA, and feature engineering |
| `notebooks/06` | Initial customer intelligence analysis |
| `notebooks/07`–`08` | Product/revenue and delivery/seller/review analysis |
| `notebooks/09` | Repeat-purchase model experiment |
| `notebooks/10` | RFM and K-Means customer segmentation |
| `notebooks/11`–`12` | Delivery-delay and review-dissatisfaction model reports |
| `src/analytics/engine.py` | Reusable analytics and recommendations |
| `src/machine_learning/` | Customer clustering and supervised model pipelines |
| `src/decision_engine/` | Recommendation synchronization and model gating |
| `app/` | Flask API, database access, templates, and dashboard assets |
| `database/schema.sql`, `scripts/load_database.py` | PostgreSQL schema and guarded local loader |
| `tests/` | Unit and API integration tests |

## Verification and deployment

Run the automated tests with:

```bash
pytest -q
```

The current suite has **13 passing tests**. The notebooks were executed, and PostgreSQL mode was smoke-tested against a local database with all 20 API routes returning HTTP 200. Browser end-to-end testing is not automated in this repository.

A Gunicorn entry point and configuration are included (`run:app`, `Procfile`, `gunicorn.conf.py`). No public deployment is configured. The app requires generated analytics artifacts or a loaded database before it can display project data.
