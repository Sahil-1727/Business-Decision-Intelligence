# Business Decision Intelligence Engine: Project Learning Guide

This guide follows the project from raw business questions to an API-backed dashboard. It is designed to help you explain the decisions, assumptions, and limits behind the work in a code review or interview.

## 1. Start with business questions

The engine turns Olist order, item, payment, product, seller, customer, delivery, and review records into answers to questions such as:

- What product sales were observed, and how did they change by month and category?
- Which customers have repeat or high-value histories?
- Where do delivery delays and low reviews appear together?
- Which seller comparisons have enough observations to be meaningful?
- Do predictive models add enough signal to justify business attention?

First identify each table's grain. Orders, order items, payments, reviews, customers, and products have different row counts. Joining them directly can multiply order values. The analytics engine aggregates each one to a compatible grain before combining them.

## 2. Explore and prepare the data

Notebooks 01–05 introduce the source tables, quality issues, joins, exploratory summaries, and customer feature construction. Notebook 06 presents customer intelligence. The reusable implementation is in `src/analytics/engine.py`; notebooks call that implementation so their results match the application.

Key choices to explain:

- Delivered orders define fulfilled sales and delivery analyses; cancellations are not counted as delivered sales.
- `customer_unique_id` is used for customer identity because order-level customer IDs can change between purchases.
- Product item prices, freight, and payment totals are kept distinct. The source does not provide costs, so this project does not claim profit or margin.
- Missing delivery dates are omitted from delivery-rate denominators.
- Month-on-month growth excludes incomplete boundary months.
- Seller comparisons use a minimum-order threshold and remain descriptive, not causal.

## 3. Build decision-ready analytics

The engine writes normalized analytical CSVs and a KPI/recommendation summary under `data/processed/analytics/`. Product, seller, delivery, review, and customer calculations are kept reusable and offline: web requests read existing outputs and do not retrain models.

The recommendation layer adds evidence, affected entity, suggested action, priority, and a limitation. Recommendations are investigation prompts rather than claims about causal impact or guaranteed financial benefit.

## 4. Segment customers

RFM stands for recency, frequency, and monetary value. Recency and monetary scores use ranks; frequency uses discrete values because almost all customers have one delivered order and tied percentile ranks would otherwise collapse useful distinctions. Six rules map those scores into interpretable groups.

K-Means provides a second, exploratory view. It uses recency, order count, and product sales value; clips extreme tails, log-transforms skewed features, and standardizes before distance-based clustering. It compares K=2–6, samples for silhouette computation, checks cluster sizes and repeated-seed adjusted Rand index, and reports profiles plus a two-dimensional PCA projection. For this dataset, K=2 had silhouette 0.729 and median seed ARI 1.0. A stable cluster is not automatically an actionable marketing segment; the RFM labels remain easier to communicate.

## 5. Evaluate repeat purchase

The target is at least one delivered purchase during the 180 days after a customer snapshot. Features contain only information available before that snapshot. A single September 2017 cohort is held out so each customer is counted once; earlier data is split chronologically into training and validation cohorts. Validation chooses the model, calibration, and threshold. Test data estimates performance once.

Held-out prevalence was 1.63%. The selected histogram gradient boosting model reached PR-AUC 0.0180 and ROC-AUC 0.521. Selecting the top 1% gives 2.76% precision, 1.69 times prevalence. At the chosen threshold, test precision was 1.73% and recall was 28.5%. This weak signal does not support operational targeting. No repeat during the observation window is not proof that a customer has churned.

## 6. Evaluate operational predictions

Notebook 11 predicts whether a delivered order was late using information available at checkout. Actual delivery dates, post-purchase statuses, and review data are excluded from predictors. Chronological training, validation, and test periods prevent random mixing of future records into training. The selected model's test PR-AUC was 0.132 versus 0.088 prevalence, with ROC-AUC 0.628. Its chosen threshold produced 29,376 false alerts and 3,129 true positives (plus 303 missed positives), so the model is labelled historical-demo-only and does not drive automated action.

Notebook 12 predicts a low score (1–2) among reviewed orders from checkout-time fields. This is an exploratory post-delivery/pre-review framing; it cannot predict whether a customer will submit a review. The held-out PR-AUC was 0.199 versus 0.123 prevalence, but ROC-AUC was 0.599. Review submission is selective, and the results do not justify automated interventions.

For both experiments, reports contain validation comparisons, held-out precision-recall curves, confusion matrices, Brier scores, and test permutation importance. Permutation importance shows which fields affect predictive performance in this sample; it does not show causes. Model selection and threshold decisions use validation only.

## 7. Serve data and insights

Flask routes provide JSON endpoints for KPIs, paginated customer/product/category/seller rows, delivery and reviews, segmentation, recommendations, and model reports. Pagination, sort keys, and filters are constrained to known columns. The dashboard renders charts and tables from the same API.

`DATA_BACKEND=file` (default) reads generated CSV/JSON artifacts. `DATA_BACKEND=postgres` uses SQLAlchemy to query PostgreSQL and returns an explicit service error when the database is unavailable; it does not silently fall back to files. `scripts/load_database.py` loads the source and analytical tables transactionally and is guarded to accept only a local host and a database named `olist_bdi`.

## 8. Run the project

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_analytics.py
python scripts/run_ml_experiments.py
pytest -q
python run.py
```

Open `http://127.0.0.1:5000`. For PostgreSQL, create a local database named `olist_bdi`, set `DATABASE_URL`, run `python scripts/load_database.py`, then launch with `DATA_BACKEND=postgres python run.py`. The original Olist source data is not committed; provide it under `data/raw/` and run the cleaning/integration notebooks if the processed input files are absent.

## 9. Interview practice

1. **How did you avoid inflated revenue after joining order items, payments, and reviews?** Explain the grain of each table and why you aggregate before joining.
2. **Why use PR-AUC for the predictive experiments?** The positive classes are rare, so precision-recall behavior is more informative than accuracy alone; compare it with the prevalence baseline.
3. **How did you prevent leakage?** State the prediction point, list excluded future fields, and describe chronological train/validation/test windows.
4. **Why did you reject a model that beat baseline PR-AUC?** Explain alert burden, precision, discrimination, review selection bias, and the cost of acting on false alerts.
5. **What does model calibration do, and where was it fit?** Calibration maps scores to probabilities and was fit using validation predictions without using the test set.
6. **How would you improve the repeat-purchase experiment?** Get more recent first-party history, define contact capacity and intervention costs, evaluate stronger temporal cohorts, and run a randomized holdout before attributing incremental lift.
7. **What do permutation importance and K-Means tell you?** They describe predictive dependence and geometric structure in these features; neither establishes causality or business value.
8. **How would you deploy this safely?** Version data, code, and artifacts together; monitor drift and calibration; retain a rollback path; use explicit backend configuration; and require prospective validation before enabling automated decisions.

## 10. Suggested next work

Use fresher first-party data, measure the operational cost of alerts, test interventions with a controlled design, and evaluate temporal stability across multiple cohorts. Add artifact versioning and monitoring before production use. Any production decision should be reviewed against privacy, fairness, and business policy requirements for the actual data and use case.
