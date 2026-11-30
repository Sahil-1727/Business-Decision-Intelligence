"""Reusable, grain-aware analytics for the Olist public dataset."""
from pathlib import Path
import json
import numpy as np
import pandas as pd


def load_data(data_dir):
    root = Path(data_dir)
    def read(name):
        path = root / f"{name}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Required input is missing: {path}")
        return pd.read_csv(path)
    return {name: read(name) for name in ("orders", "order_items", "customers", "products", "sellers", "payments", "reviews", "category_translation")}


def assign_rfm_segments(customers):
    """Score RFM without quantile-splitting the highly tied order-count feature."""
    c=customers.copy()
    if c.empty:
        for name in ("R_score","F_score","M_score","rfm_score","rfm_segment"):
            c[name]=pd.Series(dtype="object")
        return c
    recency_pct=c.recency_days.rank(method="average",pct=True)
    monetary_pct=c.monetary_brl.rank(method="average",pct=True)
    c["R_score"]=(5-np.floor(recency_pct*5)).clip(1,5).astype(int)
    # Approximately 97% are single-order buyers: keep frequency discrete and interpretable.
    c["F_score"]=np.select([c.order_count.ge(3),c.order_count.eq(2)],[5,3],default=1).astype(int)
    c["M_score"]=(np.ceil(monetary_pct*5)).clip(1,5).astype(int)
    c["rfm_score"]=c.R_score+c.F_score+c.M_score
    high_value=c.monetary_brl.ge(c.monetary_brl.quantile(.80))
    recent=c.recency_days.le(c.recency_days.quantile(.25))
    active=c.recency_days.le(c.recency_days.quantile(.75))
    c["rfm_segment"]=np.select(
        [c.order_count.ge(2)&c.recency_days.le(c.recency_days.quantile(.50))&c.monetary_brl.ge(c.monetary_brl.quantile(.75)),
         c.order_count.ge(2)&active,
         ~active&high_value,
         c.order_count.eq(1)&recent&high_value,
         c.order_count.eq(1)&recent],
        ["Champions","Loyal Customers","High-Value Inactive Customers","Potential Loyal Customers","Recent Customers"],
        default="Low-Engagement Customers")
    return c


def build_analytics(data):
    orders, items = data["orders"].copy(), data["order_items"].copy()
    orders["order_purchase_timestamp"] = pd.to_datetime(orders["order_purchase_timestamp"], errors="coerce")
    for col in ("order_delivered_customer_date", "order_estimated_delivery_date"):
        orders[col] = pd.to_datetime(orders[col], errors="coerce")
    completed = orders[orders.order_status.eq("delivered")].copy()
    # Aggregate each source to its proper grain before joining; payment/review rows are not item rows.
    products = data["products"].merge(data["category_translation"], on="product_category_name", how="left")
    items = items.merge(products, on="product_id", how="left", validate="many_to_one")
    items = items.merge(data["sellers"], on="seller_id", how="left", validate="many_to_one")
    items = items.merge(orders[["order_id", "customer_id", "order_status", "order_purchase_timestamp"]], on="order_id", how="left", validate="many_to_one")
    items["category"] = items["product_category_name_english"].fillna(items["product_category_name"]).fillna("Unknown")
    sales = items[items.order_status.eq("delivered")].copy()
    sales["month"] = sales.order_purchase_timestamp.dt.to_period("M").astype(str)
    product = sales.groupby("product_id", dropna=False).agg(category=("category", "first"), seller_count=("seller_id", "nunique"), units=("order_item_id", "count"), sales_value_brl=("price", "sum"), avg_selling_price_brl=("price", "mean"), orders=("order_id", "nunique")).reset_index()
    product = product.sort_values("sales_value_brl", ascending=False)
    category = sales.groupby("category").agg(units=("order_item_id", "count"), products=("product_id", "nunique"), sales_value_brl=("price", "sum"), avg_selling_price_brl=("price", "mean"), orders=("order_id", "nunique")).reset_index().sort_values("sales_value_brl", ascending=False)
    monthly = sales.groupby("month").agg(product_sales_value_brl=("price", "sum"), units=("order_item_id", "count"), orders=("order_id", "nunique")).reset_index()
    category_monthly = sales.groupby(["month","category"]).agg(sales_value_brl=("price","sum"),units=("order_item_id","count"))
    months=sorted(sales.month.dropna().unique()); categories=sorted(sales.category.dropna().unique())
    category_monthly=category_monthly.reindex(pd.MultiIndex.from_product([months,categories],names=["month","category"]),fill_value=0).reset_index()
    category_monthly["growth_pct"]=category_monthly.groupby("category").sales_value_brl.pct_change().replace([np.inf,-np.inf],np.nan)*100
    for cat in categories:
        ids=category_monthly.index[category_monthly.category.eq(cat)]
        category_monthly.loc[ids[:2],"growth_pct"]=np.nan
        category_monthly.loc[ids[-1:],"growth_pct"]=np.nan
    # Compare complete calendar months only. Olist has incomplete first/last months.
    if len(monthly) > 2:
        monthly["growth_pct"] = monthly.product_sales_value_brl.pct_change() * 100
        # First comparison and end points are not full calendar months in this extract.
        monthly.loc[monthly.index[:2], "growth_pct"] = np.nan
        monthly.loc[monthly.index[-1], "growth_pct"] = np.nan
    else:
        monthly["growth_pct"] = np.nan
    product = product.assign(cumulative_sales_share=product.sales_value_brl.cumsum()/max(product.sales_value_brl.sum(), 1))
    product["sales_volume_segment"] = pd.qcut(product.units.rank(method="first"), 3, labels=["Low volume", "Mid volume", "High volume"])
    product["price_segment"] = pd.qcut(product.avg_selling_price_brl.rank(method="first"), 3, labels=["Lower price", "Mid price", "Higher price"])
    # Delivery metrics are computed once per delivered order, never weighted by item count.
    delivered = completed.dropna(subset=["order_delivered_customer_date", "order_estimated_delivery_date"]).copy()
    delivered["delivery_days"] = (delivered.order_delivered_customer_date-delivered.order_purchase_timestamp).dt.total_seconds()/86400
    delivered["delay_days"] = (delivered.order_delivered_customer_date-delivered.order_estimated_delivery_date).dt.total_seconds()/86400
    delivered["is_late"] = delivered.delay_days.gt(0)
    order_reviews = data["reviews"].groupby("order_id", as_index=False).agg(review_score=("review_score", "mean"), review_count=("review_id", "nunique"))
    comments = data["reviews"].copy()
    comments["review_comment_message"] = comments.review_comment_message.fillna("").astype(str)
    comments = comments[comments.review_comment_message.str.strip().ne("")]
    comments["comment_length"] = comments.review_comment_message.str.len()
    comments["score_group"] = np.where(comments.review_score.le(2), "Low score (1–2)", np.where(comments.review_score.ge(4), "High score (4–5)", "Neutral score (3)"))
    # Seller attributed order-level outcomes apply only where that seller shipped an item; not causal attribution.
    seller_orders = sales.groupby(["seller_id", "order_id"], as_index=False).agg(seller_sales_brl=("price", "sum"), item_count=("order_item_id", "count"))
    seller_orders = seller_orders.merge(delivered[["order_id", "delivery_days", "delay_days", "is_late"]], on="order_id", how="left", validate="many_to_one").merge(order_reviews, on="order_id", how="left", validate="many_to_one")
    seller = seller_orders.groupby("seller_id").agg(orders=("order_id", "nunique"), sales_value_brl=("seller_sales_brl", "sum"), avg_review_score=("review_score", "mean"), review_count=("review_score", "count"), late_delivery_rate=("is_late", "mean"), median_delivery_days=("delivery_days", "median")).reset_index()
    seller = seller.merge(data["sellers"], on="seller_id", how="left", validate="one_to_one")
    seller["review_score"] = seller.avg_review_score
    seller["performance_group"] = np.where(seller.orders >= 20, "Eligible for comparison", "Insufficient order volume")
    # Customer level RFM from delivered sales; customer_unique_id defines the person.
    customer_orders = completed.merge(data["customers"][["customer_id", "customer_unique_id", "customer_state"]], on="customer_id", how="left", validate="many_to_one")
    item_customer = sales.merge(data["customers"][["customer_id", "customer_unique_id", "customer_state"]], on="customer_id", how="left", validate="many_to_one")
    cust_money = item_customer.groupby("customer_unique_id").agg(monetary_brl=("price", "sum"), item_count=("order_item_id", "count")).reset_index()
    cust_orders = customer_orders.groupby("customer_unique_id").agg(order_count=("order_id", "nunique"), last_purchase=("order_purchase_timestamp", "max"), customer_state=("customer_state", "first")).reset_index()
    customers = cust_orders.merge(cust_money, on="customer_unique_id", how="left", validate="one_to_one")
    ref = completed.order_purchase_timestamp.max()
    customers["recency_days"] = (ref-customers.last_purchase).dt.days
    customers["average_order_value_brl"] = customers.monetary_brl/customers.order_count
    customers=assign_rfm_segments(customers)
    customers["segment"]=customers["rfm_segment"]
    # Order-level review KPIs and delivery satisfaction association are descriptive only.
    review_order = order_reviews.merge(orders[["order_id", "order_status", "order_purchase_timestamp"]], on="order_id", how="left", validate="one_to_one")
    delivery_review = delivered[["order_id", "delay_days"]].merge(order_reviews, on="order_id", how="left", validate="one_to_one")
    category_reviews = sales[["order_id", "category"]].drop_duplicates().merge(order_reviews, on="order_id", how="left", validate="many_to_one").groupby("category").agg(avg_review_score=("review_score", "mean"), review_count=("review_score", "count")).reset_index()
    seller_review = seller_orders.groupby("seller_id").agg(avg_review_score=("review_score", "mean"), review_count=("review_score", "count")).reset_index()
    state_delivery = delivered.merge(data["customers"][["customer_id", "customer_state"]], on="customer_id", how="left", validate="many_to_one").groupby("customer_state").agg(orders=("order_id", "nunique"), late_delivery_rate=("is_late", "mean"), median_delivery_days=("delivery_days", "median")).reset_index()
    # KPI sums are product sales value; customer payments include freight/installments and are separate.
    payment_totals = data["payments"].groupby("order_id", as_index=False).payment_value.sum()
    eligible_ids = set(completed.order_id)
    payment_total = payment_totals[payment_totals.order_id.isin(eligible_ids)].payment_value.sum()
    kpis = {"dataset_start": str(orders.order_purchase_timestamp.min().date()), "dataset_end": str(orders.order_purchase_timestamp.max().date()), "customers": int(customers.customer_unique_id.nunique()), "orders": int(len(completed)), "product_sales_value_brl": float(sales.price.sum()), "customer_payments_brl": float(payment_total), "average_order_value_brl": float(sales.groupby("order_id").price.sum().mean()), "repeat_customer_rate": float(customers.order_count.gt(1).mean()), "average_review_score": float(order_reviews.review_score.mean()), "late_delivery_rate": float(delivered.is_late.mean()), "delivery_orders": int(len(delivered)), "review_count": int(order_reviews.review_score.count())}
    satisfaction=delivery_review.groupby(delivery_review.delay_days.gt(0)).agg(avg_review_score=("review_score","mean"),orders=("order_id","nunique")).reset_index().rename(columns={"delay_days":"late"})
    satisfaction["delivery_group"]=np.where(satisfaction.iloc[:,0],"Late","On time")
    return {"kpis": kpis, "products": product, "categories": category, "monthly": monthly, "category_monthly":category_monthly, "sellers": seller, "customers": customers, "delivery": delivered, "state_delivery": state_delivery, "reviews": review_order, "delivery_reviews": delivery_review, "delivery_satisfaction":satisfaction, "seller_orders": seller_orders, "comments": comments, "category_reviews": category_reviews, "seller_reviews": seller_review}


def build_recommendations(a):
    recs=[]
    late=a["kpis"]["late_delivery_rate"]
    if late > .08:
        recs.append(dict(type="descriptive", priority="High", area="Delivery", affected="Delivered orders", problem="A material share of delivered orders arrived after the estimate.", evidence=f"{late:.1%} late across {a['kpis']['delivery_orders']:,} order-level observations.", action="Review carrier and regional handoff performance; prioritize areas with repeated delays.", limitation="Observed association does not identify which party caused the delay."))
    for _,r in a["sellers"].query("orders >= 20 and late_delivery_rate > 0.15").nlargest(10,"orders").iterrows():
        recs.append(dict(type="rule_based",priority="Medium",area="Seller operations",affected=str(r.seller_id),problem="Seller fulfilled orders have an elevated late-delivery rate.",evidence=f"{r.orders:.0f} orders; {r.late_delivery_rate:.1%} late.",action="Investigate seller dispatch handoffs together with carrier and destination data.",limitation="Delay is shared across seller, carrier, and other operational factors."))
    if a["kpis"]["average_review_score"] < 4:
        recs.append(dict(type="descriptive",priority="High",area="Customer voice",affected="Reviewed orders",problem="Average review scores indicate an opportunity to investigate customer experience.",evidence=f"Mean score {a['kpis']['average_review_score']:.2f}/5 from {a['kpis']['review_count']:,} reviews.",action="Review low-score comments and segment recurring issues by category, seller, and delivery experience.",limitation="Reviews are a non-random sample of customers."))
    for _,r in a["categories"].nsmallest(5,"sales_value_brl").iterrows():
        recs.append(dict(type="rule_based",priority="Low",area="Category",affected=str(r.category),problem="Category has comparatively low historical product sales value.",evidence=f"{r.sales_value_brl:,.2f} BRL product sales value across {r.units:,.0f} units.",action="Check assortment, availability, and category maturity before changing merchandising.",limitation="Historical sales value is not profit and low totals can reflect small assortment."))
    recent=a["category_monthly"].dropna(subset=["growth_pct"]).sort_values("month").groupby("category").tail(1)
    for _,r in recent[recent.growth_pct.le(-25)].nsmallest(5,"growth_pct").iterrows():
        recs.append(dict(type="rule_based",priority="Medium",area="Category trend",affected=str(r.category),problem="Category sales value fell sharply in the latest complete comparison month.",evidence=f"{r.month}: {r.growth_pct:.1f}% versus the prior calendar month.",action="Check stock availability, assortment changes, and promotions before adjusting merchandising.",limitation="Monthly sales are volatile and do not establish a cause; the edge incomplete months are excluded."))
    if "rfm_segment" in a["customers"]:
        segment_counts=a["customers"].groupby("rfm_segment").agg(customers=("customer_unique_id","nunique"),mean_spend_brl=("monetary_brl","mean"),mean_recency_days=("recency_days","mean"))
        segment_actions={"Champions":"Recognize loyal high-value customers and test exclusive early access.","Loyal Customers":"Encourage another purchase with relevant cross-category recommendations.","High-Value Inactive Customers":"Review a personalized win-back message for historically high-spend customers.","Potential Loyal Customers":"Test a low-friction second-purchase incentive for recent higher-spend customers.","Recent Customers":"Support onboarding and collect feedback after the first purchase.","Low-Engagement Customers":"Use low-cost communications and monitor engagement before increasing incentives."}
        for label,row in segment_counts.iterrows():
            if label in segment_actions:
                recs.append(dict(type="descriptive",priority="Medium" if label in ("High-Value Inactive Customers","Champions") else "Low",area="Customer RFM",affected=label,problem=f"{int(row.customers):,} customers fall into the {label} group.",evidence=f"Mean observed product spend R${row.mean_spend_brl:,.2f}; mean recency {row.mean_recency_days:.0f} days.",action=segment_actions[label],limitation="Segments are retrospective and based on an observation window ending in 2018; the labels do not predict response or prove customer intent."))
    if "kmeans_cluster" in a["customers"]:
        clustered=a["customers"].groupby("kmeans_cluster").agg(customers=("customer_unique_id","nunique"),mean_spend_brl=("monetary_brl","mean"),mean_recency_days=("recency_days","mean"),mean_orders=("order_count","mean"))
        for cluster,row in clustered.iterrows():
            recs.append(dict(type="descriptive",priority="Low",area="Customer cluster",affected=f"Cluster {int(cluster)}",problem=f"{int(row.customers):,} customers share a similar historical RFM profile.",evidence=f"Mean spend R${row.mean_spend_brl:,.2f}, mean orders {row.mean_orders:.2f}, mean recency {row.mean_recency_days:.0f} days.",action="Compare this cluster's engagement with the rule-based RFM group before designing a small test.",limitation="Unsupervised cluster membership is descriptive; it does not predict response or establish a cause."))
    if not recs:
        recs.append(dict(type="descriptive",priority="Low",area="Monitoring",affected="Business overview",problem="No configured threshold was crossed in the current historical snapshot.",evidence=f"{a['kpis']['orders']:,} delivered orders analyzed.",action="Continue monitoring monthly trends and review cohorts as newer data becomes available.",limitation="The dataset ends in 2018 and does not represent live operations."))
    for rec in recs:
        rec["title"]=f"{rec['area']}: {rec['affected']}"
    return recs


def write_outputs(analytics, output_dir):
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    for key in ("products","categories","monthly","category_monthly","sellers","customers","state_delivery","reviews","delivery_reviews","delivery_satisfaction","comments","category_reviews","seller_reviews"):
        analytics[key].to_csv(out/f"{key}_performance.csv" if key in ("products","categories","sellers") else out/f"{key}.csv",index=False)
    payload={"kpis":analytics["kpis"],"recommendations":build_recommendations(analytics)}
    (out/"dashboard_summary.json").write_text(json.dumps(payload,indent=2,default=str))
