"""Idempotently synchronize processed CSV tables into PostgreSQL."""
import os
import json
import re
import uuid
from collections import Counter
from pathlib import Path
import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from dotenv import load_dotenv
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from app.database import normalize_database_url
FILES={"customers":"customers.csv","sellers":"sellers.csv","products":"products.csv","orders":"orders.csv","order_items":"order_items.csv","payments":"payments.csv","reviews":"reviews.csv","category_translation":"category_translation.csv"}
TARGET_COLUMNS={
 "customers":"customer_id,customer_unique_id,customer_zip_code_prefix,customer_city,customer_state",
 "sellers":"seller_id,seller_zip_code_prefix,seller_city,seller_state",
 "products":"product_id,product_category_name,product_name_length,product_description_length,product_photos_qty,product_weight_g,product_length_cm,product_height_cm,product_width_cm",
 "orders":"order_id,customer_id,order_status,order_purchase_timestamp,order_approved_at,order_delivered_carrier_date,order_delivered_customer_date,order_estimated_delivery_date",
 "order_items":"order_id,order_item_id,product_id,seller_id,shipping_limit_date,price,freight_value",
 "payments":"order_id,payment_sequential,payment_type,payment_installments,payment_value",
 "reviews":"review_id,order_id,review_score,review_comment_title,review_comment_message,review_creation_date,review_answer_timestamp",
 "category_translation":"product_category_name,product_category_name_english"}
TARGET_SELECT={
 "orders":"order_id,customer_id,order_status,order_purchase_timestamp::timestamp,order_approved_at::timestamp,order_delivered_carrier_date::timestamp,order_delivered_customer_date::timestamp,order_estimated_delivery_date::timestamp",
 "order_items":"order_id,order_item_id,product_id,seller_id,shipping_limit_date::timestamp,price,freight_value",
 "reviews":"review_id,order_id,review_score,review_comment_title,review_comment_message,review_creation_date::timestamp,review_answer_timestamp::timestamp"}
ANALYTICS={
 "customer_features":("customers.csv","customer_unique_id,order_count,monetary_brl,recency_days,average_order_value_brl,segment,customer_state,r_score,f_score,m_score,rfm_score,rfm_segment,kmeans_cluster"),
 "customer_segments":("customers.csv","customer_unique_id,segment"),
 "product_performance":("products_performance.csv","product_id,category,units,sales_value_brl,avg_selling_price_brl,cumulative_sales_share"),
 "category_performance":("categories_performance.csv","category,units,sales_value_brl,avg_selling_price_brl"),
 "seller_performance":("sellers_performance.csv","seller_id,orders,sales_value_brl,avg_review_score,late_delivery_rate,median_delivery_days"),
 "delivery_performance":("state_delivery.csv","customer_state,orders,late_delivery_rate,median_delivery_days"),
 "monthly_sales":("monthly.csv","month,product_sales_value_brl,units,orders,growth_pct"),
 "category_monthly_performance":("category_monthly.csv","month,category,sales_value_brl,units,growth_pct"),
 "category_review_performance":("category_reviews.csv","category,avg_review_score,review_count")}
STAGE_RUN=uuid.uuid4().hex[:8]
def stage_name(table): return f"_bdi_{STAGE_RUN}_{table}"

def validate_load_target(url,environ=None):
    """Keep refresh local by default; remote loads require opt-in and exact target confirmation."""
    environ=os.environ if environ is None else environ
    parsed=make_url(url)
    host=parsed.host
    database=parsed.database
    if parsed.get_backend_name() not in ("postgres", "postgresql") or not host or not database:
        raise SystemExit("Refresh safety guard: DATABASE_URL must identify a PostgreSQL host and database.")
    local_hosts=("localhost","127.0.0.1","::1")
    if host in local_hosts:
        if database!="olist_bdi":
            raise SystemExit("Refresh safety guard: local loads only accept database name 'olist_bdi'.")
        return
    target=f"{host}:{parsed.port or 5432}/{database}"
    if (environ.get("ALLOW_REMOTE_DATABASE_LOAD","").lower()!="yes"
            or environ.get("DATABASE_LOAD_CONFIRM_TARGET")!=target):
        raise SystemExit(
            "Remote database refresh is disabled by default. For an intentional load, set "
            "ALLOW_REMOTE_DATABASE_LOAD=yes and DATABASE_LOAD_CONFIRM_TARGET to "
            f"'{target}'."
        )

def main():
    load_dotenv(ROOT/".env", override=False)
    url=os.environ.get("DATABASE_URL")
    if not url: raise SystemExit("Set DATABASE_URL before loading PostgreSQL.")
    validate_load_target(url)
    engine=create_engine(normalize_database_url(url), pool_pre_ping=True)
    with engine.begin() as conn:
        for statement in (ROOT/"database/schema.sql").read_text().split(";"):
            if statement.strip(): conn.exec_driver_sql(statement)
    # Load staging tables then swap contents transactionally in FK-safe order.
    order=("category_translation","customers","sellers","products","orders","order_items","payments","reviews")
    with engine.begin() as conn:
        # Stage all source and derived output CSVs before clearing destination rows.
        for table in FILES:
            stage=stage_name(table)
            frame=pd.read_csv(ROOT/"data/processed"/FILES[table])
            frame=frame.rename(columns={"product_name_lenght":"product_name_length","product_description_lenght":"product_description_length"})
            frame.to_sql(stage,conn,if_exists="fail",index=False,chunksize=5000)
        analytics_dir=ROOT/"data/processed/analytics"
        for table,(filename,_) in ANALYTICS.items():
            stage=stage_name(table)
            frame=pd.read_csv(analytics_dir/filename)
            frame=frame.rename(columns={"R_score":"r_score","F_score":"f_score","M_score":"m_score"})
            if table=="customer_features" and "kmeans_cluster" not in frame.columns:
                cluster_path=ROOT/"models/customers_with_clusters.csv"
                if cluster_path.exists():
                    cluster=pd.read_csv(cluster_path)[["customer_unique_id","kmeans_cluster"]]
                    frame=frame.merge(cluster,on="customer_unique_id",how="left",validate="one_to_one")
                else: frame["kmeans_cluster"]=None
            frame.to_sql(stage,conn,if_exists="fail",index=False,chunksize=5000)
        delivery=pd.read_csv(analytics_dir/"delivery_satisfaction.csv")
        delivery.to_sql(stage_name("delivery_satisfaction"),conn,index=False,if_exists="fail")
        profiles_path=ROOT/"models/customer_cluster_profiles.csv"
        if profiles_path.exists():
            profile_frame=pd.read_csv(profiles_path)
        else:
            profile_frame=pd.DataFrame(columns=["kmeans_cluster","customers","mean_recency_days","median_recency_days","mean_orders","median_orders","mean_spend_brl","median_spend_brl","cluster_label"])
        profile_frame.to_sql(stage_name("customer_cluster_profiles"),conn,index=False,if_exists="fail")
        pca_path=ROOT/"models/customer_cluster_pca_sample.csv"
        pca_frame=pd.read_csv(pca_path) if pca_path.exists() else pd.DataFrame(columns=["pc1","pc2","kmeans_cluster"])
        pca_frame.to_sql(stage_name("customer_cluster_pca_sample"),conn,index=False,if_exists="fail")
        # Stage compact review and model summaries, avoiding a duplicate copy of review source data.
        review_rows=pd.read_csv(analytics_dir/"reviews.csv")
        review_rows.review_score.value_counts().rename_axis("review_score").reset_index(name="review_count").to_sql(stage_name("review_score_summary"),conn,index=False,if_exists="fail")
        review_rows["month"]=review_rows.order_purchase_timestamp.astype(str).str[:7]
        review_rows.groupby("month").review_score.agg(avg_review_score="mean",review_count="count").reset_index().to_sql(stage_name("review_monthly"),conn,index=False,if_exists="fail")
        comments=pd.read_csv(analytics_dir/"comments.csv")
        stops=set("a o os as um uma uns umas de da do das dos e em no na nos nas por para com sem que se ao aos à às é foi ser estar muito mais menos bom boa bons boas ruim péssimo péssima eu meu minha ele ela isso esse esta".split())
        term_rows=[]
        for group,subset in comments.groupby("score_group"):
            counts=Counter(t for body in subset.review_comment_message.fillna("").astype(str) for t in re.findall(r"[a-záàâãéêíóôõúç]{3,}",body.lower()) if t not in stops)
            term_rows.extend({"score_group":group,"term":term,"term_count":n} for term,n in counts.items())
        pd.DataFrame(term_rows,columns=["score_group","term","term_count"]).to_sql(stage_name("review_comment_terms"),conn,index=False,if_exists="fail")
        staged_reports=[]
        for path in (ROOT/"models").glob("*_metrics.json"):
            staged_reports.append({"model_name":path.stem.replace("_metrics",""),"report":json.dumps(json.loads(path.read_text()))})
        pd.DataFrame(staged_reports,columns=["model_name","report"]).to_sql(stage_name("model_metrics"),conn,index=False,if_exists="fail")
        prediction_frames=[]
        for path in (ROOT/"models").glob("*_predictions.csv"):
            prediction_frames.append(pd.read_csv(path))
        prediction_frame=pd.concat(prediction_frames,ignore_index=True) if prediction_frames else pd.DataFrame(columns=["model_name","entity_id","predicted_value","model_confidence","actual_label","prediction_date"])
        prediction_frame.to_sql(stage_name("model_predictions"),conn,index=False,if_exists="fail")
        summary=json.loads((analytics_dir/"dashboard_summary.json").read_text())
        pd.DataFrame([{"snapshot_key":"main","dataset_start":summary["kpis"]["dataset_start"],"dataset_end":summary["kpis"]["dataset_end"],"payload":json.dumps(summary)}]).to_sql(stage_name("business_kpis"),conn,index=False,if_exists="fail")
        for table in (*ANALYTICS.keys(),"business_recommendations","review_score_summary","review_monthly","review_comment_terms","model_metrics","model_predictions","business_kpis","delivery_satisfaction","customer_cluster_profiles","customer_cluster_pca_sample"):
            conn.execute(text(f'DELETE FROM "{table}"'))
        for table in ("reviews","payments","order_items","orders","customers","products","sellers","category_translation"):
            conn.execute(text(f'DELETE FROM "{table}"'))
        for table in order:
            columns=TARGET_COLUMNS[table]
            stage=stage_name(table)
            expressions=TARGET_SELECT.get(table,columns)
            conn.execute(text(f'INSERT INTO "{table}" ({columns}) SELECT {expressions} FROM "{stage}"'))
        for table,(filename,columns) in ANALYTICS.items():
            conn.execute(text(f'INSERT INTO "{table}" ({columns}) SELECT {columns} FROM "{stage_name(table)}"'))
        for table,columns in {"review_score_summary":"review_score,review_count","review_monthly":"month,avg_review_score,review_count","review_comment_terms":"score_group,term,term_count"}.items():
            conn.execute(text(f'INSERT INTO "{table}" ({columns}) SELECT {columns} FROM "{stage_name(table)}"'))
        conn.execute(text(f'INSERT INTO delivery_satisfaction(delivery_group,avg_review_score,orders) SELECT delivery_group,avg_review_score,orders FROM "{stage_name("delivery_satisfaction")}"'))
        conn.execute(text(f'INSERT INTO customer_cluster_profiles(kmeans_cluster,customers,mean_recency_days,median_recency_days,mean_orders,median_orders,mean_spend_brl,median_spend_brl,cluster_label) SELECT kmeans_cluster,customers,mean_recency_days,median_recency_days,mean_orders,median_orders,mean_spend_brl,median_spend_brl,cluster_label FROM "{stage_name("customer_cluster_profiles")}"'))
        conn.execute(text(f'INSERT INTO customer_cluster_pca_sample(pc1,pc2,kmeans_cluster) SELECT pc1::double precision,pc2::double precision,kmeans_cluster::integer FROM "{stage_name("customer_cluster_pca_sample")}"'))
        conn.execute(text(f'INSERT INTO model_metrics(model_name,report) SELECT model_name,report::jsonb FROM "{stage_name("model_metrics")}"'))
        conn.execute(text(f'INSERT INTO model_predictions(model_name,entity_id,predicted_value,model_confidence,actual_label,prediction_date) SELECT model_name,entity_id,predicted_value,model_confidence,actual_label,prediction_date::date FROM "{stage_name("model_predictions")}"'))
        conn.execute(text(f'INSERT INTO business_kpis(snapshot_key,dataset_start,dataset_end,payload) SELECT snapshot_key,dataset_start::date,dataset_end::date,payload::jsonb FROM "{stage_name("business_kpis")}"'))
        recommendations=pd.DataFrame([{"recommendation_type":r.get("type","descriptive"),"title":r.get("title",f"{r['area']}: {r['affected']}"),"category":r["area"],"priority":r["priority"],"affected_entity":r["affected"],"problem":r["problem"],"evidence":r["evidence"],"action":r["action"],"limitation":r["limitation"]} for r in summary["recommendations"]])
        rec_stage=stage_name("recommendations")
        recommendations.to_sql(rec_stage,conn,if_exists="fail",index=False,chunksize=1000)
        conn.execute(text(f'INSERT INTO business_recommendations(recommendation_type,title,category,priority,affected_entity,problem,evidence,action,limitation) SELECT recommendation_type,title,category,priority,affected_entity,problem,evidence,action,limitation FROM "{rec_stage}"'))
        for table in (*FILES.keys(),*ANALYTICS.keys(),"review_score_summary","review_monthly","review_comment_terms","model_metrics","model_predictions","business_kpis","delivery_satisfaction","customer_cluster_profiles","customer_cluster_pca_sample","recommendations"):
            conn.execute(text(f'DROP TABLE "{stage_name(table)}"'))
    print("Loaded source and analytical tables transactionally; keys and constraints remain active.")
if __name__=="__main__": main()
