from pathlib import Path
import json
import math
import re
from collections import Counter
import pandas as pd
from flask import Blueprint, current_app, jsonify, request
from .database import query as db_query,one as db_one,clean as db_clean,DatabaseUnavailable

api=Blueprint("api",__name__)

def _json_safe(value):
    """Normalize pandas/numpy values and non-finite floats to strict JSON values."""
    if value is None or isinstance(value,(str,bool,int)):
        return value
    if isinstance(value,float):
        return value if math.isfinite(value) else None
    if isinstance(value,dict):
        return {str(k):_json_safe(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [_json_safe(v) for v in value]
    if hasattr(value,"isoformat"):
        return value.isoformat()
    if hasattr(value,"item"):
        return _json_safe(value.item())
    try:
        missing=pd.isna(value)
        if isinstance(missing,bool) and missing:
            return None
    except (TypeError,ValueError):
        pass
    return value

def _root(): return Path(current_app.config["DATA_DIR"])
def _postgres(): return current_app.config.get("DATA_BACKEND")=="postgres"
def _json(name):
    if _postgres() and name=="dashboard_summary.json":
        row=db_one("SELECT payload FROM business_kpis WHERE snapshot_key='main'")
        if not row: return None
        payload=row["payload"]
        if isinstance(payload,str): payload=json.loads(payload)
        payload["recommendations"]=[dict(type=r["recommendation_type"],title=r["title"],priority=r["priority"],area=r["category"],affected=r["affected_entity"],problem=r["problem"],evidence=r["evidence"],action=r["action"],limitation=r["limitation"]) for r in db_query("SELECT recommendation_type,title,category,priority,affected_entity,problem,evidence,action,limitation FROM business_recommendations ORDER BY CASE priority WHEN 'High' THEN 1 WHEN 'Medium' THEN 2 ELSE 3 END, recommendation_id")]
        return payload
    path=_root()/name
    if not path.exists(): return None
    return json.loads(path.read_text())
def _table(name):
    if _postgres():
        sources={"products_performance.csv":"product_performance","categories_performance.csv":"category_performance","monthly.csv":"monthly_sales","category_monthly.csv":"category_monthly_performance","sellers_performance.csv":"seller_performance","state_delivery.csv":"delivery_performance","delivery_satisfaction.csv":"delivery_satisfaction","category_reviews.csv":"category_review_performance"}
        table=sources.get(name)
        if table is None: return None
        if table=="seller_performance":
            return pd.DataFrame(db_clean(db_query("SELECT sp.*,s.seller_state,CASE WHEN sp.orders>=20 THEN 'Eligible for comparison' ELSE 'Insufficient order volume' END AS performance_group FROM seller_performance sp JOIN sellers s USING(seller_id)")))
        return pd.DataFrame(db_clean(db_query(f'SELECT * FROM "{table}"')))
    path=_root()/name
    if not path.exists(): return None
    return pd.read_csv(path)
def _response(data, message=None, status=200):
    if data is None: return jsonify({"error":"Analytics are not initialized. Run python scripts/run_analytics.py."}),503
    body={"data":_json_safe(data)}
    if message: body["message"]=message
    return jsonify(body),status

@api.get("/health")
def health():
    if _postgres():
        row=db_one("SELECT 1 AS connected FROM business_kpis WHERE snapshot_key='main'")
        ready=bool(row)
        return jsonify({"status":"ok" if ready else "not_ready","backend":"postgres","analytics_ready":ready}),200 if ready else 503
    ready=(_root()/"dashboard_summary.json").exists()
    return jsonify({"status":"ok" if ready else "not_ready","backend":"file","analytics_ready":ready}),200 if ready else 503
@api.get("/overview")
def overview(): return _response(_json("dashboard_summary.json"))
@api.get("/recommendations")
def recommendations():
    if _postgres():
        rows=db_query("SELECT recommendation_id,recommendation_type AS type,title,category AS area,priority,affected_entity AS affected,problem,evidence,action,limitation FROM business_recommendations ORDER BY CASE priority WHEN 'High' THEN 1 WHEN 'Medium' THEN 2 ELSE 3 END,recommendation_id")
        return _response(db_clean(rows))
    summary=_json("dashboard_summary.json")
    return _response(summary.get("recommendations") if summary else None)
@api.get("/customers/segments")
def segments():
    if _postgres():
        rows=db_query("SELECT COALESCE(rfm_segment,segment) AS segment,count(*) AS customers,avg(monetary_brl) AS mean_monetary_brl,avg(order_count) AS mean_orders,avg(recency_days) AS mean_recency_days FROM customer_features GROUP BY COALESCE(rfm_segment,segment) ORDER BY customers DESC")
        return _response(db_clean(rows))
    d=_table("customers.csv")
    if d is None: return _response(None)
    segment_col="rfm_segment" if "rfm_segment" in d.columns else "segment"
    return _response(d.groupby(segment_col).agg(customers=("customer_unique_id","nunique"),mean_monetary_brl=("monetary_brl","mean"),mean_orders=("order_count","mean"),mean_recency_days=("recency_days","mean")).reset_index().rename(columns={segment_col:"segment"}).to_dict("records"))
@api.get("/customers/clusters")
def clusters():
    if _postgres():
        row=db_one("SELECT report FROM model_metrics WHERE model_name='customer_clustering'")
        profiles=db_query("SELECT * FROM customer_cluster_profiles ORDER BY kmeans_cluster")
        pca=db_query("SELECT pc1,pc2,kmeans_cluster FROM customer_cluster_pca_sample ORDER BY sample_id LIMIT 1000")
        metrics=row["report"] if row else {"status":"not_run"}
        if isinstance(metrics,str): metrics=json.loads(metrics)
        return _response({"metrics":metrics,"profiles":db_clean(profiles),"pca_sample":db_clean(pca)})
    model_dir=_root().parent.parent.parent/"models"
    metrics=json.loads((model_dir/"customer_clustering_metrics.json").read_text()) if (model_dir/"customer_clustering_metrics.json").exists() else {"status":"not_run"}
    profiles=pd.read_csv(model_dir/"customer_cluster_profiles.csv").to_dict("records") if (model_dir/"customer_cluster_profiles.csv").exists() else []
    pca=pd.read_csv(model_dir/"customer_cluster_pca_sample.csv").to_dict("records") if (model_dir/"customer_cluster_pca_sample.csv").exists() else []
    return _response({"metrics":metrics,"profiles":profiles,"pca_sample":pca})
@api.get("/customers/geography")
def customer_geography():
    if _postgres():
        rows=db_query("SELECT customer_state,count(*) AS customers,avg(monetary_brl) AS mean_monetary_brl,avg(CASE WHEN order_count>1 THEN 1.0 ELSE 0.0 END) AS repeat_rate FROM customer_features GROUP BY customer_state ORDER BY customers DESC")
        return _response(db_clean(rows))
    d=_table("customers.csv")
    return _response(d.groupby("customer_state").agg(customers=("customer_unique_id","nunique"),mean_monetary_brl=("monetary_brl","mean"),repeat_rate=("order_count",lambda s:s.gt(1).mean())).reset_index().to_dict("records") if d is not None else None)
@api.get("/customers")
def customers(): return _paged("customers.csv", ["segment","customer_state"], ["monetary_brl","order_count","recency_days"])
@api.get("/customers/<customer_id>")
def customer_profile(customer_id):
    if _postgres():
        row=db_one("SELECT * FROM customer_features WHERE customer_unique_id=:cid",{"cid":customer_id})
        return _response(db_clean([row])[0]) if row else (jsonify({"error":"Customer not found"}),404)
    d=_table("customers.csv")
    if d is None: return _response(None)
    found=d[d.customer_unique_id.astype(str).eq(customer_id)]
    if found.empty: return jsonify({"error":"Customer not found"}),404
    row=found.iloc[0]
    payload={k:(None if pd.isna(v) else v.item() if hasattr(v,"item") else v) for k,v in row.items()}
    return _response(payload)
@api.get("/products")
def products(): return _paged("products_performance.csv", ["category"], ["sales_value_brl","units","avg_selling_price_brl"])
@api.get("/categories")
def categories(): return _paged("categories_performance.csv", ["category"], ["sales_value_brl","units"])
@api.get("/revenue/monthly")
def revenue():
    d=_table("monthly.csv")
    return _response(d.replace({float("nan"):None}).to_dict("records") if d is not None else None)
@api.get("/revenue/categories/monthly")
def category_revenue():
    d=_table("category_monthly.csv")
    return _response(d.to_dict("records") if d is not None else None)
@api.get("/sellers")
def sellers(): return _paged("sellers_performance.csv", ["seller_state","performance_group"], ["sales_value_brl","orders","avg_review_score","late_delivery_rate"])
@api.get("/delivery")
def delivery():
    state=_table("state_delivery.csv")
    return _response(state.to_dict("records") if state is not None else None)
@api.get("/delivery/satisfaction")
def delivery_satisfaction():
    d=_table("delivery_satisfaction.csv")
    return _response(d.to_dict("records") if d is not None else None)
@api.get("/ml")
def ml_report():
    if _postgres():
        row=db_one("SELECT report FROM model_metrics WHERE model_name='repeat_purchase'")
        report=row["report"] if row else None
        return _response(json.loads(report) if isinstance(report,str) else report)
    path=_root().parent.parent.parent/"models"/"repeat_purchase_metrics.json"
    return _response(json.loads(path.read_text()) if path.exists() else None)
@api.get("/ml/<model_name>")
def operational_model_report(model_name):
    if model_name not in ("delivery_delay","review_dissatisfaction"): return jsonify({"error":"Unknown model report"}),404
    if _postgres():
        row=db_one("SELECT report FROM model_metrics WHERE model_name=:name",{"name":model_name})
        report=row["report"] if row else None
        return _response(json.loads(report) if isinstance(report,str) else report)
    path=_root().parent.parent.parent/"models"/f"{model_name}_metrics.json"
    return _response(json.loads(path.read_text()) if path.exists() else None)
@api.get("/reviews")
def reviews():
    if _postgres():
        counts=db_query("SELECT review_score,review_count FROM review_score_summary ORDER BY review_score")
        trend=db_query("SELECT month,avg_review_score AS review_score FROM review_monthly ORDER BY month")
        total=sum(int(r["review_count"]) for r in counts)
        return _response({"score_distribution":{str(r["review_score"]):int(r["review_count"]) for r in counts},"mean_score":sum(float(r["review_score"])*int(r["review_count"]) for r in counts)/max(total,1),"trend":db_clean(trend)})
    d=_table("reviews.csv")
    return _response({"score_distribution":d.review_score.value_counts().sort_index().to_dict(),"mean_score":float(d.review_score.mean()),"trend":d.dropna(subset=["order_purchase_timestamp"]).assign(month=lambda x:x.order_purchase_timestamp.str[:7]).groupby("month").review_score.mean().reset_index().to_dict("records")} if d is not None else None)

@api.get("/reviews/categories")
def review_categories():
    d=_table("category_reviews.csv")
    return _response(d.sort_values("review_count",ascending=False).to_dict("records") if d is not None else None)

@api.get("/reviews/comments")
def review_comments():
    if _postgres():
        groups={}
        for group in ("Low score (1–2)","High score (4–5)"):
            groups[group]=db_clean(db_query("SELECT term,term_count AS count FROM review_comment_terms WHERE score_group=:group ORDER BY term_count DESC LIMIT 20",{"group":group}))
        total=db_one("SELECT count(*) AS n FROM reviews WHERE review_comment_message IS NOT NULL AND trim(review_comment_message)<>''")["n"]
        return _response({"comments_with_text":int(total),"groups":groups,"method_note":"Portuguese-oriented token counts stored from the offline pipeline; exploratory terms are not a sentiment model."})
    d=_table("comments.csv")
    if d is None: return _response(None)
    # Portuguese-oriented tokenization and stop words. Frequencies are exploratory, not sentiment predictions.
    stops=set("a o os as um uma uns umas de da do das dos e em no na nos nas por para com sem que se ao aos à às é foi ser estar muito mais menos bom boa bons boas ruim péssimo péssima eu meu minha ele ela isso esse esta esta".split())
    result={"comments_with_text":int(len(d)),"groups":{}}
    for group in ["Low score (1–2)","High score (4–5)"]:
        words=Counter()
        for text in d.loc[d.score_group.eq(group),"review_comment_message"].astype(str):
            words.update(t for t in re.findall(r"[a-záàâãéêíóôõúç]{3,}",text.lower()) if t not in stops)
        result["groups"][group]=[{"term":w,"count":n} for w,n in words.most_common(20)]
    result["method_note"]="Portuguese-compatible character-aware token counts; exploratory vocabulary only, no model or sentiment classifier. Common words may reflect dataset topics and preprocessing choices."
    return _response(result)

def _paged(filename, filters, sorts):
    if _postgres(): return _paged_db(filename,filters,sorts)
    d=_table(filename)
    if d is None: return _response(None)
    for col in filters:
        val=request.args.get(col)
        if val: d=d[d[col].astype(str).str.contains(val,case=False,na=False)]
    sort=request.args.get("sort")
    if sort:
        if sort.lstrip("-") not in sorts: return jsonify({"error":"Unsupported sort field","allowed":sorts}),400
        d=d.sort_values(sort.lstrip("-"),ascending=not sort.startswith("-"),na_position="last")
    try: page=max(1,int(request.args.get("page",1))); size=min(100,max(1,int(request.args.get("page_size",25))))
    except ValueError: return jsonify({"error":"page and page_size must be integers"}),400
    total=len(d); d=d.iloc[(page-1)*size:page*size].replace({float("nan"):None})
    return jsonify({"data":d.to_dict("records"),"pagination":{"page":page,"page_size":size,"total":total}})

def _paged_db(filename,filters,sorts):
    sources={"customers.csv":("customer_features",{"segment":"COALESCE(rfm_segment,segment)","customer_state":"customer_state"}),
      "products_performance.csv":("product_performance",{"category":"category"}),
      "categories_performance.csv":("category_performance",{"category":"category"}),
      "sellers_performance.csv":("seller_performance sp JOIN sellers s USING(seller_id)",{"seller_state":"s.seller_state","performance_group":"CASE WHEN sp.orders>=20 THEN 'Eligible for comparison' ELSE 'Insufficient order volume' END"})}
    spec=sources.get(filename)
    if not spec: return _response(None)
    from_clause,filter_cols=spec
    alias="sp." if filename=="sellers_performance.csv" else ""
    select="sp.*,s.seller_state,CASE WHEN sp.orders>=20 THEN 'Eligible for comparison' ELSE 'Insufficient order volume' END AS performance_group" if filename=="sellers_performance.csv" else "*"
    where=[]; params={}
    for col in filters:
        value=request.args.get(col)
        if value:
            expr=filter_cols[col]; key=f"f_{col}"
            where.append(f"LOWER(CAST(({expr}) AS TEXT)) LIKE LOWER(:{key})"); params[key]=f"%{value}%"
    where_sql=" WHERE "+" AND ".join(where) if where else ""
    try: page=max(1,int(request.args.get("page",1))); size=min(100,max(1,int(request.args.get("page_size",25))))
    except ValueError: return jsonify({"error":"page and page_size must be integers"}),400
    sort=request.args.get("sort"); order=""
    if sort:
        field=sort.lstrip("-")
        if field not in sorts:return jsonify({"error":"Unsupported sort field","allowed":sorts}),400
        sort_expr={"seller_state":"s.seller_state","performance_group":"CASE WHEN sp.orders>=20 THEN 'Eligible for comparison' ELSE 'Insufficient order volume' END"}.get(field,f"{alias}{field}")
        order=f" ORDER BY {sort_expr} {'DESC' if sort.startswith('-') else 'ASC'} NULLS LAST"
    total=db_one(f"SELECT count(*) AS total FROM {from_clause}{where_sql}",params)["total"]
    rows=db_query(f"SELECT {select} FROM {from_clause}{where_sql}{order} LIMIT :limit OFFSET :offset",{**params,"limit":size,"offset":(page-1)*size})
    return jsonify({"data":db_clean(rows),"pagination":{"page":page,"page_size":size,"total":int(total)}})
