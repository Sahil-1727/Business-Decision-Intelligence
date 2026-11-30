import pandas as pd
from src.analytics.engine import assign_rfm_segments
from src.machine_learning.operational_models import make_order_features
from src.machine_learning.repeat_purchase import make_snapshots

def test_rfm_frequency_handles_single_order_ties_without_quantiles():
    d=pd.DataFrame({"customer_unique_id":["a","b","c","d"],"order_count":[1,1,1,2],"recency_days":[1,2,30,50],"monetary_brl":[10,20,30,100]})
    r=assign_rfm_segments(d)
    assert r.loc[r.customer_unique_id.ne('d'),'F_score'].tolist()==[1,1,1]
    assert r.loc[r.customer_unique_id.eq('d'),'F_score'].iloc[0]==3
    assert set(r.rfm_segment).issubset({"Champions","Loyal Customers","Potential Loyal Customers","High-Value Inactive Customers","Recent Customers","Low-Engagement Customers"})

def test_repeat_purchase_snapshot_features_use_only_prior_history():
    orders=pd.DataFrame([
      {"order_id":"old","customer_id":"c1","order_status":"delivered","order_purchase_timestamp":"2016-12-01"},
      {"order_id":"future","customer_id":"c1","order_status":"delivered","order_purchase_timestamp":"2017-03-01"},
      {"order_id":"other","customer_id":"c2","order_status":"delivered","order_purchase_timestamp":"2018-10-01"}])
    items=pd.DataFrame([{"order_id":"old","price":100},{"order_id":"future","price":20},{"order_id":"other","price":5}])
    customers=pd.DataFrame([{"customer_id":"c1","customer_unique_id":"u1"},{"customer_id":"c2","customer_unique_id":"u2"}])
    snapshots=make_snapshots(orders,items,customers)
    january=snapshots[(snapshots.customer_unique_id=='u1')&(snapshots.snapshot_month==pd.Timestamp('2017-01-01'))].iloc[0]
    assert january.order_count==1
    assert january.monetary_brl==100
    assert january.target_repeat_180d==1

def test_delivery_prediction_features_exclude_post_delivery_fields():
    data={
      "orders":pd.DataFrame([{"order_id":"o1","customer_id":"c1","order_status":"delivered","order_purchase_timestamp":"2018-01-01","order_estimated_delivery_date":"2018-01-10","order_delivered_customer_date":"2018-01-12","order_approved_at":"2018-01-01"}]),
      "order_items":pd.DataFrame([{"order_id":"o1","order_item_id":1,"product_id":"p1","seller_id":"s1","price":10,"freight_value":2}]),
      "products":pd.DataFrame([{"product_id":"p1","product_category_name":"c","product_weight_g":200}]),
      "category_translation":pd.DataFrame([{"product_category_name":"c","product_category_name_english":"cat"}]),
      "sellers":pd.DataFrame([{"seller_id":"s1","seller_state":"SP"}]),
      "customers":pd.DataFrame([{"customer_id":"c1","customer_state":"RJ"}])}
    frame=make_order_features(data)
    assert frame.late_target.iloc[0]==1
    assert {"order_delivered_customer_date","delivery_days","order_status","review_score"}.isdisjoint(frame.columns)
    assert frame.item_count.iloc[0]==1 and frame.estimated_days.iloc[0]==9
