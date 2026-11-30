import pandas as pd
from src.analytics.engine import build_analytics

def fixture_data():
    return {
      "orders":pd.DataFrame([
        {"order_id":"o1","customer_id":"c1","order_status":"delivered","order_purchase_timestamp":"2018-01-10","order_delivered_customer_date":"2018-01-12","order_estimated_delivery_date":"2018-01-11"},
        {"order_id":"o2","customer_id":"c2","order_status":"canceled","order_purchase_timestamp":"2018-01-11","order_delivered_customer_date":None,"order_estimated_delivery_date":"2018-01-20"},
        {"order_id":"o3","customer_id":"c1","order_status":"delivered","order_purchase_timestamp":"2018-02-10","order_delivered_customer_date":"2018-02-11","order_estimated_delivery_date":"2018-02-14"}]),
      "order_items":pd.DataFrame([{"order_id":"o1","order_item_id":1,"product_id":"p1","seller_id":"s1","price":10.,"freight_value":2.},{"order_id":"o1","order_item_id":2,"product_id":"p2","seller_id":"s1","price":20.,"freight_value":3.},{"order_id":"o3","order_item_id":1,"product_id":"p1","seller_id":"s1","price":15.,"freight_value":2.}]),
      "customers":pd.DataFrame([{"customer_id":"c1","customer_unique_id":"u1","customer_state":"SP"},{"customer_id":"c2","customer_unique_id":"u2","customer_state":"RJ"}]),
      "products":pd.DataFrame([{"product_id":"p1","product_category_name":"a"},{"product_id":"p2","product_category_name":"b"}]),
      "sellers":pd.DataFrame([{"seller_id":"s1","seller_state":"SP"}]),
      "category_translation":pd.DataFrame([{"product_category_name":"a","product_category_name_english":"A"},{"product_category_name":"b","product_category_name_english":"B"}]),
      "payments":pd.DataFrame([{"order_id":"o1","payment_value":35.},{"order_id":"o2","payment_value":5.},{"order_id":"o3","payment_value":17.}]),
      "reviews":pd.DataFrame([{"order_id":"o1","review_id":"r1","review_score":2,"review_comment_message":"Entrega atrasada"},{"order_id":"o1","review_id":"r2","review_score":4,"review_comment_message":"Produto bom"},{"order_id":"o3","review_id":"r3","review_score":5,"review_comment_message":"Ótimo"}])}

def test_order_and_item_grains_do_not_inflate_sales_or_delivery():
    a=build_analytics(fixture_data())
    assert a["kpis"]["orders"]==2
    assert a["kpis"]["product_sales_value_brl"]==45
    assert a["kpis"]["customer_payments_brl"]==52
    assert len(a["delivery"])==2
    assert a["kpis"]["late_delivery_rate"]==.5

def test_customer_unique_key_and_repeat_rate():
    a=build_analytics(fixture_data())
    assert a["customers"].customer_unique_id.is_unique
    assert a["kpis"]["repeat_customer_rate"]==1

def test_canceled_order_excluded_and_reviews_aggregated_by_order():
    a=build_analytics(fixture_data())
    assert a["reviews"].review_score.mean()==4.0
    assert a["kpis"]["customer_payments_brl"]==52
