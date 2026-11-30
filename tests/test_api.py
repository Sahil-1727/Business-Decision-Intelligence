import json
from app import create_app

def test_health_and_overview(tmp_path):
    (tmp_path/"dashboard_summary.json").write_text(json.dumps({"kpis":{"orders":2},"recommendations":[]}))
    app=create_app({"TESTING":True,"DATA_DIR":str(tmp_path)})
    c=app.test_client()
    assert c.get("/api/health").json["analytics_ready"]
    assert c.get("/api/overview").json["data"]["kpis"]["orders"]==2

def test_uninitialized_and_invalid_sort(tmp_path):
    app=create_app({"TESTING":True,"DATA_DIR":str(tmp_path)})
    c=app.test_client()
    assert c.get("/api/overview").status_code==503
    (tmp_path/"customers.csv").write_text("customer_unique_id,segment,customer_state,monetary_brl,order_count,recency_days\nu,one,SP,4,1,2\n")
    assert c.get("/api/customers?sort=password").status_code==400

def test_category_revenue_encodes_missing_growth_as_json_null(tmp_path):
    (tmp_path/"category_monthly.csv").write_text(
        "month,category,sales_value_brl,units,growth_pct\n"
        "2017-01,a,10,1,\n2017-02,a,12,1,20\n"
    )
    response=create_app({"TESTING":True,"DATA_DIR":str(tmp_path)}).test_client().get("/api/revenue/categories/monthly")
    assert response.status_code==200
    assert b"NaN" not in response.data
    assert response.get_json()["data"][0]["growth_pct"] is None

def test_dashboard_page_serves_application_shell(tmp_path):
    app=create_app({"TESTING":True,"DATA_DIR":str(tmp_path)})
    response=app.test_client().get("/")
    assert response.status_code==200
    assert b"Executive overview" in response.data
    assert b"Machine learning" in response.data

def test_database_backend_uses_server_pagination_and_never_falls_back_to_files(tmp_path):
    from sqlalchemy import text
    app=create_app({"TESTING":True,"DATA_BACKEND":"postgres","DATABASE_URL":"sqlite://","DATA_DIR":str(tmp_path)})
    engine=app.extensions["bdi_engine"]
    with engine.begin() as conn:
        conn.exec_driver_sql("CREATE TABLE customer_features(customer_unique_id TEXT,order_count INT,monetary_brl FLOAT,recency_days INT,average_order_value_brl FLOAT,segment TEXT,rfm_segment TEXT,customer_state TEXT,r_score INT,f_score INT,m_score INT,rfm_score INT,kmeans_cluster INT)")
        conn.exec_driver_sql("INSERT INTO customer_features VALUES ('u1',2,70,10,35,'old','Loyal Customers','SP',5,3,4,12,NULL),('u2',1,5,80,5,'old','Recent Customers','RJ',2,1,1,4,NULL)")
        conn.exec_driver_sql("CREATE TABLE business_kpis(snapshot_key TEXT,payload TEXT)")
        conn.exec_driver_sql("INSERT INTO business_kpis VALUES ('main','{\"kpis\":{\"orders\":2}}')")
        conn.exec_driver_sql("CREATE TABLE business_recommendations(recommendation_id INT,recommendation_type TEXT,title TEXT,category TEXT,priority TEXT,affected_entity TEXT,problem TEXT,evidence TEXT,action TEXT,limitation TEXT)")
    client=app.test_client()
    assert client.get('/api/health').json['backend']=='postgres'
    assert client.get('/api/overview').json['data']['kpis']['orders']==2
    paged=client.get('/api/customers?page_size=1&segment=Loyal&sort=-monetary_brl')
    assert paged.status_code==200
    assert paged.json['pagination']['total']==1
    assert paged.json['data'][0]['customer_unique_id']=='u1'

def test_postgres_failure_returns_503_without_file_fallback(tmp_path):
    app=create_app({"TESTING":True,"DATA_BACKEND":"postgres","DATABASE_URL":"sqlite://","DATA_DIR":str(tmp_path)})
    (tmp_path/'dashboard_summary.json').write_text('{"kpis":{"orders":99}}')
    response=app.test_client().get('/api/overview')
    assert response.status_code==503
    assert response.json['backend']=='postgres'

def test_postgres_url_uses_installed_psycopg3_driver():
    from app.database import normalize_database_url
    raw="postgresql://app_user:secret@ep-example.neon.tech/appdb?sslmode=require&channel_binding=require"
    normalized=normalize_database_url(raw)
    assert normalized.drivername=="postgresql+psycopg"
    assert normalized.host=="ep-example.neon.tech"
    assert normalized.database=="appdb"
    assert normalized.query=={"sslmode":"require","channel_binding":"require"}

def test_sqlite_test_database_url_is_preserved():
    from app.database import normalize_database_url
    assert normalize_database_url("sqlite://").drivername=="sqlite"
