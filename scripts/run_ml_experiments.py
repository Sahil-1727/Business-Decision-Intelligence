from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.analytics.engine import load_data
from src.machine_learning.repeat_purchase import run as run_repeat
from src.machine_learning.operational_models import run as run_operational
from src.decision_engine import sync_historical_model_recommendation

if __name__=="__main__":
    repeat=run_repeat(ROOT/"data/processed",ROOT/"models")
    print("Repeat purchase:",json.dumps({"selected_model":repeat.get("selected_model"),"test_prevalence":repeat.get("test_positive_rate"),"selected_test_metrics":repeat.get("selected_test_metrics"),"precision_at_k":repeat.get("precision_at_k")},indent=2))
    reports=run_operational(load_data(ROOT/"data/processed"),ROOT/"models")
    summary_path=ROOT/"data/processed/analytics/dashboard_summary.json"
    sync_historical_model_recommendation(summary_path,ROOT/"models")
    print("Operational model summary:",json.dumps({name:{"recommendation_status":r.get("recommendation_status",r.get("status")),"selected_model":r.get("selected_model"),"test_prevalence":r.get("test_prevalence"),"test_metrics":r.get("test_metrics")} for name,r in reports.items()},indent=2))
