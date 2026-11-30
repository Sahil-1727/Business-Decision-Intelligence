from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.analytics.engine import load_data, build_analytics, write_outputs
from src.machine_learning.customer_segmentation import run as run_customer_clustering
import pandas as pd

if __name__ == "__main__":
    result = build_analytics(load_data(ROOT / "data/processed"))
    write_outputs(result, ROOT / "data/processed/analytics")
    clustering=run_customer_clustering(ROOT/"data/processed/analytics/customers.csv",ROOT/"models")
    if clustering.get("status")=="meaningful":
        result["customers"]=pd.read_csv(ROOT/"models/customers_with_clusters.csv")
        write_outputs(result,ROOT/"data/processed/analytics")
    print("Customer clustering:",clustering.get("status"),clustering.get("interpretation",clustering.get("reason")))
    print("Analytics written to data/processed/analytics")
    print(result["kpis"])
