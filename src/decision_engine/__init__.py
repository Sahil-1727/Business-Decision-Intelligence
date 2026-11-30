"""Evidence-backed, explicitly typed business recommendation helpers."""
from pathlib import Path
import json
import pandas as pd

def sync_historical_model_recommendation(summary_path,model_dir):
    """Add a retrospective delivery-risk recommendation only for a validated demo report."""
    summary_path=Path(summary_path); model_dir=Path(model_dir)
    summary=json.loads(summary_path.read_text())
    summary["recommendations"]=[r for r in summary.get("recommendations",[]) if r.get("type")!="ml_prediction"]
    report_path=model_dir/"delivery_delay_metrics.json"; predictions_path=model_dir/"delivery_delay_predictions.csv"
    if report_path.exists() and predictions_path.exists():
        report=json.loads(report_path.read_text())
        if report.get("recommendation_status")=="historical_demo_only":
            predictions=pd.read_csv(predictions_path)
            flagged=predictions[predictions.predicted_value>=report["threshold"]]
            actual=float(flagged.actual_label.mean()) if len(flagged) else 0.0
            kpis=summary["kpis"]
            summary["recommendations"].insert(0,{"type":"ml_prediction","title":"Historical delivery-risk demonstration","area":"Delivery risk model","affected":"Held-out March–October 2018 delivered orders","priority":"Low","problem":"The checkout-time model ranked historical test orders with elevated late-delivery probability.","evidence":f"{len(flagged):,} test orders crossed the validation-selected threshold; {actual:.1%} were actually late. Test PR-AUC {report['test_metrics']['pr_auc']:.3f} versus prevalence {report['test_prevalence']:.3f}.","action":"Use only to demonstrate how manual risk triage could be evaluated on new prospective data; do not auto-contact customers or change promises.","model_confidence":None,"limitation":f"Retrospective test cohort, conditional on delivered orders, modest discrimination, and substantial false-alert burden; the business dataset ends {kpis['dataset_end']}; no current orders or expected financial impact."})
    summary_path.write_text(json.dumps(summary,indent=2))
    return summary
