import json
import pandas as pd
from src.decision_engine import sync_historical_model_recommendation

def test_only_validated_historical_model_creates_model_recommendation(tmp_path):
    summary=tmp_path/'summary.json'; models=tmp_path/'models';models.mkdir()
    summary.write_text(json.dumps({"kpis":{"dataset_end":"2018-10-17"},"recommendations":[{"type":"rule_based"}]}))
    (models/'delivery_delay_metrics.json').write_text(json.dumps({"recommendation_status":"exploratory_only"}))
    assert len(sync_historical_model_recommendation(summary,models)['recommendations'])==1
    (models/'delivery_delay_metrics.json').write_text(json.dumps({"recommendation_status":"historical_demo_only","threshold":.5,"test_metrics":{"pr_auc":.2},"test_prevalence":.1}))
    pd.DataFrame([{"predicted_value":.7,"actual_label":1}]).to_csv(models/'delivery_delay_predictions.csv',index=False)
    result=sync_historical_model_recommendation(summary,models)
    assert result['recommendations'][0]['type']=='ml_prediction'
    assert 'no current orders' in result['recommendations'][0]['limitation']
