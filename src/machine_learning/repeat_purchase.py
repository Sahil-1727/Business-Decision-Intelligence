"""Leakage-aware repeat purchase experiment on chronological customer snapshots."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
import joblib

def make_snapshots(orders, items, customers, horizon_days=180):
    o=orders[orders.order_status.eq("delivered")].copy()
    o["order_purchase_timestamp"]=pd.to_datetime(o.order_purchase_timestamp,errors="coerce")
    c=customers[["customer_id","customer_unique_id"]]
    o=o.merge(c,on="customer_id",validate="many_to_one")
    items=items.merge(o[["order_id","customer_unique_id","order_purchase_timestamp"]],on="order_id",validate="many_to_one")
    cutoffs=pd.date_range("2017-01-01","2017-11-01",freq="MS")
    records=[]
    for cutoff in cutoffs:
        future_end=cutoff+pd.Timedelta(days=horizon_days)
        hist=o[o.order_purchase_timestamp.lt(cutoff)]
        future=o[(o.order_purchase_timestamp.ge(cutoff))&(o.order_purchase_timestamp.lt(future_end))]
        if hist.empty or future_end>o.order_purchase_timestamp.max(): continue
        hist_agg=hist.groupby("customer_unique_id").agg(order_count=("order_id","nunique"),last_order=("order_purchase_timestamp","max"),first_order=("order_purchase_timestamp","min"))
        hist_agg["recency_days"]=(cutoff-hist_agg.last_order).dt.days
        hist_agg["customer_tenure_days"]=(cutoff-hist_agg.first_order).dt.days
        historical_ids=set(hist.order_id)
        spent=items[items.order_id.isin(historical_ids)].groupby("customer_unique_id").price.sum()
        hist_agg["monetary_brl"]=spent
        target=future.groupby("customer_unique_id").order_id.nunique().gt(0).astype(int)
        hist_agg["target_repeat_180d"]=target.reindex(hist_agg.index,fill_value=0)
        hist_agg["snapshot_month"]=cutoff
        hist_agg=hist_agg.drop(columns=["last_order","first_order"])
        records.append(hist_agg.reset_index())
    return pd.concat(records,ignore_index=True) if records else pd.DataFrame()

def evaluate_snapshots(frame):
    if frame.empty: return {"status":"unsupported","reason":"No complete observation and 180-day outcome windows."},None
    val_start=pd.Timestamp("2017-06-01"); test_start=pd.Timestamp("2017-09-01")
    train=frame[frame.snapshot_month<val_start]
    validation=frame[(frame.snapshot_month>=val_start)&(frame.snapshot_month<test_start)]
    # One untouched holdout cohort avoids counting the same customer repeatedly in test metrics.
    test=frame[frame.snapshot_month.eq(test_start)]
    if any(part.empty or part.target_repeat_180d.nunique()<2 for part in (train,validation,test)):
        return {"status":"unsupported","reason":"Chronological train, validation, and test splits must each contain both outcomes; no reliable score can be reported."},None
    features=["order_count","recency_days","monetary_brl","customer_tenure_days"]
    prep=ColumnTransformer([("numeric",Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler())]),features)])
    models={"logistic_regression":LogisticRegression(class_weight="balanced",max_iter=1000),"random_forest":RandomForestClassifier(n_estimators=250,min_samples_leaf=10,class_weight="balanced_subsample",random_state=42),"hist_gradient_boosting":HistGradientBoostingClassifier(max_iter=100,class_weight="balanced",random_state=42)}
    results={}; fitted={}; selection={}
    def metrics(y,prob,threshold=.5):
        pred=(prob>=threshold).astype(int)
        return {"precision":precision_score(y,pred,zero_division=0),"recall":recall_score(y,pred,zero_division=0),"f1":f1_score(y,pred,zero_division=0),"roc_auc":roc_auc_score(y,prob),"pr_auc":average_precision_score(y,prob),"confusion_matrix":confusion_matrix(y,pred).tolist()}
    for name,est in models.items():
        pipe=Pipeline([("preprocess",prep),("model",est)])
        pipe.fit(train[features],train.target_repeat_180d)
        selection[name]=metrics(validation.target_repeat_180d,pipe.predict_proba(validation[features])[:,1])
        fitted[name]=pipe
    best=max(models,key=lambda n:selection[n]["pr_auc"])
    # Calibration and threshold selection use validation only; test is used once for final reporting.
    calibrator=CalibratedClassifierCV(FrozenEstimator(fitted[best]),method="sigmoid")
    calibrator.fit(validation[features],validation.target_repeat_180d)
    val_prob=calibrator.predict_proba(validation[features])[:,1]
    thresholds=np.unique(np.quantile(val_prob,np.linspace(.05,.95,91)))
    valid_thresholds=[]
    for threshold in thresholds:
        p=precision_score(validation.target_repeat_180d,val_prob>=threshold,zero_division=0)
        r=recall_score(validation.target_repeat_180d,val_prob>=threshold,zero_division=0)
        if p>=.03: valid_thresholds.append((2*p*r/(p+r) if p+r else 0,float(threshold),float(p),float(r)))
    if valid_thresholds:
        _,threshold,_,_=max(valid_thresholds)
    else:
        from sklearn.metrics import precision_recall_curve
        precision,recall,thresholds=precision_recall_curve(validation.target_repeat_180d,val_prob)
        f1_values=2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1],1e-12)
        threshold=float(thresholds[np.argmax(f1_values)]) if len(thresholds) else .5
    test_prob=calibrator.predict_proba(test[features])[:,1]
    for name in models:
        # Candidate comparison is probability ranking on untouched test; selection remains validation-only.
        prob=test_prob if name==best else fitted[name].predict_proba(test[features])[:,1]
        results[name]=metrics(test.target_repeat_180d,prob)
    results["baseline"]={"precision":float(test.target_repeat_180d.mean()),"recall":1.0,"f1":float(2*test.target_repeat_180d.mean()/(1+test.target_repeat_180d.mean())),"roc_auc":0.5,"pr_auc":float(test.target_repeat_180d.mean()),"confusion_matrix":None}
    test_metrics=metrics(test.target_repeat_180d,test_prob,threshold)
    topk={}
    for frac in (.01,.05,.10):
        count=max(1,int(np.ceil(len(test_prob)*frac)))
        precision_k=float(test.iloc[np.argsort(test_prob)[-count:]].target_repeat_180d.mean())
        topk[f"top_{int(frac*100)}_percent"]={"precision_at_k":precision_k,"k":count,"lift_over_prevalence":precision_k/max(float(test.target_repeat_180d.mean()),1e-12)}
    test_rate=test.target_repeat_180d.mean()
    train_rate=train.target_repeat_180d.mean()
    result={"status":"evaluated","target":"At least one delivered order in next 180 days","observation":"All delivered order/item history strictly before snapshot date","features":features,"horizon_days":180,"train_cutoff":"before 2017-06-01","validation_cutoff":"2017-06-01 through 2017-08-31","test_cutoff":"single 2017-09-01 customer cohort; complete 180-day windows only","train_rows":len(train),"validation_rows":len(validation),"test_rows":len(test),"train_positive_rate":float(train_rate),"validation_metrics":selection,"test_positive_rate":float(test_rate),"models":results,"selected_model":best,"calibration":"Sigmoid calibration fitted on validation predictions only","selected_threshold":threshold,"selected_test_metrics":test_metrics,"precision_at_k":topk,"decision_note":"Model selection, calibration, and threshold selection used validation only. Test is one snapshot cohort so each customer contributes once. Do not interpret no repeat in this window as confirmed churn."}
    return result,calibrator

def run(input_dir, output_dir):
    p=Path(input_dir); out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    data={x:pd.read_csv(p/f"{x}.csv") for x in ("orders","order_items","customers")}
    snapshots=make_snapshots(data["orders"],data["order_items"],data["customers"])
    snapshots.to_csv(out/"repeat_purchase_snapshots.csv",index=False)
    report,model=evaluate_snapshots(snapshots)
    (out/"repeat_purchase_metrics.json").write_text(json.dumps(report,indent=2,default=str))
    if model is not None: joblib.dump(model,out/"repeat_purchase_pipeline.joblib")
    return report

if __name__=="__main__":
    root=Path(__file__).resolve().parents[2]
    print(json.dumps(run(root/"data/processed",root/"models"),indent=2))
