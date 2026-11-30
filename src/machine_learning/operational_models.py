"""Chronological delivery-delay and review-score prediction experiments."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score,
                             precision_recall_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator

CAT=["customer_state","seller_state","category"]
NUM=["item_count","seller_count","product_value_brl","freight_brl","mean_weight_g","estimated_days","purchase_weekday","purchase_month"]

def make_order_features(data):
    """One feature row/order. Inputs exclude all post-purchase and post-delivery facts."""
    orders=data["orders"].copy()
    for col in ("order_purchase_timestamp","order_estimated_delivery_date","order_approved_at","order_delivered_customer_date"):
        orders[col]=pd.to_datetime(orders[col],errors="coerce")
    eligible=orders[(orders.order_status.eq("delivered"))&orders.order_estimated_delivery_date.notna()&orders.order_delivered_customer_date.notna()].copy()
    eligible["late_target"]=(eligible.order_delivered_customer_date>eligible.order_estimated_delivery_date).astype(int)
    eligible["estimated_days"]=(eligible.order_estimated_delivery_date-eligible.order_purchase_timestamp).dt.total_seconds()/86400
    eligible["purchase_weekday"]=eligible.order_purchase_timestamp.dt.dayofweek
    eligible["purchase_month"]=eligible.order_purchase_timestamp.dt.month
    items=data["order_items"].merge(data["products"],on="product_id",how="left",validate="many_to_one")
    items=items.merge(data["category_translation"],on="product_category_name",how="left",validate="many_to_one")
    items=items.merge(data["sellers"],on="seller_id",how="left",validate="many_to_one")
    items["category"]=items.product_category_name_english.fillna(items.product_category_name).fillna("Unknown")
    agg=items.groupby("order_id").agg(item_count=("order_item_id","count"),seller_count=("seller_id","nunique"),product_value_brl=("price","sum"),freight_brl=("freight_value","sum"),mean_weight_g=("product_weight_g","mean"),category=("category",lambda s:s.mode().iat[0] if not s.mode().empty else "Unknown"),seller_state=("seller_state",lambda s:s.mode().iat[0] if not s.mode().empty else "Unknown")).reset_index()
    customers=data["customers"][["customer_id","customer_state"]]
    frame=eligible.merge(customers,on="customer_id",how="left",validate="many_to_one").merge(agg,on="order_id",how="left",validate="one_to_one")
    return frame[["order_id","order_purchase_timestamp","late_target",*CAT,*NUM]].replace([np.inf,-np.inf],np.nan)

def _metrics(y,prob,threshold=.5):
    pred=prob>=threshold
    p,r,_=precision_recall_curve(y,prob)
    return {"threshold":float(threshold),"precision":float(precision_score(y,pred,zero_division=0)),"recall":float(recall_score(y,pred,zero_division=0)),"f1":float(f1_score(y,pred,zero_division=0)),"roc_auc":float(roc_auc_score(y,prob)),"pr_auc":float(average_precision_score(y,prob)),"brier_score":float(brier_score_loss(y,prob)),"confusion_matrix":confusion_matrix(y,pred).tolist(),"precision_recall_curve":{"precision":p[::max(1,len(p)//100)].tolist(),"recall":r[::max(1,len(r)//100)].tolist()}}

def build_preprocessor(cat=CAT,num=NUM):
    return ColumnTransformer([("cat",Pipeline([("impute",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore",min_frequency=25,sparse_output=False))]),cat),
                              ("num",Pipeline([("impute",SimpleImputer(strategy="median",add_indicator=True)),("scale",StandardScaler())]),num)],remainder="drop")

def _temporal_parts(frame):
    # Validation and test periods each have complete future observations in this extract.
    train=frame[frame.order_purchase_timestamp < "2018-01-01"]
    validation=frame[(frame.order_purchase_timestamp >= "2018-01-01")&(frame.order_purchase_timestamp < "2018-03-01")]
    test=frame[frame.order_purchase_timestamp >= "2018-03-01"]
    return train,validation,test

def _evaluate_target(frame,target,cat=CAT,num=NUM,threshold_precision_floor=.12):
    train,val,test=_temporal_parts(frame)
    if any(d.empty or d[target].nunique()<2 for d in (train,val,test)):
        return {"status":"unsupported","reason":"Chronological train, validation and test partitions require both target classes."},None,None
    features=cat+num; ycol=target
    # Models fit only on pre-2018 data. Validation selects classifier/calibration/threshold.
    candidates={"dummy":DummyClassifier(strategy="prior"),"logistic_regression":LogisticRegression(max_iter=500,class_weight="balanced"),"random_forest":RandomForestClassifier(n_estimators=100,min_samples_leaf=30,max_depth=14,class_weight="balanced_subsample",random_state=42,n_jobs=1),"gradient_boosting":GradientBoostingClassifier(n_estimators=50,max_depth=1,subsample=.75,random_state=42),"hist_gradient_boosting":HistGradientBoostingClassifier(max_iter=60,max_leaf_nodes=15,class_weight="balanced",random_state=42)}
    # HGB uses dense one-hot features; this low-cardinality design remains bounded.
    prep=build_preprocessor(cat,num)
    reports={}; fitted={}
    for name,est in candidates.items():
        pipe=Pipeline([("preprocess",prep),("model",est)])
        pipe.fit(train[features],train[ycol])
        val_prob=pipe.predict_proba(val[features])[:,1]
        reports[name]={"validation":_metrics(val[ycol],val_prob),"prevalence_baseline_pr_auc":float(val[ycol].mean())}
        fitted[name]=pipe
    # Select on validation PR-AUC, leaving test untouched until final evaluation.
    selected=max((k for k in reports if k!="dummy"),key=lambda k:reports[k]["validation"]["pr_auc"])
    calibrator=CalibratedClassifierCV(FrozenEstimator(fitted[selected]),method="sigmoid")
    calibrator.fit(val[features],val[ycol]); calibrated_val=calibrator.predict_proba(val[features])[:,1]
    precision,recall,thresholds=precision_recall_curve(val[ycol],calibrated_val)
    choices=[]
    for t in thresholds:
        pred=calibrated_val>=t
        p=precision_score(val[ycol],pred,zero_division=0); r=recall_score(val[ycol],pred,zero_division=0)
        if p>=threshold_precision_floor: choices.append((r,float(t),float(p)))
    if choices: _,threshold,threshold_precision=max(choices)
    else:
        f1=[2*p*r/(p+r) if p+r else 0 for p,r in zip(precision[:-1],recall[:-1])]
        idx=int(np.argmax(f1)); threshold=float(thresholds[idx]); threshold_precision=float(precision[idx])
    test_prob=calibrator.predict_proba(test[features])[:,1]
    report={"status":"evaluated","target":ycol,"prediction_point":"At order creation, before fulfillment/delivery" if ycol=="late_target" else "After delivery is known but before review submission","feature_columns":features,"excluded_features":["actual delivery date/duration","review score/text","post-purchase order status","future seller or geography aggregates"],"split":{"train_before":"2018-01-01","validation":"2018-01-01 to 2018-02-28","test_from":"2018-03-01","train_rows":len(train),"validation_rows":len(val),"test_rows":len(test)},"train_prevalence":float(train[ycol].mean()),"validation_prevalence":float(val[ycol].mean()),"test_prevalence":float(test[ycol].mean()),"model_validation":reports,"selected_model":selected,"calibration":"Sigmoid calibration fit on validation only, with a frozen train-fit estimator","threshold_selection":f"Validation recall maximization subject to precision >= {threshold_precision_floor:.0%}; otherwise max validation F1","threshold":threshold,"validation_precision_at_threshold":threshold_precision,"test_metrics":_metrics(test[ycol],test_prob,threshold),"baseline_test_pr_auc":float(test[ycol].mean()),"training_cohort_rows":len(train)}
    # Fixed-model, test-set permutation importance is descriptive; it does not tune the model.
    importance=permutation_importance(calibrator,test[features],test[ycol],scoring="average_precision",n_repeats=2,random_state=42,n_jobs=1)
    report["permutation_importance_test"]=[{"feature":f,"importance_mean":float(v),"importance_std":float(s)} for f,v,s in sorted(zip(features,importance.importances_mean,importance.importances_std),key=lambda z:-z[1])]
    baseline=float(test[ycol].mean()); lift=report["test_metrics"]["pr_auc"]/max(baseline,1e-12)
    useful=(lift>=1.2 and report["test_metrics"]["roc_auc"]>=.62 and report["test_metrics"]["precision"]>=baseline)
    report["pr_auc_lift_over_baseline"]=float(lift)
    report["recommendation_status"]="historical_demo_only" if useful else "exploratory_only"
    report["business_tradeoff"]="Validation threshold favors recall while meeting the selected precision floor. At test time false alerts consume investigation capacity and missed positives lose an opportunity for intervention. Historical evidence does not establish prospective benefit."
    predictions=pd.DataFrame({"entity_id":test.order_id.astype(str),"model_name":"delivery_delay" if ycol=="late_target" else "review_dissatisfaction","predicted_value":test_prob,"model_confidence":np.maximum(test_prob,1-test_prob),"actual_label":test[ycol].astype(int),"prediction_date":test.order_purchase_timestamp.dt.date.astype(str)})
    return report,calibrator,predictions

def build_review_frame(order_features,reviews):
    score=reviews.groupby("order_id",as_index=False).review_score.mean()
    frame=order_features.merge(score,on="order_id",how="inner",validate="one_to_one")
    frame["dissatisfied_target"]=(frame.review_score<=2).astype(int)
    return frame.drop(columns=["review_score","late_target"])

def run(data,output_dir):
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    features=make_order_features(data)
    reports={}; models={}; predictions={}
    reports["delivery_delay"],models["delivery_delay"],predictions["delivery_delay"]=_evaluate_target(features,"late_target",threshold_precision_floor=.15)
    review=build_review_frame(features,data["reviews"])
    reports["review_dissatisfaction"],models["review_dissatisfaction"],predictions["review_dissatisfaction"]=_evaluate_target(review,"dissatisfied_target",threshold_precision_floor=.20)
    for name,report in reports.items():
        (out/f"{name}_metrics.json").write_text(json.dumps(report,indent=2,default=str))
        if models[name] is not None and report.get("recommendation_status")=="historical_demo_only":
            joblib.dump(models[name],out/f"{name}_pipeline.joblib")
            predictions[name].to_csv(out/f"{name}_predictions.csv",index=False)
        else:
            (out/f"{name}_pipeline.joblib").unlink(missing_ok=True)
            (out/f"{name}_predictions.csv").unlink(missing_ok=True)
    return reports

if __name__=="__main__":
    from src.analytics.engine import load_data
    root=Path(__file__).resolve().parents[2]
    print(json.dumps(run(load_data(root/"data/processed"),root/"models"),indent=2))
