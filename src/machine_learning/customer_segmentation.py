"""Explainable RFM scoring and a stability-checked K-Means experiment."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.decomposition import PCA

FEATURES=["recency_days","order_count","monetary_brl"]

class QuantileClipper(BaseEstimator,TransformerMixin):
    def __init__(self, lower=.005, upper=.995): self.lower=lower; self.upper=upper
    def fit(self,X,y=None):
        X=np.asarray(X,dtype=float); self.low_=np.nanquantile(X,self.lower,axis=0); self.high_=np.nanquantile(X,self.upper,axis=0); return self
    def transform(self,X): return np.clip(np.asarray(X,dtype=float),self.low_,self.high_)

def make_cluster_pipeline(k=3,random_state=42):
    return Pipeline([("clip",QuantileClipper()),("log1p",FunctionTransformer(np.log1p,feature_names_out="one-to-one")),("scale",StandardScaler()),("kmeans",KMeans(n_clusters=k,random_state=random_state,n_init=10))])

def evaluate_clustering(customers, candidates=range(2,7), sample_size=4000, stability_size=12000):
    x=customers[FEATURES].astype(float).replace([np.inf,-np.inf],np.nan)
    x=x.fillna(x.median()).clip(lower=0)
    if len(x)<max(100,sample_size//2): return {"status":"unsupported","reason":"Too few customer observations for a useful cluster analysis."},None,None
    rng=np.random.default_rng(42); n=min(sample_size,len(x)); idx=rng.choice(len(x),n,replace=False); xs=x.iloc[idx]
    results=[]; fitted={}
    for k in candidates:
        pipe=make_cluster_pipeline(k)
        labels=pipe.fit_predict(x)
        # Silhouette is computed on a fixed sample to bound memory and runtime.
        labels_sample=labels[idx]
        sil=silhouette_score(pipe[:-1].transform(xs),labels_sample,sample_size=min(n,3000),random_state=42)
        shares=pd.Series(labels).value_counts(normalize=True)
        results.append({"k":k,"inertia":float(pipe.named_steps["kmeans"].inertia_),"silhouette":float(sil),"smallest_cluster_share":float(shares.min()),"cluster_sizes":{str(a):int(b) for a,b in pd.Series(labels).value_counts().items()}})
        fitted[k]=(pipe,labels)
    chosen=max(results,key=lambda r:r["silhouette"])["k"]
    pipe,labels=fitted[chosen]
    # Compare partitions from distinct random starts on the same fixed subsample.
    stab_idx=rng.choice(len(x),min(stability_size,len(x)),replace=False); xstab=x.iloc[stab_idx]
    stability_labels=[]
    for seed in (13,29,71):
        p=make_cluster_pipeline(chosen,seed); stability_labels.append(p.fit_predict(xstab))
    aris=[adjusted_rand_score(stability_labels[i],stability_labels[j]) for i in range(len(stability_labels)) for j in range(i+1,len(stability_labels))]
    stability=float(np.median(aris))
    meaningful=stability>=.8 and min(r["smallest_cluster_share"] for r in results if r["k"]==chosen)>=.03 and results[chosen-2]["silhouette"]>=.15
    customers_out=customers.copy(); customers_out["kmeans_cluster"]=labels
    profile=customers_out.groupby("kmeans_cluster").agg(customers=("customer_unique_id","nunique"),mean_recency_days=("recency_days","mean"),median_recency_days=("recency_days","median"),mean_orders=("order_count","mean"),median_orders=("order_count","median"),mean_spend_brl=("monetary_brl","mean"),median_spend_brl=("monetary_brl","median")).reset_index()
    for _,r in profile.iterrows():
        profile.loc[profile.kmeans_cluster.eq(r.kmeans_cluster),"cluster_label"]=("Repeat / higher spend" if r.mean_orders>=1.5 and r.mean_spend_brl>=customers.monetary_brl.median() else "Higher spend, mostly one-time" if r.mean_spend_brl>=customers.monetary_brl.quantile(.8) else "Lower spend / one-time")
    diagnostics={name:{"p50":float(x[name].quantile(.5)),"p95":float(x[name].quantile(.95)),"p995":float(x[name].quantile(.995)),"skew":float(x[name].skew())} for name in FEATURES}
    z=pipe[:-1].transform(x.iloc[idx]); pca=PCA(n_components=2,random_state=42); coords=pca.fit_transform(z)
    pca_frame=pd.DataFrame({"pc1":coords[:,0],"pc2":coords[:,1],"kmeans_cluster":labels[idx]})
    report={"status":"meaningful" if meaningful else "not_recommended","feature_set":FEATURES,"feature_diagnostics":diagnostics,"spearman_correlation":x.corr(method="spearman").round(4).to_dict(),"preprocessing":"clip each feature to training 0.5th–99.5th percentiles, log1p transform, standard scale; no redundant AOV feature","candidate_metrics":results,"selected_k":chosen,"median_pairwise_stability_ari":stability,"stability_runs":3,"minimum_cluster_share":min(r["smallest_cluster_share"] for r in results if r["k"]==chosen),"pca_explained_variance_ratio":pca.explained_variance_ratio_.tolist(),"interpretation":"Clusters are descriptive groupings, not predicted customer behaviors. Compare to rule-based RFM before use." if meaningful else "Silhouette, cluster size, or seed stability did not meet configured usefulness thresholds; retain RFM and do not use clusters in decision recommendations."}
    report["_pca_sample"]=pca_frame
    return report,(pipe if meaningful else None),profile

def run(customers_path,output_dir):
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True); customers=pd.read_csv(customers_path)
    report,pipe,profile=evaluate_clustering(customers)
    pca_sample=report.pop("_pca_sample",None)
    if pca_sample is not None:pca_sample.to_csv(out/"customer_cluster_pca_sample.csv",index=False)
    (out/"customer_clustering_metrics.json").write_text(json.dumps(report,indent=2,default=str))
    if profile is not None: profile.to_csv(out/"customer_cluster_profiles.csv",index=False)
    if pipe is not None:
        # Fit full-data labels using the exact pipeline and persist prediction-ready transforms.
        pipe.fit(customers[FEATURES].fillna(customers[FEATURES].median()).clip(lower=0))
        joblib.dump(pipe,out/"customer_clustering_pipeline.joblib")
        customers["kmeans_cluster"]=pipe.predict(customers[FEATURES].fillna(customers[FEATURES].median()).clip(lower=0))
        customers.to_csv(out/"customers_with_clusters.csv",index=False)
    return report

if __name__=="__main__":
    root=Path(__file__).resolve().parents[2]; print(json.dumps(run(root/"data/processed/analytics/customers.csv",root/"models"),indent=2))
