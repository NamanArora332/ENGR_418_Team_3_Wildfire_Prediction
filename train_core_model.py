"""ENGR 418 Team 3 | Core-20 models, temporal validation and diagnostics.
Run from repository root. Never use post-event metadata as model inputs.
"""
import argparse, json, hashlib, time, platform
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn, xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (f1_score, recall_score, precision_score, accuracy_score, balanced_accuracy_score, confusion_matrix, average_precision_score, precision_recall_curve, classification_report)
from sklearn.utils.class_weight import compute_class_weight
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import sparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
from wildfire.columns import assert_no_leakage, feature_columns
from wildfire.splits import year_split
CORE_20=['Popo_1km','GHM','No_FireStation_10.0km','SDI','road_common_name_dis','EVT','EVC','CheatGrass','NDVI-1day','Slope_1km','Elevation','vpd','erc','fm100','vs','NPL','doy_sin','doy_cos','LATITUDE','LONGITUDE']
LABELS=[0,1,2]; NAMES=['Small','Medium','Large']; SEED=42

def scores(y,p,prob=None):
 return dict(macro_f1=f1_score(y,p,average='macro',labels=LABELS,zero_division=0),large_recall=recall_score(y,p,labels=[2],average='macro',zero_division=0),large_precision=precision_score(y,p,labels=[2],average='macro',zero_division=0),accuracy=accuracy_score(y,p),balanced_accuracy=balanced_accuracy_score(y,p),large_ap=average_precision_score(y==2,prob[:,2]) if prob is not None else None)

def threshold_predict(prob,t=None):
 return prob.argmax(1) if t is None else np.where(prob[:,2]>=t,2,prob[:,:2].argmax(1))

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--policy',type=Path,required=True);p.add_argument('--output',type=Path,default=Path('results/core_model'));p.add_argument('--jobs',type=int,default=4);p.add_argument('--decoded-pickle',type=Path,help='Optional trusted local decoded copy for environment without pyarrow; never use untrusted pickle');a=p.parse_args();out=a.output;out.mkdir(parents=True,exist_ok=True)
 policy=pd.read_csv(a.policy);assert_no_leakage(CORE_20,policy);assert set(CORE_20)<=set(feature_columns(policy,'at_discovery'))
 df=pd.read_pickle(a.decoded_pickle) if a.decoded_pickle else pd.read_parquet(a.data,columns=CORE_20+['FIRE_YEAR','size_class','STATE','NWCG_GENERAL_CAUSE','FIRE_SIZE','FOD_ID'])
 assert df.FOD_ID.is_unique and (np.select([df.FIRE_SIZE<10,df.FIRE_SIZE<300],[0,1],default=2)==df.size_class).all()
 train,val,test=year_split(df); ys=[d.size_class.to_numpy(dtype=int) for d in (train,val,test)];ytr,yv,yt=ys
 counts=pd.crosstab(df.FIRE_YEAR,df.size_class);counts.to_csv(out/'year_counts.csv');pd.DataFrame([dict(split=s,**{n:int((y==i).sum()) for i,n in enumerate(NAMES)},total=len(y)) for s,y in zip(['train','validation','test'],ys)]).to_csv(out/'split_counts.csv',index=False)
 cw=compute_class_weight('balanced',classes=np.array(LABELS),y=ytr);weight=cw[ytr];print('weights',cw,flush=True)
 cat=['EVT','EVC'];num=[c for c in CORE_20 if c not in cat];pre=ColumnTransformer([('num',SimpleImputer(strategy='median',add_indicator=True),num),('cat',OneHotEncoder(handle_unknown='infrequent_if_exist',min_frequency=100,sparse_output=True,dtype=np.float32),cat)],sparse_threshold=1.0)
 Xtr=pre.fit_transform(train[CORE_20]).astype(np.float32);Xv=pre.transform(val[CORE_20]).astype(np.float32);Xt=pre.transform(test[CORE_20]).astype(np.float32)
 # Dense zero values preserve one-hot absence and legitimate numerical zeros for XGBoost.
 Xtr=Xtr.toarray() if sparse.issparse(Xtr) else Xtr;Xv=Xv.toarray() if sparse.issparse(Xv) else Xv;Xt=Xt.toarray() if sparse.issparse(Xt) else Xt
 names=pre.get_feature_names_out(); groups=[str(n).split('__',1)[1] for n in names];groups=[next((c for c in cat if n.startswith(c+'_')),n.removeprefix('missingindicator_')) for n in groups]
 results=[]; models={}; vp={}; specs={};
 def fit(name,model,xtr,xv,wt=None):
  start=time.time();model.fit(xtr,ytr,**({'sample_weight':wt} if wt is not None else {}));prob=model.predict_proba(xv);models[name]=model;vp[name]=prob;specs[name]=model.get_params();r=dict(model=name,split='validation',threshold=None,**scores(yv,prob.argmax(1),prob),seconds=round(time.time()-start,2));results.append(r);print(r,flush=True)
 imp=SimpleImputer(strategy='median');ztr=imp.fit_transform(train[['vpd','NDVI-1day']]);zv=imp.transform(val[['vpd','NDVI-1day']]);zt=imp.transform(test[['vpd','NDVI-1day']]);
 fit('tree_2_proxy',DecisionTreeClassifier(max_leaf_nodes=4,random_state=SEED),ztr,zv)
 fit('tree_20',DecisionTreeClassifier(max_leaf_nodes=4,random_state=SEED),Xtr,Xv)
 def rf(depth,weighted,leaf=10):return RandomForestClassifier(n_estimators=60,max_depth=depth,min_samples_leaf=leaf,max_features='sqrt',class_weight='balanced' if weighted else None,random_state=SEED,n_jobs=a.jobs)
 def xb(depth,trees):return xgb.XGBClassifier(n_estimators=trees,max_depth=depth,learning_rate=.1,subsample=.85,colsample_bytree=.85,tree_method='hist',objective='multi:softprob',eval_metric='mlogloss',random_state=SEED,n_jobs=a.jobs,verbosity=0)
 fit('rf_unweighted',rf(14,False),Xtr,Xv)
 fit('rf_weighted_d14',rf(14,True),Xtr,Xv)
 fit('rf_weighted_d20',rf(20,True,5),Xtr,Xv)
 fit('xgb_unweighted',xb(5,120),Xtr,Xv)
 fit('xgb_weighted_d5',xb(5,120),Xtr,Xv,weight)
 fit('xgb_weighted_d7',xb(7,160),Xtr,Xv,weight)
 # Threshold scan on validation only. Include argmax as candidate.
 sweep=[]; choices=[]
 for name in ['rf_weighted_d14','rf_weighted_d20','xgb_weighted_d5','xgb_weighted_d7']:
  for t in [None]+list(np.round(np.arange(.10,.96,.05),2)):
   s=scores(yv,threshold_predict(vp[name],t),vp[name]);r=dict(model=name,threshold=t,**s);sweep.append(r);choices.append(r)
 best=max(choices,key=lambda r:(r['macro_f1'],r['large_recall'])); winner=best['model'];thr=best['threshold'];print('winner',best,flush=True)
 pd.DataFrame(sweep).to_csv(out/'threshold_sweep.csv',index=False)
 # Test scored after validation decision; compare ladder rows without changing winner.
 tp={};preds={}
 for name,model in models.items():
  prob=model.predict_proba(zt if name=='tree_2_proxy' else Xt);tp[name]=prob;preds[name]=prob.argmax(1);results.append(dict(model=name,split='test',threshold=None,**scores(yt,preds[name],prob)))
 for family in ['rf','xgb']:
  selected=max((r for r in choices if r['model'].startswith(family)),key=lambda r:(r['macro_f1'],r['large_recall'])); name=selected['model'];t=selected['threshold'];lab=family+'_selected';pred=threshold_predict(tp[name],t);results.append(dict(model=lab,split='validation',threshold=t,**scores(yv,threshold_predict(vp[name],t),vp[name])));results.append(dict(model=lab,split='test',threshold=t,**scores(yt,pred,tp[name])));preds[lab]=pred
 pred=threshold_predict(tp[winner],thr);probs=tp[winner];results.append(dict(model='core_selected',split='validation',threshold=thr,**scores(yv,threshold_predict(vp[winner],thr),vp[winner])));results.append(dict(model='core_selected',split='test',threshold=thr,**scores(yt,pred,probs)))
 maj=np.full(len(yt),np.bincount(ytr).argmax());results.append(dict(model='majority',split='test',threshold=None,**scores(yt,maj)))
 pd.DataFrame(results).to_csv(out/'model_metrics.csv',index=False);cm=confusion_matrix(yt,pred,labels=LABELS);pd.DataFrame(cm,index=NAMES,columns=NAMES).to_csv(out/'confusion_matrix.csv');pd.DataFrame(classification_report(yt,pred,labels=LABELS,target_names=NAMES,output_dict=True,zero_division=0)).T.to_csv(out/'class_report.csv')
 for col in ['STATE','NWCG_GENERAL_CAUSE','FIRE_YEAR']:
  rs=[]
  for value,ix in test.reset_index(drop=True).groupby(col).indices.items():
   truth=yt[ix];pr=pred[ix];rs.append(dict(group=value,n=len(ix),large_actual=int((truth==2).sum()),large_predicted=int((pr==2).sum()),large_missed=int(((truth==2)&(pr!=2)).sum()),large_false_alarms=int(((truth!=2)&(pr==2)).sum()),**scores(truth,pr,probs[ix])))
  pd.DataFrame(rs).to_csv(out/f'errors_{col}.csv',index=False)
 meta=dict(winner=winner,threshold=thr,seed=SEED,weights=cw.tolist(),features=CORE_20,expanded_features=len(names),n_rows=len(df),split_years={'train':[2011,2016],'validation':[2017,2018],'test':[2019,2020]},data_sha256=hashlib.file_digest(a.data.open('rb'),'sha256').hexdigest(),policy_sha256=hashlib.file_digest(a.policy.open('rb'),'sha256').hexdigest(),versions={'python':platform.python_version(),'sklearn':sklearn.__version__,'xgboost':xgb.__version__,'pandas':pd.__version__},parameters=specs,decoder='local flat Parquet fallback' if a.decoded_pickle else 'pandas/pyarrow')
 (out/'metadata.json').write_text(json.dumps(meta,indent=2,default=str));
 fig,ax=plt.subplots(figsize=(5.8,4.4));im=ax.imshow(cm,cmap='Blues');ax.set(xticks=range(3),yticks=range(3),xticklabels=NAMES,yticklabels=NAMES,xlabel='Predicted',ylabel='Actual',title='Selected core model | held-out test');
 for i in range(3):
  for j in range(3):ax.text(j,i,f'{cm[i,j]:,}',ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
 fig.tight_layout();fig.savefig(out/'confusion_matrix.png',dpi=180);plt.close(fig)
 fig,ax=plt.subplots(figsize=(6.2,4));
 for name in ['rf_weighted_d14','rf_weighted_d20','xgb_weighted_d5','xgb_weighted_d7']:
  pp,rr,_=precision_recall_curve(yt==2,tp[name][:,2]);ax.plot(rr,pp,label=name)
 ax.axhline((yt==2).mean(),ls='--',c='grey',label='Large prevalence');ax.set(xlabel='Large-fire recall',ylabel='Large-fire precision',title='Held-out large-fire precision–recall',ylim=(0,1));ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/'precision_recall.png',dpi=180);plt.close(fig)
 # Exact XGBoost TreeSHAP contributions, raw multiclass margins. Explain best XGB even if RF wins.
 xname=max((r for r in choices if r['model'].startswith('xgb')),key=lambda r:(r['macro_f1'],r['large_recall']))['model'];sample=np.random.default_rng(SEED).choice(len(yt),size=min(1000,len(yt)),replace=False);booster=models[xname].get_booster();contrib=booster.predict(xgb.DMatrix(Xt[sample]),pred_contribs=True,strict_shape=True);marg=booster.predict(xgb.DMatrix(Xt[sample]),output_margin=True,strict_shape=True);assert np.allclose(contrib.sum(axis=-1),marg,atol=1e-4);print('SHAP additivity checked',flush=True)
 def summarize(contrib,model,units):
  rs=[]
  for g in CORE_20:
   ix=[i for i,k in enumerate(groups) if k==g];assert ix;v=contrib[:,:,ix].sum(axis=2);rs.append(dict(feature=g,mean_abs_large=float(np.abs(v[:,2]).mean()),mean_abs_all=float(np.abs(v).mean())))
  d=pd.DataFrame(rs).sort_values('mean_abs_large',ascending=False);d.to_csv(out/f'shap_{model}.csv',index=False);fig,ax=plt.subplots(figsize=(7,4.8));top=d.head(12).iloc[::-1];ax.barh(top.feature,top.mean_abs_large,color='#217c83');ax.set(xlabel=f'Mean |grouped SHAP| ({units})',title=f'Large class | {model}');fig.tight_layout();fig.savefig(out/f'shap_{model}.png',dpi=180);plt.close(fig)
 summarize(contrib[:,:,:-1],xname,'raw margin');meta.update(shap_model=xname,shap_n=len(sample),shap_additivity_verified=True)
 if winner.startswith('rf'):
  try:
   import shap
   ridx=sample[:200];v=shap.TreeExplainer(models[winner]).shap_values(Xt[ridx],check_additivity=False);v=np.stack(v,axis=1) if isinstance(v,list) else np.moveaxis(v,-1,1);summarize(v,winner,'probability');meta['rf_shap_n']=len(ridx)
  except Exception as e:meta['rf_shap_error']=str(e);print('RF SHAP unavailable',e,flush=True)
 (out/'metadata.json').write_text(json.dumps(meta,indent=2,default=str));print('DONE',flush=True)
if __name__=='__main__':main()
