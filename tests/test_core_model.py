from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from train_core_model import CORE_20, threshold_predict, scores
import numpy as np

def test_feature_count_and_exclusions():
 assert len(CORE_20)==len(set(CORE_20))==20
 assert not {'size_class','FIRE_SIZE','FIRE_YEAR','NWCG_GENERAL_CAUSE','CONT_DATE'} & set(CORE_20)

def test_threshold_predict():
 p=np.array([[.4,.1,.5],[.1,.3,.6],[.2,.45,.35]])
 assert threshold_predict(p,.55).tolist()==[0,2,1]
 assert threshold_predict(p,None).tolist()==[2,2,1]

def test_metrics():
 y=np.array([0,1,2,2]);p=np.array([0,1,2,0]);s=scores(y,p)
 assert s['large_recall']==.5 and s['large_precision']==1
