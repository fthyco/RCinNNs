import torch, numpy as np
from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score
from diva.data import dataset_fingerprint
from predictive_evaluation import metrics as oldmetrics

def data(task,seed):
    if task=='BreastCancer':
        a=load_breast_cancer(); y=(a.target==0).astype(int) # malignancy positive
    elif task=='WineCultivarBinary':
        a=load_wine(); y=(a.target==0).astype(int) # cultivar class 0 vs rest; not Wine Quality
    else: raise ValueError(task)
    ids=np.arange(len(y)); dev,te=train_test_split(ids,test_size=.20,random_state=seed,stratify=y)
    tr,va=train_test_split(dev,test_size=.10,random_state=seed+1,stratify=y[dev])
    scaler=StandardScaler().fit(a.data[tr]); x=scaler.transform(a.data)
    sets=[(torch.tensor(x[i],dtype=torch.float64),torch.tensor(y[i],dtype=torch.float64)) for i in (tr,va,te)]
    h={k:dataset_fingerprint(*v) for k,v in zip(('train_sha256','validation_sha256','evaluation_sha256'),sets)}
    return *sets,h

def metrics(p,y,cond):
    r=oldmetrics(p,y,cond); pred=p>=.5; pos=y==1; neg=~pos
    r.update(auroc=float(roc_auc_score(y.numpy(),p.numpy())),average_precision=float(average_precision_score(y.numpy(),p.numpy())),sensitivity=float(pred[pos].double().mean()),specificity=float((~pred[neg]).double().mean()),n=len(y),positives=int(pos.sum()))
    return r
