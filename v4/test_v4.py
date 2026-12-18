from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import f1_score,roc_auc_score
from metrics import OUT,measure,point
from drift import delta


def test_boundary_ties():
    y=np.zeros(40,bool)
    p=np.ones(40)
    assert (p>=point(y,p)).sum()==0
    p=np.arange(40,dtype=float)
    assert (p>=point(y,p)).sum()==2


def test_operating_points():
    s=pd.read_csv(OUT/'scores.csv',float_precision='round_trip')
    assert len(s)==6944 and len(s[s.split=='test'])==3323
    assert s.groupby('subject_id').split.nunique().max()==1
    rows=pd.read_csv(OUT/'operating_points.csv')
    assert len(rows)==18
    for r in rows.itertuples():
        assert r.val_fpr<=.05
        for k,v in measure(s,s[r.model].to_numpy()).items():
            assert np.isclose(v,getattr(r,k))


def test_identity():
    a=pd.read_csv(OUT/'weights.csv')
    assert len(a)==12 and a.sha256.nunique()==12
    np.testing.assert_allclose(a.actual,a.logged,atol=1e-5)


def test_drift():
    a=pd.read_csv(OUT/'drift_windows.csv')
    assert len(a)==81*5+192*3
    assert a.query("condition=='original'").ear.sum()==0
    assert delta(np.array([[0.,0,179,0,0]]),np.array([[0.,0,-179,0,0]]))[0,2]==2
    m=pd.read_csv(OUT/'mechanism.csv')
    assert len(m)==30
    assert m.query("mode=='fixed'").groupby('seed').gate_mean.std().max()<1e-6


def test_external():
    d=pd.read_csv(OUT/'external_scores.csv')
    assert len(d)==17826 and d.subject.nunique()==4
    for r in pd.read_csv(OUT/'external.csv').query("subject=='all'").itertuples():
        p=d[f'p{r.seed}']
        assert np.isclose(r.macro_f1,f1_score(d.label,p>=.5,average='macro'))
        assert np.isclose(r.auc,roc_auc_score(d.label,p),atol=.00001)
