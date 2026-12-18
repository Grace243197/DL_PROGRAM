"""Verify the release using included evidence only."""
import csv,hashlib,subprocess,sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score,auc,precision_recall_curve
home=Path(__file__).resolve().parent
root=home.parent
manifest=home/'SHA256SUMS'
if not manifest.exists():
    if not (root/'.git').exists():
        raise FileNotFoundError('Missing submission SHA256SUMS')
    print('Git checkout: verifying saved results without the ZIP manifest.')
for line in manifest.read_text(encoding='utf8').splitlines() if manifest.exists() else []:
    h,f=line.split('  ',1)
    assert hashlib.sha256((root/f).read_bytes()).hexdigest()==h,f
subprocess.run([sys.executable,'scripts/verify_final_results.py'],cwd=root,check=True)
v2=pd.read_csv(root/'v2/retrieval.csv').set_index('protocol')
assert v2.loc['within','video_hits']==3344 and round(v2.loc['block_48','macro_f1'],4)==.9677
for s in ['cv','test','val']:
    d=pd.read_csv(root/f'v3/pred_{s}.csv')
    if s=='cv':
        assert len(d)==22553 and d.subject_id.nunique()==60 and d.groupby('subject_id').fold.nunique().max()==1
    for row in pd.read_csv(root/'v3/summary.csv').query('split==@s').itertuples():
        assert np.isclose(f1_score(d.label,d[row.model],average='macro'),row.f1)
for seed in (2027,2028):
    d=pd.read_csv(root/f'v3/repeat_{seed}.csv')
    assert d.groupby('subject').fold.nunique().max()==1
    for row in pd.read_csv(root/'v3/repeat.csv').query('seed==@seed').itertuples():
        assert np.isclose(f1_score(d.label,d[row.model],average='macro'),row.f1)
s=pd.read_csv(root/'v4/scores.csv',float_precision='round_trip')
for r in pd.read_csv(root/'v4/operating_points.csv',float_precision='round_trip').itertuples():
    v=s[s.split=='val']
    t=s[s.split=='test']
    assert (v.loc[v.label!=10,r.model]>=r.threshold).mean()<=.05
    y=t.label==10
    hit=t[r.model]>=r.threshold
    assert hit[y].sum()==r.tp and hit[~y].sum()==r.fp
    a,b,_=precision_recall_curve(y,t[r.model])
    assert np.isclose(auc(b,a),r.pr_auc)
if manifest.exists():
    print('Archive hashes verified.')
print('V2 retrieval, V3 folds and V4 thresholds verified.')
