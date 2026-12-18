"""Re-score on cached features, keeping operating points independent of test labels."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_curve, auc, average_precision_score, f1_score
from sklearn.ensemble import RandomForestClassifier

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'v3')]
import w16_models as w
from signals import lag_indices
CACHE=ROOT/'features/mobilenet_v3_small_16x576'
CKPT=ROOT/'experiments/w14/clean/checkpoints'


def point(y,p):
    # Reject ties at the boundary as a unit, even when all negatives tie.
    neg=np.sort(p[~y])
    return np.nextafter(neg[-1-len(neg)//20],np.inf)


def measure(d,p):
    assert np.isfinite(p).all()
    y=d.label.to_numpy()==10
    va=d.split.to_numpy()=='val'
    te=d.split.to_numpy()=='test'
    t=point(y[va],p[va])
    hit=p>=t
    precision,recall,_=precision_recall_curve(y[te],p[te])
    return dict(threshold=t,val_fpr=hit[va&~y].mean(),test_fpr=hit[te&~y].mean(),
                recall=hit[te&y].mean(),pr_auc=auc(recall,precision),
                ap=average_precision_score(y[te],p[te]),tp=hit[te&y].sum(),fp=hit[te&~y].sum())


@torch.inference_mode()
def run():
    torch.set_num_threads(3)
    df=pd.read_csv(CACHE/'index.csv')
    assert np.array_equal(df.cache_row,np.arange(len(df)))
    base=pd.read_csv(ROOT/'features/windows.csv')
    np.testing.assert_array_equal(base.npz_path,df.npz_path)
    tr=df.split=='train'
    d=df[~tr]
    assert set(df[tr].subject_id).isdisjoint(d.subject_id) and set(d[d.split=='val'].subject_id).isdisjoint(d[d.split=='test'].subject_id)
    scores=d[['subject_id','split','label']].copy()
    device='cuda' if torch.cuda.is_available() else 'cpu'
    feat=torch.from_numpy(np.load(CACHE/'features.npy',mmap_mode='r')[d.index]).float().to(device)
    mask=torch.from_numpy(np.load(CACHE/'valid_mask.npy')[d.index]).bool().to(device)
    runs=pd.read_csv(CKPT.parent/'runs.csv')
    rows=[]
    for seed in [42,43,44]:
        x=df.loc[:,'detection_failure_rate':].to_numpy()
        model=RandomForestClassifier(n_estimators=300,min_samples_leaf=2,class_weight='balanced_subsample',random_state=seed,n_jobs=6)
        model.fit(x[tr],df.label[tr])
        scores[f'rf_{seed}']=model.predict_proba(x[~tr])[:,2]
        for cell,(_,use) in w.CELLS.items():
            net,norm,_,ident=w.head(CKPT,cell,seed,device)
            a=torch.tensor(norm.transform(d[list(norm.columns)].to_numpy()),device=device) if use else None
            pred=torch.cat([net(feat[i:i+128],mask[i:i+128],a[i:i+128] if use else None).logits.softmax(1)
                            for i in range(0,len(d),128)]).cpu().numpy()
            test=(d.split=='test').to_numpy()
            f=f1_score(d.label.to_numpy()[test],pred[test].argmax(1)*5,average='macro')
            ref=runs[(runs.cell==cell)&(runs.seed==seed)].test_macro_f1.iloc[0]
            rows.append(dict(cell=cell,seed=seed,actual=f,logged=ref,**ident))
            scores[f'{cell}_{seed}']=pred[:,2].astype(float)
        print(seed,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'weights.csv',index=False)
    v=pd.read_csv(ROOT/'v3/trees_official.csv')
    np.testing.assert_array_equal(v.row,d.index)
    np.testing.assert_allclose(v.rf2,scores.rf_42,atol=1e-7)
    idx=lag_indices(d)
    scores['smooth']=(v.rf2.to_numpy()[idx.clip(0)]*(idx>=0)).sum(1)/(idx>=0).sum(1)
    scores['multi']=v.multi2.to_numpy()
    scores['blend']=(scores.smooth+scores.multi)/2
    scores.to_csv(OUT/'scores.csv',index_label='row')
    stats=pd.DataFrame([dict(model=k,**measure(d,scores[k].to_numpy())) for k in scores.columns[3:]])
    stats.to_csv(OUT/'operating_points.csv',index=False)
    print(stats.round(4).to_string(index=False))


if __name__=='__main__':
    run()
