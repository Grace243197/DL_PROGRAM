"""Frozen UTA Frame classifier evaluated on independent NTHU mirror images."""
from metrics import OUT,ROOT,CKPT,w
import pandas as pd
import numpy as np
import torch
from sklearn.metrics import f1_score,roc_auc_score,recall_score


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    p=ROOT/'features/nthu_ddd'
    d=pd.read_csv(p/'index.csv')
    valid=np.load(p/'valid.npy').astype(bool)
    np.testing.assert_array_equal(valid,d.detected)
    x=torch.from_numpy(np.load(p/'features.npy')[valid]).float().unsqueeze(1)
    df=d[valid].copy()
    rows=[]
    for seed in [42,43,44]:
        model,*_=w.head(CKPT,'frame',seed,'cpu')
        logits=torch.cat([model(b,torch.ones(len(b),1,dtype=torch.bool)).logits for b in x.split(512)])
        # Direct binary comparison of endpoint logits. No NTHU fitting or threshold tuning.
        df[f'p{seed}']=logits[:,[0,2]].softmax(1)[:,1].numpy()
        for key,sub in [('all',df),*df.groupby('subject')]:
            y=sub.label.to_numpy()
            proba=sub[f'p{seed}'].to_numpy()
            pred=proba>=.5
            r=recall_score(y,pred,average=None)
            rows.append(dict(seed=seed,subject=key,n=len(y),macro_f1=f1_score(y,pred,average='macro'),
                auc=roc_auc_score(y,proba),alert=r[0],drowsy=r[1]))
    pd.DataFrame(rows).to_csv(OUT/'external.csv',index=False)
    df[['subject','label','p42','p43','p44']].to_csv(OUT/'external_scores.csv',index_label='row')
    print(pd.DataFrame(rows).query("subject=='all'"))


if __name__=='__main__':
    main()
