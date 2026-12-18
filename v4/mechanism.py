"""Recompute the visual features from exactly the same degraded pixels as drift.py."""
from metrics import OUT,ROOT,CKPT,w
from drift import CONDS,corrupt_frame
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    d=pd.read_csv(ROOT/'features/windows.csv')
    z=pd.read_csv(OUT/'drift_windows.csv').query("source=='uta'")
    clean=z[z.condition=='original'].set_index('row')
    ids=clean.index
    assert (z.failed==0).all() and len(ids)==81
    frames=[w.read_window(ROOT/d.npz_path[i])[0] for i in ids]
    encoder=w.backbone('cuda')
    mask=torch.ones((len(ids),16),dtype=torch.bool,device='cuda')
    rows=[]
    for c in CONDS:
        features=[]
        for i in range(0,len(ids),8):
            f=np.stack([corrupt_frame(img,c) for window in frames[i:i+8] for img in window])
            t=torch.from_numpy(f[:,:,:,::-1].copy()).permute(0,3,1,2).float()/255.
            features.append(encoder(((t-w.IMAGENET_MEAN)/w.IMAGENET_STD).cuda()).reshape(-1,16,576))
        x=torch.cat(features)
        dirty=z[z.condition==c].set_index('row').loc[ids]
        for seed in [42,43,44]:
            net,norm,*_=w.head(CKPT,'gru_prior',seed,'cuda')
            for tag,prior in [('fixed',clean),('recomputed',dirty)]:
                a=torch.tensor(norm.transform(prior[list(norm.columns)].to_numpy()),device='cuda')
                out=net(x,mask,a)
                pred=out.logits.argmax(1).cpu().numpy()*5
                rows.append(dict(condition=c,seed=seed,mode=tag,gate_mean=out.gate.mean().item(),
                                 gate_var=out.gate.var().item(),f1=f1_score(d.label.loc[ids],pred,average='macro')))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'mechanism.csv',index=False)
    print(df.groupby(['condition','mode']).mean())


if __name__=='__main__':
    main()
