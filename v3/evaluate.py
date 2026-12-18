"""Audit predictions, aggregate held-out subjects and pair each against RF."""
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, recall_score, cohen_kappa_score
from signals import HERE, load, lag_indices
from trees import partitions


def collect(d):
    frames = []
    for part,tr,te in partitions(d):
        assert not set(d.subject_id.iloc[tr]) & set(d.subject_id.iloc[te])
        trees, nn = [pd.read_csv(HERE/f"{prefix}_{part}.csv") for prefix in ("trees","nn")]
        for df in (trees,nn):
            np.testing.assert_array_equal(df.row,te)
        result = d.iloc[te][["subject_id","video_key","window_index","label","split"]].copy()
        result["fold"] = part
        probs = {k:trees[[k+str(i) for i in range(3)]].to_numpy() for k in ("rf","short","multi")}
        seeds = [nn[[f"net{s}_{i}" for i in range(3)]].to_numpy() for s in (42,43,44)]
        probs["net"] = np.mean(seeds,axis=0)
        probs["fusion"] = (probs["multi"]+probs["net"])/2
        ix = lag_indices(result)
        mask = (ix>=0)[:,:,None]
        probs["smooth"] = (probs["rf"][ix.clip(0)]*mask).sum(1)/mask.sum(1)
        probs["blend"] = (probs["smooth"]+probs["multi"])/2
        for k,p in probs.items():
            assert (p>=0).all()
            np.testing.assert_allclose(p.sum(1),1,atol=1e-6)
            result[k] = p.argmax(1)*5
            result[k+"_brier"] = ((p-np.eye(3)[result.label.to_numpy()//5])**2).sum(1)
        frames.append(result)
    cv = pd.concat(frames[1:]).sort_index()
    np.testing.assert_array_equal(cv.index,d.index)
    return frames[0],cv


def bootstrap(df,k,w):
    matrices = [confusion_matrix(g.label,g[k],labels=[0,5,10]) for _,g in df.groupby("subject_id")]
    c = np.einsum("ij,jab->iab",w,np.array(matrices))
    return (2*c.diagonal(axis1=1,axis2=2)/np.maximum(c.sum(1)+c.sum(2),1)).mean(1)


def main():
    d = load()
    official,cv = collect(d)
    rows = []
    for name,df in [("val",official[official.split=="val"]),("test",official[official.split=="test"]),("cv",cv)]:
        df.to_csv(HERE/f"pred_{name}.csv",index_label="row")
        n = df.subject_id.nunique()
        w = np.random.default_rng(42).multinomial(n,[1/n]*n,size=5000)
        base = bootstrap(df,"rf",w)
        for k in ("rf","short","multi","net","fusion","smooth","blend"):
            lo,hi = np.quantile(bootstrap(df,k,w)-base,[.025,.975])
            r = recall_score(df.label,df[k],average=None)
            rows.append(dict(split=name,model=k,f1=f1_score(df.label,df[k],average="macro"),
                lo=lo,hi=hi,alert=r[0],low=r[1],drowsy=r[2],
                qwk=cohen_kappa_score(df.label,df[k],weights="quadratic"),brier=df[k+"_brier"].mean()))
    out = pd.DataFrame(rows)
    print(out.round(4).to_string(index=False))
    out.to_csv(HERE/"summary.csv",index=False)


if __name__=="__main__":
    main()

