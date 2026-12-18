"""Cross-check saved predictions and estimate paired subject-bootstrap intervals."""
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from protocols import OUT, score, load


def bootstrap(df, model, weights):
    matrices = np.array([[confusion_matrix(part.label, part[f"{model}_{seed}"], labels=[0,5,10])
                          for _,part in df.groupby("subject_id")] for seed in [42,43,44]])
    cm = np.einsum("bn,snij->bsij",weights,matrices)
    denom = cm.sum(-1)+cm.sum(-2)
    return (2*cm.diagonal(axis1=-2,axis2=-1)/np.maximum(denom,1)).mean((1,2))


def main():
    d = load()
    test = d[d.split=="test"]
    assert test.subject_id.nunique()==9
    weights = np.random.default_rng(42).multinomial(9,[1/9]*9,size=5000)
    rows = []
    for family,base,count in [("rf","original",4),("visual","frozen",2)]:
        df = pd.read_csv(OUT/f"{family}_predictions.csv")
        runs = pd.read_csv(OUT/f"{family}.csv")
        if family=="rf":
            df = df[df.split=="test"]
            runs = runs[runs.split=="test"]
        np.testing.assert_array_equal(df.cache_row,test.cache_row)
        np.testing.assert_array_equal(df.label,test.label)
        np.testing.assert_array_equal(df.subject_id,test.subject_id.astype(int))
        assert runs.model.nunique()==count
        ref = bootstrap(df,base,weights)
        for model,part in runs.groupby("model"):
            assert sorted(part.seed)==[42,43,44]
            for r in part.itertuples():
                for k,v in score(df.label,df[f"{model}_{r.seed}"]).items():
                    np.testing.assert_allclose(v,getattr(r,k))
            delta = bootstrap(df,model,weights)-ref
            lo,hi = np.quantile(delta,[.025,.975])
            rows.append(dict(model=model,test_f1=part.macro_f1.mean(),sd=part.macro_f1.std(),
                delta=part.macro_f1.mean()-runs[runs.model==base].macro_f1.mean(),
                lo=lo,hi=hi,alert=part.alert.mean(),low=part.low.mean(),drowsy=part.drowsy.mean()))
    out = pd.DataFrame(rows)
    out.to_csv(OUT/"summary.csv",index=False)
    print(out.round(5).to_string(index=False))


if __name__=="__main__":
    main()
