"""Two additional shuffled subject partitions, fixed model settings."""
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score, recall_score
from signals import HERE, load, design


def main():
    d = load()
    _,multi,idx = design(d)
    raw = d.loc[:,"detection_failure_rate":].to_numpy()
    y = d.label.to_numpy()//5
    templates = [clone(joblib.load(HERE/f"{k}.joblib")) for k in ("rf","multi")]
    scores = []
    for seed in [2027,2028]:
        out = pd.DataFrame({"subject":d.subject_id,"label":y})
        rf = np.zeros((len(d),3))
        ext = np.zeros_like(rf)
        for fold,subjects in enumerate(np.split(np.random.default_rng(seed).permutation(60)+1,5)):
            test = d.subject_id.isin(subjects).to_numpy()
            out.loc[test,"fold"] = fold
            for model,x,p in zip(templates,[raw,multi],[rf,ext]):
                p[test] = clone(model).fit(x[~test],y[~test]).predict_proba(x[test])
            print(seed,fold,flush=True)
        assert out.fold.notna().all()
        m = idx[:,:,None]>=0
        smooth = (rf[idx.clip(0)]*m).sum(1)/m.sum(1)
        for name,p in [("rf",rf),("smooth",smooth),("multi",ext),("blend",(smooth+ext)/2)]:
            pred = p.argmax(1)
            out[name] = pred
            r = recall_score(y,pred,average=None)
            scores.append(dict(seed=seed,model=name,f1=f1_score(y,pred,average="macro"),
                               alert=r[0],low=r[1],drowsy=r[2]))
        out.to_csv(HERE/f"repeat_{seed}.csv",index_label="row")
        pd.DataFrame(scores).to_csv(HERE/"repeat.csv",index=False)


if __name__=="__main__":
    main()
