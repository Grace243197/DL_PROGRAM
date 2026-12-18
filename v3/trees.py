"""Matched baselines and 5-fold cross-subject predictions."""
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.model_selection import GroupKFold
from signals import HERE, load, design


def partitions(d):
    yield "official", np.flatnonzero(d.split=="train"), np.flatnonzero(d.split!="train")
    for i,(train,eval_ids) in enumerate(GroupKFold(5).split(d, groups=d.subject_id)):
        yield f"fold{i}",train,eval_ids


def run(official_only=False):
    d = load()
    x, multi, _ = design(d)
    raw = d.loc[:,"detection_failure_rate":].to_numpy()
    assert raw.shape[1]==34
    y = d.label.to_numpy()//5
    for part,tr,te in partitions(d):
        if official_only and part!="official": break
        assert set(d.subject_id.iloc[tr]).isdisjoint(d.subject_id.iloc[te])
        result = pd.DataFrame({"row":te})
        for key,a in [("rf",raw),("short",x),("multi",multi)]:
            if key=="rf":
                model = RandomForestClassifier(n_estimators=300,min_samples_leaf=2,
                    class_weight="balanced_subsample",random_state=42,n_jobs=6)
            else:
                model = ExtraTreesClassifier(n_estimators=150,min_samples_leaf=12,
                    max_depth=14,random_state=42,n_jobs=6,class_weight="balanced")
            model.fit(a[tr],y[tr])
            result[[key+str(j) for j in range(3)]] = model.predict_proba(a[te])
            if part=="official":
                import joblib
                joblib.dump(model,HERE/f"{key}.joblib",compress=2)
        result.to_csv(HERE/f"trees_{part}.csv",index=False)
        print(part,flush=True)


if __name__=="__main__":
    run()

