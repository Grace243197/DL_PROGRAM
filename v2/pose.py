"""Matched RF ablations with identical windows, seeds and tree settings."""
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from protocols import OUT, CACHE, load, score

AXES = ("pitch","yaw","roll")
STATS = ("mean","std","min","max","trend_per_s")


def transform(angles, valid, relative):
    # Invalid samples stay missing. Do not unwrap across windows.
    ok = valid & np.isfinite(angles).all(-1)
    result = np.full(angles.shape, np.nan, dtype=float)
    for i, mask in enumerate(ok):
        if not mask.any():
            continue
        a = angles[i,mask].astype(float)
        if relative:
            # OpenCV RQDecomp3x3 reports x,y,z Euler angles (degrees).
            r = Rotation.from_euler("xyz", a, degrees=True)
            result[i,mask] = (r[0].inv()*r).as_rotvec(degrees=True)
        else:
            result[i,mask] = np.unwrap(a, axis=0, period=360)
    return result


def summarize(angles):
    out = {}
    t = np.arange(angles.shape[1])*5/angles.shape[1]
    for j,axis in enumerate(AXES):
        a = angles[:,:,j]
        ok = np.isfinite(a)
        n = ok.sum(1)
        out[axis+"_valid_ratio"] = n/a.shape[1]
        a = np.where(ok,a,0)
        mean = a.sum(1)/n.clip(1)
        diff = (a-mean[:,None])*ok
        dt = (t-(ok@t/n.clip(1))[:,None])*ok
        denom = (dt**2).sum(1)
        slope = (diff*dt).sum(1)/np.where(denom>0,denom,np.nan)
        vals = [mean,np.sqrt((diff**2).sum(1)/n.clip(1)),np.where(ok,a,np.inf).min(1),
                np.where(ok,a,-np.inf).max(1),slope]
        for key,val in zip(STATS,vals):
            out[axis+"_"+key] = np.where(n>0,val,np.nan)
    return pd.DataFrame(out)


def main():
    d = load()
    np.testing.assert_array_equal(np.load(OUT/"paths.npy"),d.npz_path)
    raw = np.load(OUT/"poses.npy")
    valid = np.load(CACHE/"valid_mask.npy")
    x = d.loc[:,"detection_failure_rate":].copy()
    assert x.shape[1] == 34
    base = summarize(np.where(valid[:,:,None],raw,np.nan).astype(float))
    np.testing.assert_allclose(base,x[base.columns],atol=1e-5)
    versions = {"original":x, "no_pose":x.drop(columns=base.columns)}
    for name,rel in [("unwrap",False),("relative",True)]:
        fixed = summarize(transform(raw,valid,rel))
        versions[name] = x.assign(**fixed.to_dict("series"))
        fixed.to_csv(OUT/f"{name}_features.csv",index_label="cache_row")
    tr = d.split=="train"
    rows = []
    predictions = d.loc[~tr,["cache_row","subject_id","split","label"]].copy()
    for name,features in versions.items():
        for seed in [42,43,44]:
            model = make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True),
                RandomForestClassifier(n_estimators=300,min_samples_leaf=2,
                    class_weight="balanced_subsample",random_state=seed,n_jobs=6))
            model.fit(features[tr],d.label[tr])
            predictions[f"{name}_{seed}"] = model.predict(features[~tr])
            for split,part in predictions.groupby("split"):
                rows.append(dict(model=name,seed=seed,split=split,
                    **score(part.label,part[f"{name}_{seed}"])))
            print(rows[-2:],flush=True)
            pd.DataFrame(rows).to_csv(OUT/"rf.csv",index=False)
            predictions.to_csv(OUT/"rf_predictions.csv",index=False)


if __name__ == "__main__":
    main()
