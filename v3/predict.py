"""Offline CSV inference. Supply one video or multiple uniquely keyed sessions."""
import argparse
import joblib
import numpy as np
import pandas as pd
from signals import HERE, ROOT, design


def predict(d):
    names = list(pd.read_csv(ROOT/"features/windows.csv",nrows=0).loc[:,"detection_failure_rate":])
    if d.empty or d[["video_key","window_index"]].isna().any().any() or d.duplicated(["video_key","window_index"]).any():
        raise ValueError("expected unique, nonempty video_key and window_index pairs")
    if not np.isfinite(d[names]).all().all() or (d.detection_failure_rate>.25).any():
        raise ValueError("invalid features or fewer than 12 valid frames; omit rejected windows without renumbering")
    _,x,idx = design(d)
    rf,multi = [joblib.load(HERE/f"{k}.joblib") for k in ("rf","multi")]
    p = rf.predict_proba(d[names].to_numpy())
    mask = idx[:,:,None]>=0
    smooth = (p[idx.clip(0)]*mask).sum(1)/mask.sum(1)
    blend = (smooth+multi.predict_proba(x))/2
    out = d[["video_key","window_index"]].copy()
    out["history_windows"] = mask.sum(1).ravel()
    out[["p_alert","p_low","p_drowsy"]] = blend
    out["prediction"] = blend.argmax(1)*5
    return out


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",type=str)
    parser.add_argument("--output",type=str)
    args = parser.parse_args()
    d = pd.read_csv(args.input or ROOT/"features/windows.csv")
    if not args.input:
        d = d[d.split=="test"]
    out = predict(d)
    print(out.head().to_string(index=False))
    print("Research only. Windows:",len(out))
    if args.output:
        out.to_csv(args.output,index=False,mode="x")
