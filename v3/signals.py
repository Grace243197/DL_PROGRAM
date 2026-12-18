"""Causal facial dynamics, shared by batch training and live inference."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LENGTH = 12


def load():
    d = pd.read_csv(ROOT/"features/windows.csv")
    assert d.npz_path.is_unique and not d.duplicated(["video_key","window_index"]).any()
    assert d.groupby("subject_id").split.nunique().max() == 1
    assert d.groupby("video_key").subject_id.nunique().max() == 1
    assert len(d)==22553 and d.subject_id.nunique()==60
    return d


def lag_indices(d):
    """Reset history across videos and any missing or rejected window."""
    order = d.reset_index(drop=True).sort_values(["video_key","window_index"])
    reset = order.video_key.ne(order.video_key.shift()) | order.window_index.diff().ne(1)
    age = order.groupby(reset.cumsum()).cumcount().to_numpy()
    ids = np.arange(len(d))[:,None] - np.arange(LENGTH)[None,:]
    idx = np.where(np.arange(LENGTH) <= age[:,None], order.index.to_numpy()[ids.clip(0)], -1)
    return idx[np.argsort(order.index)]


def dynamics(d):
    # Deliberately exclude absolute Euler angles, source IDs, timestamps and labels.
    eps = .001
    eye = d.ear_mean.clip(lower=eps)
    return pd.DataFrame(dict(
        opening=eye, eye_min=d.ear_min, eye_max=d.ear_max,
        closure_span=(d.ear_max-d.ear_min)/eye, eye_cv=d.ear_std/eye,
        closure=d.ecr_sampled, blink=d.blink_events_sampled,
        eye_change=d.ear_trend_per_s.abs()/eye,
        mouth=d.mar_mean, mouth_max=d.mar_max, mouth_std=d.mar_std,
        mouth_change=d.mar_trend_per_s.abs(), yawn=d.yawn_events_sampled,
        yaw_std=d.yaw_std, yaw_change=d.yaw_trend_per_s.abs()
    )).to_numpy(dtype=np.float32)


def pool(x,idx):
    mask = idx>=0
    z = x[idx.clip(0)]
    out = [x]
    for size in (3,12):
        m = mask[:,:size,None]
        n = m.sum(1)
        a = z[:,:size]
        avg = (a*m).sum(1)/n
        std = np.sqrt((((a-avg[:,None])**2)*m).sum(1)/n)
        peak = np.where(m,a,-np.inf).max(1)
        out.extend([avg,std,peak])
    return np.column_stack(out).astype("f")


def design(d):
    x = dynamics(d)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite facial features")
    idx = lag_indices(d)
    return x, pool(x,idx), idx

