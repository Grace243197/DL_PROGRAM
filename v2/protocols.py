"""Source-video retrieval controls. Never use a test label to build prototypes."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score

OUT = Path(__file__).resolve().parent
CACHE = OUT.parent / "features/mobilenet_v3_small_16x576"


def load():
    d = pd.read_csv(CACHE / "index.csv", dtype={"subject_id":str})
    assert np.array_equal(d.cache_row, np.arange(len(d)))
    assert d.npz_path.is_unique and d.groupby("video_key").label.nunique().max() == 1
    assert d.groupby("subject_id").split.nunique().max() == 1
    return d


def score(y, pred):
    labels = [0,5,10]
    return dict(macro_f1=f1_score(y, pred, labels=labels, average="macro"),
                **dict(zip(["alert","low","drowsy"], recall_score(
                    y, pred, labels=labels, average=None, zero_division=0))))


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


def blocked(d, gap):
    """Last 15% test, preceding 15% reserved; enforce additional minimum time separation."""
    train = np.zeros(len(d), bool)
    test = train.copy()
    for idx in d.groupby("video_key").indices.values():
        times = d.window_index.to_numpy()
        order = idx[np.argsort(times[idx])]
        a, b = int(.70*len(idx)), int(.85*len(idx))
        test[order[b:]] = True
        early = order[:a]
        train[early[times[early] < times[order[b]] - gap]] = True
    return train, test


def retrieve(x, v, y, tr, te):
    assert not (tr & te).any()
    keys = np.unique(v[tr])
    centroids = normalize(np.stack([x[tr & (v == k)].mean(0) for k in keys]))
    found = keys[(x[te] @ centroids.T).argmax(1)]
    lookup = dict(zip(v[tr], y[tr]))
    return found, np.array([lookup[k] for k in found])


def main():
    d = load()
    w = pd.read_csv(OUT.parent/"splits/within_subject_split.csv").set_index("npz_path").loc[d.npz_path]
    assert np.array_equal(w.video_key, d.video_key)
    mask = np.load(CACHE/"valid_mask.npy").astype("f")
    x = normalize(np.einsum("ijk,ij->ik",np.load(CACHE/"features.npy",mmap_mode="r"),mask,dtype="f"))
    v, y = d.video_key.to_numpy(), d.label.to_numpy()
    results = []
    folds = {name: ((s=="train").to_numpy(), (s=="test").to_numpy())
             for name,s in [("within",w.within_split),("disjoint",d.split)]}
    for gap in (0,24,48):
        folds[f"block_{gap}"] = blocked(d, gap)
    splits = d[["cache_row","video_key","window_index"]].copy()
    for name,(tr,te) in folds.items():
        splits[name] = np.where(tr,"train",np.where(te,"test","unused"))
        found, pred = retrieve(x,v,y,tr,te)
        train = set(zip(v[tr],d.window_index[tr]))
        adjacent = sum((k,i-1) in train or (k,i+1) in train for k,i in zip(v[te],d.window_index[te]))
        seen = np.isin(v[te],v[tr])
        results.append(dict(protocol=name,train=tr.sum(),test=te.sum(),adjacent=adjacent,
                            seen=seen.sum(),video_hits=(found==v[te]).sum(),**score(y[te],pred)))
    splits.to_csv(OUT/"protocol_splits.csv",index=False)
    print(pd.DataFrame(results).to_string(index=False))
    pd.DataFrame(results).to_csv(OUT/"retrieval.csv",index=False)


if __name__ == "__main__":
    main()
