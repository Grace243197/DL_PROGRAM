import numpy as np
import pandas as pd
from signals import HERE, load, lag_indices, design
from predict import predict
from trees import partitions


def test_gap_and_session():
    d = pd.DataFrame(dict(video_key=["a","b","a","a"],window_index=[1,2,0,3]))
    idx = lag_indices(d)
    assert idx[0,1]==2
    assert (idx[1:,1:]==-1).all()


def test_causality():
    d = load().iloc[:18].copy()
    _,a,_ = design(d)
    d.loc[d.index[12:],"ear_mean"] = 10
    _,b,_ = design(d)
    np.testing.assert_array_equal(a[:12],b[:12])
    assert not np.array_equal(a[12:],b[12:])


def test_group_folds():
    d = load()
    hits = np.zeros(len(d))
    for name,tr,te in partitions(d):
        assert set(d.subject_id.iloc[tr]).isdisjoint(d.subject_id.iloc[te])
        if name!="official":
            hits[te]+=1
    assert (hits==1).all()


def test_inference_matches_saved_predictions():
    d = load()
    test = d[d.split=="test"].drop(columns=["split","subject_id","label","class_name"])
    output = predict(test.sample(frac=1,random_state=0)).sort_index()
    assert output.history_windows.max()==12
    expected = pd.read_csv(HERE/"pred_test.csv")
    np.testing.assert_array_equal(output.prediction,expected.blend)
    np.testing.assert_allclose(output[["p_alert","p_low","p_drowsy"]].sum(axis=1),1)
