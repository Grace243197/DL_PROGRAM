import numpy as np
import pandas as pd
from pose import transform, summarize
from protocols import blocked, retrieve, normalize


def test_wrap_and_mask():
    angles = np.zeros((2,4,3))
    angles[0,:,0] = [179,0,-179,-178]
    valid = np.array([[1,0,1,1],[0,0,0,0]],bool)
    z = transform(angles,valid,False)
    np.testing.assert_allclose(z[0,[0,2,3],0],[179,181,182])
    assert np.isnan(z[0,1]).all()
    assert np.isnan(z[1]).all()
    stats = summarize(z)
    assert np.isnan(stats.pitch_std[1])
    assert np.isclose(stats.pitch_trend_per_s[0],.8)
    np.testing.assert_allclose(transform(angles,valid,True)[0,[0,2,3],0],[0,2,3],atol=1e-6)


def test_one_valid_frame():
    stats = summarize(np.array([[[1.,2.,3.],[np.nan]*3]]))
    assert np.isnan(stats.pitch_trend_per_s[0])
    assert stats.pitch_valid_ratio[0] == .5
    assert stats.yaw_mean[0] == 2


def test_time_gap_and_fixed_test():
    d = pd.DataFrame(dict(video_key=np.repeat(["a","b"],100),window_index=np.tile(np.arange(100),2)))
    d = d.sample(frac=1,random_state=1).reset_index(drop=True)
    tr,te = blocked(d,48)
    assert not (tr & te).any()
    assert np.array_equal(te,blocked(d,0)[1])
    assert d[te].window_index.min()-d[tr].window_index.max() > 48


def test_retrieval_uses_train_only():
    x = normalize(np.array([[1,0],[0,1],[1,.01]]))
    tr = np.array([True,True,False])
    v = np.array(["a","b","z"])
    for unseen in (0,10):
        found,pred = retrieve(x,v,np.array([5,0,unseen]),tr,~tr)
        assert found[0]=="a" and pred[0]==5
