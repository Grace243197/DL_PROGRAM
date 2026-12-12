import numpy as np
import pandas as pd

from scripts.nthu_external_validation import load_nthu


def test_load_nthu_drops_undetected_frames(tmp_path) -> None:
    features = np.arange(12, dtype=np.float16).reshape(4, 3)
    np.save(tmp_path / "features.npy", features)
    np.save(tmp_path / "valid.npy", np.array([True, False, True, True]))
    pd.DataFrame({
        "path": ["a", "b", "c", "d"],
        "subject": ["001"] * 4,
        "label": [0, 1, 0, 1],
    }).to_csv(tmp_path / "index.csv", index=False)

    loaded, index = load_nthu(tmp_path)

    assert loaded.shape == (3, 3)
    assert len(index) == 3
    assert list(index["label"]) == [0, 0, 1]
    assert np.array_equal(loaded, features[[0, 2, 3]].astype(np.float32))
