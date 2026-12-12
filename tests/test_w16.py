from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score, f1_score,
                             recall_score, roc_auc_score)

from scripts import w16_binary as binary, w16_nthu as nthu
from scripts.w16_cam import matched_masks
from src.data.facial_features import FrameResult

DATA = Path(__file__).resolve().parents[1] / "reports/w16/tables"


def test_subject_bootstrap_matches_repeated_rows_including_auc_ties():
    y = np.array([0, 1, 0, 1, 1, 0, 0, 1])
    p = np.array([.2, .7, .7, .7, .3, .5, .1, .5])
    ids = np.repeat([1, 2, 3, 4], 2)
    w = binary.subject_weights(ids, 16)
    actual = binary.weighted_metrics(y, p, ids, w)
    for result, count in zip(actual, w):
        yt = np.repeat(y, count[ids - 1])
        score = np.repeat(p, count[ids - 1])
        pred = (score > .5).astype(int)
        expected = [f1_score(yt, pred, average="macro"), roc_auc_score(yt, score),
                    balanced_accuracy_score(yt, pred), *recall_score(yt, pred, average=None),
                    cohen_kappa_score(yt, pred, weights="quadratic")]
        np.testing.assert_allclose(result, expected, atol=1e-12)


def test_ignore_one_class_bootstrap_draws():
    got = binary.weighted_metrics([0, 1], [.3, .8], ["a", "b"], np.array([[1, 1], [2, 0], [0, 2]]))
    np.testing.assert_allclose(got, np.ones((1, 6)))


def test_binary_mappings_preserve_splits():
    table = pd.DataFrame({"split": ["train", "test", "test", "test"], "label": [0, 0, 5, 10]})
    for scheme, expected in zip(binary.SCHEMES, [[0, 0, 1], [0, 1, 1], [0, 1]]):
        p, y = binary.select(table, "test", scheme)
        assert p.split.eq("test").all() and list(y) == expected


def test_nthu_binary_annotation_contract():
    assert nthu.labels_from_text("\ufeff01\n0,1 ?").tolist() == [0, 1, 0, 1, -1]
    assert nthu.window_label(np.array([1, 0])) is None
    assert nthu.window_label(np.array([-1, 1, 1])) is None
    assert nthu.window_label(np.array([1, 0, 1])) == 1
    assert nthu.window_label(np.array([0, 0, 1])) == 0
    with pytest.raises(ValueError):
        nthu.labels_from_text("000yawn")


def test_external_manifest_rejects_leaking_subjects_and_duplicate_paths():
    frame = pd.DataFrame([[s, str(i), split, "glasses", f"{i}.avi", f"{i}.txt"]
                          for i, (s, split) in enumerate([("01", "train"), ("02", "val"),
                                                           ("03", "test"), ("04", "test")])],
                         columns=nthu.COLUMNS)
    assert len(nthu.check_manifest(frame)) == 4
    leak = frame.copy()
    leak.loc[3, "subject_id"] = "1"
    with pytest.raises(ValueError, match="leakage"):
        nthu.check_manifest(leak)
    frame.loc[2, "annotation"] = frame.loc[3, "annotation"]
    with pytest.raises(ValueError, match="duplicate"):
        nthu.check_manifest(frame)


@pytest.mark.parametrize("fps", [15, 30])
def test_nthu_whole_window_votes_and_detector_qc(fps, monkeypatch, tmp_path):
    # In-memory unit fixture only. No external dataset scores are generated.
    capture = Mock()
    capture.get.return_value = fps
    capture.grab.return_value = True
    capture.retrieve.return_value = (True, np.zeros((3, 3, 3), dtype=np.uint8))
    monkeypatch.setattr(nthu.cv2, "VideoCapture", lambda _: capture)
    detector = Mock()
    detector.extract.side_effect = [
        FrameResult(np.zeros((3, 3, 3)), np.ones(5), i not in (0, 16, 17)) for i in range(32)]
    row = Mock(subject_id="01", video="unused", annotation="labels.txt", video_key="v1",
               split="train", scenario="one")
    (tmp_path / row.annotation).write_text("0" * (5 * fps) + "1" * (5 * fps) + "?" * (5 * fps))
    audit = []
    results = list(nthu.windows(row, tmp_path, detector, nthu.load_config()["preprocessing"], audit))
    assert len(results) == 1 and results[0][0]["label"] == 0
    assert [r["status"] for r in audit] == ["accepted", "face_qc", "unknown_or_tied"]
    assert capture.grab.call_count == 15 * fps and capture.retrieve.call_count == 32
    capture.release.assert_called_once()


@pytest.mark.parametrize("kind", ["eye", "mouth"])
def test_controls_use_identical_shape_without_clipping_or_overlap(kind):
    masks, shifts = matched_masks(kind, np.random.default_rng(1))
    assert len(masks) == len(set(shifts)) == 6
    for mask, shift in zip(masks[1:], shifts[1:]):
        assert not (mask & masks[0]).any()
        assert mask.sum() == masks[0].sum() > 0
        assert np.array_equal(np.roll(masks[0], shift, axis=(0, 1)), mask)


def test_mask_and_cam_results_match_saved_arrays():
    cam = pd.read_csv(DATA / "cam_windows.csv")
    heat = np.load(DATA / "cam_maps.npz", allow_pickle=False)["heatmaps"]
    assert len(cam) == 81 and cam.video_key.nunique() == 27 and cam.subject_id.nunique() == 9
    assert heat.shape == (81, 16, 5, 5) and np.isfinite(heat).all()
    assert cam.max_probability_difference.max() < 1e-4
    assert np.allclose(heat.max(axis=(1, 2, 3)), 1)
    trials = pd.read_csv(DATA / "mask_trials.csv")
    assert len(trials) == 81 * 12
    np.testing.assert_allclose(trials.confidence - trials.masked_p, trials["drop"], atol=1e-12)
    pivot = trials.pivot(index=["subject_id", "video_key", "seed", "kind"],
                         columns="trial", values="drop")
    diffs = pivot[0] - pivot[[1, 2, 3, 4, 5]].mean(axis=1)
    summary = pd.read_csv(DATA / "mask_subjects.csv").set_index(["subject_id", "kind"])
    np.testing.assert_allclose(diffs.groupby(level=[0, 3]).mean(), summary.sort_index().excess_drop)


def test_timing_and_throughput_from_trials():
    keys = ["device", "cell", "scope"]
    t = pd.read_csv(DATA / "timing.csv").set_index(keys).sort_index()
    runs = pd.read_csv(DATA / "latency_trials.csv").groupby(keys).ms
    assert len(t) == 16 and t.n.eq(81).all()
    np.testing.assert_allclose(t.mean_ms, runs.mean())
    np.testing.assert_allclose(t.p95_ms, runs.quantile(.95))
    np.testing.assert_allclose(1000 / t.mean_ms, t.windows_s)
    np.testing.assert_allclose(t.sampled_frames_s, t.windows_s * 16)
    assert t.total_params.eq(t.head_params + t.backbone_params).all()


def test_no_external_claim_from_uta():
    summary = pd.read_csv(DATA / "uta_binary_summary.csv")
    seeds = pd.read_csv(DATA / "uta_binary_seeds.csv")
    assert len(summary) == 6 and set(summary.protocol) == {"uta_internal"}
    assert summary.draws.eq(1000).all() and summary.n_subjects.eq(9).all()
    idx = ["mapping", "model"]
    np.testing.assert_allclose(summary.set_index(idx).sort_index().macro_f1,
                               seeds.groupby(idx).macro_f1.mean())
