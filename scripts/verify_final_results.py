"""Audit the checked-in experiment evidence and the final report/deck offline."""
import json
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
W15 = ROOT / "reports/w15/tables"
W16 = ROOT / "reports/w16/tables"
EXPERIMENTS = ROOT / "experiments/w16"
CELLS = ["frame", "frame_prior", "gru", "gru_prior"]


def check(value, message):
    if not value:
        raise ValueError(message)


def close(actual, expected, tol=1e-8):
    np.testing.assert_allclose(actual, expected, atol=tol, rtol=0, equal_nan=False)


def main_results():
    rf = json.loads((ROOT / "results/rf_prior_full_20261107T132621Z.json").read_text(encoding="utf8"))
    video = json.loads((ROOT / "results/rf_prior_video_ci_20261203T084756Z.json").read_text(encoding="utf8"))
    check([video["n_test_windows"], video["n_test_videos"], video["n_test_subjects"]] == [3323, 27, 9],
          "RF test population")
    close(np.mean([s["test"]["quadratic_weighted_kappa"] for s in rf["seeds"]]), .168, .0005)
    close(np.mean([s["video_macro_f1_mean_prob"] for s in video["per_seed"]]), .526, .0005)
    runs = pd.read_csv(ROOT / "experiments/main/runs.csv")
    check(len(runs) == 12 and (runs.test_windows == 3323).all(), "Official test runs")
    scores = runs.groupby("cell").test_macro_f1.mean().loc[CELLS]
    close([rf["macro_f1_mean"]["test"], *scores], [.453, .232, .253, .253, .268], .0005)
    close((scores.iloc[2:].sum() - scores.iloc[:2].sum()) / 2, .018, .0005)
    people = pd.read_csv(W15 / "subjects.csv")
    check(people.windows.sum() == 3323 and (people.gru_prior_errors > people.rf_prior_errors).sum() == 8,
          "Single-fit error comparison")
    check(pd.read_csv(W15 / "overlap.csv").all_five_wrong.sum() == 1007, "Shared errors")
    priors = pd.read_csv(W15 / "priors.csv").set_index("condition")
    close(priors.loc[["leave_out_head_pose", "leave_out_mouth", "leave_out_eye"], "delta"],
          [-.0425, -.0286, -.0081], .00005)
    fusion = pd.read_csv(W15 / "fusion.csv").set_index(["cell", "label"])
    close(fusion.loc[("gru_prior", "blur"), "delta"], -.0593, .00005)
    print("Main results and W15: 3,323 windows, 27 videos, 9 test participants, 1,007 shared errors.")


def timing():
    keys = ["device", "cell", "scope"]
    trials = pd.read_csv(W16 / "latency_trials.csv")
    summary = pd.read_csv(W16 / "timing.csv").set_index(keys).sort_index()
    groups = trials.groupby(keys)
    check(len(trials) == 1296 and len(summary) == 16 and (summary.n == 81).all(), "Timing counts")
    check((groups.video_key.nunique() == 27).all() and (groups.size() == 81).all()
          and not trials.duplicated(keys + ["round", "video_key"]).any()
          and trials["round"].nunique() == 3, "Expected three passes over 27 windows")
    mean = groups.ms.mean()
    check(mean.index.equals(summary.index), "Timing group names")
    close(mean, summary.mean_ms)
    close(groups.ms.median(), summary.p50_ms)
    close(groups.ms.quantile(.95), summary.p95_ms)
    close(1000 / mean, summary.windows_s)
    close(summary.total_params, summary.head_params + summary.backbone_params)
    for device, scope, values in [
        ("cuda", "model", [4.12, 4.41, 5.36, 5.73]),
        ("cpu", "model", [19.46, 18.65, 19.75, 20.55]),
        ("cuda", "npz_replay", [14.93, 16.52, 17.10, 18.19]),
    ]:
        close([mean[device, cell, scope] for cell in CELLS], values, .005)
    close([summary.loc[("cuda", c, "npz_replay"), "p95_ms"] for c in CELLS],
          [17.88, 21.08, 22.18, 22.92], .005)
    landmarks = pd.read_csv(W16 / "landmark_replay.csv").ms
    close([landmarks.mean(), landmarks.quantile(.95)], [94.73, 97.45], .005)
    print("Timing: verified all 1,296 records, means, medians, P95 and throughput.")


def explanations():
    cam = pd.read_csv(W16 / "cam_windows.csv")
    key = ["subject_id", "video_key", "window", "seed"]
    with np.load(W16 / "cam_maps.npz", allow_pickle=False) as archive:
        maps = archive["heatmaps"]
        check(maps.shape == (81, 16, 5, 5) and np.isfinite(maps).all(), "CAM dimensions")
    check(len(cam) == 81 and cam.subject_id.nunique() == 9 and cam.video_key.nunique() == 27
          and set(cam.seed) == {42, 43, 44} and (cam.groupby(key[:-1]).seed.nunique() == 3).all(),
          "CAM windows and seeds")
    close(cam.max_probability_difference, 0)
    check((cam.groupby(key[:-1]).pred.nunique() == 1).sum() == 15, "Target class agreement")
    m = pd.read_csv(W16 / "mask_trials.csv")
    check(len(m) == 972 and (m.kind.map({"eye": 930, "mouth": 1077}) == m.pixels).all(),
          "Equal mask areas")
    check(not m.duplicated(key + ["kind", "dy", "dx"]).any(), "Repeated mask positions")
    check((m.loc[m.trial == 0, ["dy", "dx"]] == 0).all().all(), "Target position")
    audit = m.merge(cam[key + ["pred", "confidence"]], on=key, how="left", validate="many_to_one")
    check((audit.pred_x == audit.pred_y).all(), "Changed target class")
    close(audit.confidence_x, audit.confidence_y)
    close(m.confidence - m.masked_p, m["drop"])
    wide = m.pivot(index=key + ["kind"], columns="trial", values="drop")
    check(list(wide.columns) == list(range(6)) and wide.shape == (162, 6)
          and not wide.isna().any().any(), "Incomplete mask pairs")
    pairs = pd.DataFrame({"fixed_drop": wide[0], "control_drop": wide.loc[:, 1:5].mean(axis=1)})
    pairs["excess_drop"] = pairs.fixed_drop - pairs.control_drop
    subjects = pairs.groupby(level=["subject_id", "kind"]).mean()
    for name, actual in [("pairs", pairs), ("subjects", subjects)]:
        saved = pd.read_csv(W16 / f"mask_{name}.csv").set_index(list(actual.index.names)).sort_index()
        check(actual.index.equals(saved.index), f"Mask {name} keys")
        close(actual, saved[actual.columns])
    for kind, expected, positive in [("eye", [34.89, 31.70, 3.19, 15.48], 4),
                                     ("mouth", [29.91, 37.34, -7.43, 12.40], 2)]:
        group = subjects.xs(kind, level="kind") * 100
        close([*group.mean(), group.excess_drop.std()], expected, .005)
        check(len(group) == 9 and (group.excess_drop > 0).sum() == positive, kind)
    print("Grad-CAM: 15/27 agreed. Masks: 972 runs, 162 pairs, eye +3.19 pp, mouth -7.43 pp.")


def external():
    temp = pd.read_csv(EXPERIMENTS / "temperature/temperature_summary.csv")
    ece = temp.groupby("cell")[["ece_before", "ece_after"]].mean()
    check(len(temp) == 12 and len(ece) == 4, "Calibration runs")
    close([*ece.min(), *ece.max()], [.582, .138, .658, .167], .0005)
    df = pd.read_csv(EXPERIMENTS / "external/nthu_predictions.csv")
    check(len(df) == 17826 and df.subject.nunique() == 4 and df.label.sum() == 8997
          and ((df.label == 1) & (df.pred == 1)).sum() == 2027, "NTHU counts")
    values = [f1_score(df.label, df.pred, average="macro"), roc_auc_score(df.label, df.prob_drowsy),
              *recall_score(df.label, df.pred, labels=[0, 1], average=None)]
    comparison = pd.read_csv(EXPERIMENTS / "external/comparison.csv").set_index("dataset")
    close(values, comparison.loc["NTHU-DDD", ["macro_f1", "auc", "recall_alert", "recall_drowsy"]].astype(float),
          1e-6)
    close(values, [.481, .540, .835, .225], .0005)
    print("Calibration and NTHU: pooled F1, AUC and recalls verified on 17,826 frames.")


def uta_loso():
    summary = json.loads((ROOT / "experiments/w16/loso/uta_loso_summary.json").read_text(encoding="utf8"))
    close([summary["prior_rf"]["official"]["macro_f1"],
           summary["prior_rf"]["loso"]["macro_f1"],
           summary["visual_lr"]["official"]["macro_f1"],
           summary["visual_lr"]["loso"]["macro_f1"]],
          [.454, .451, .210, .326], .0005)
    check(summary["prior_rf"]["loso"]["per_subject_sd"] > 0.1 and
          summary["visual_lr"]["loso"]["per_subject_sd"] > 0.1, "LOSO per-subject spread")
    tex = (ROOT / "latex/W16_uta_loso_section.tex").read_text(encoding="utf8")
    for token in ["0.451", "0.326", "0.146", "0.168"]:
        check(token in tex, f"Missing {token} in W16_uta_loso_section")
    print("UTA LOSO: RF 0.451 vs visual 0.326; per-subject spread verified.")


def documents():
    needed = {5: ["0.453", "0.268"], 10: ["0.138", "0.167", "1,007"],
              12: ["4.12–5.73", "14.93–18.19"], 13: ["15 of 27"],
              14: ["+3.19", "−7.43", "972"], 15: ["0.481", "0.540", "2,027", "8,997"],
              16: ["0.451", "0.326", "0.15"]}
    with ZipFile(ROOT / "reports/defense/SET4750G_final_defense.pptx") as z:
        pres = ET.fromstring(z.read("ppt/presentation.xml"))
        ids = pres.find("{*}sldIdLst")
        check(len(ids) == 17, "Slide count")
        rels = {r.get("Id"): r.get("Target") for r in ET.fromstring(z.read("ppt/_rels/presentation.xml.rels"))}
        for page, slide in enumerate(ids, start=1):
            rel = next(v for k, v in slide.attrib.items() if k.endswith("}id"))
            target = rels[rel]
            path = target.lstrip("/") if target.startswith("/") else "ppt/" + target
            text = " ".join(e.text or "" for e in ET.fromstring(z.read(path)).iter() if e.tag.endswith("}t"))
            for token in needed.get(page, []):
                check(token in text, f"Missing {token} on slide {page}")
    for filename, tokens in {
        "W18_final_report": ["0.453", "0.268", "0.526 & 0.168", "W16_checkpoint_section",
                             "W16_external_section", "W16_uta_loso_section"],
        "W16_checkpoint_section": ["4.12", "5.73", "14.93", "18.19", "15 of 27", "972", "+3.19", "-7.43"],
        "W16_external_section": ["0.481", "0.540", "0.225"],
        "W16_uta_loso_section": ["0.451", "0.326", "0.146", "0.168"],
    }.items():
        tex = (ROOT / "latex" / (filename + ".tex")).read_text(encoding="utf8")
        for token in tokens:
            check(token in tex, f"Missing {token} in {filename}")
    print("Report sources and 17-slide presentation: key figures agree.")


def main():
    main_results()
    timing()
    explanations()
    external()
    uta_loso()
    documents()


if __name__ == "__main__":
    main()
