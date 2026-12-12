# PR: W14/W15 integration + W16 external validation, final report, defense deck

> Base: `main`  ·  Head: `w16-final` (based on `w15-integration`, which contains PR #8)
> Status: ready for review. The local `main` has been fast-forwarded to the
> final commit; this machine has no GitHub token, so nothing was pushed.
> Either push `main` directly, or push `w16-final` and open this PR.

## What this brings together

1. **W14 canonical corruption** — deterministic five-condition corruption,
   gate probe, prior-ablation probe, matched augmentation (uniform5 / clean50 /
   clean75), the five result CSVs requested in the PR #8 review, and the W14
   figures.
2. **W15 analyses** — prior-group ablation, FiLM-vs-concat across five visual
   conditions, RF/CNN error analysis, calibration, the seven-page W15 report,
   the offline case explorer, and the defense notes.
3. **W16** — efficiency, temperature scaling, Grad-CAM, occlusion sensitivity,
   and a frame-level subject-disjoint NTHU-DDD external probe. The probe uses a
   four-subject Kaggle mirror and reaches Macro-F1 0.481 (subject bootstrap 95%
   CI 0.410–0.535), close to the UTA frame-level control; it is reported
   separately from the three-class table.
4. **Final deliverables** — `latex/W18_final_report.tex` (full draft),
   `reports/defense/SET4750G_final_defense.pptx` (14 slides, speaker notes),
   its PDF, and a synthetic demo clip plus overlay recording.
5. **Status docs** — `W16_交付说明_20261212.md`, updated `README.md` and
   `项目执行手册.md`.

## Why this supersedes PR #8

`w15-integration` is built on `w14-corruption@5e946b9` and contains the PR #8
commits. The only add/add conflict (`scripts/probe_gate.py`) was resolved in
favour of the canonical 256-line version. Merging this PR therefore brings in
PR #8's code and results; PR #8 can be closed as superseded, or merged first if
its review trail should stay on `main`.

## Verification

```bash
git switch w16-final
python -m pytest -q          # 64 passed
python scripts/build_defense_ppt.py
python scripts/nthu_external_validation.py   # requires the local Kaggle mirror
```

- Full test suite: **64 passed** on this branch.
- W15 report PDF and case explorer are committed under `reports/w15/`.
- The defense deck was rendered to PDF with PowerPoint; the 14 slide PNGs were
  previews and are not committed.
- NTHU data, feature caches and checkpoints are gitignored. The external probe
  reads `features/nthu_ddd/` produced by `scripts/extract_nthu_features.py`.

## Data and caveats

- The NTHU-DDD Kaggle mirrors are **frame-level JPG**, not the official video
  release. The external probe is binary (alert vs drowsy), subject-disjoint,
  and tests the frozen representation, not the temporal heads. Report it
  separately from the three-class UTA table.
- The efficiency CSV still contains absolute checkpoint paths from the
  generating machine; the table in the report uses relative names. A rerun of
  `scripts/efficiency_report.py` on a clean checkout will write relative paths.
- Temperature scaling is fitted on the 9-subject validation split; it changes
  calibration but not accuracy.
- Fixed-box corruption is shortcut-prone; the randomized-occluder stress test is
  in the W15 appendix, not the W14 main protocol.

## Suggested merge order

1. (Optional) merge PR #8 to preserve its review record.
2. Merge this PR (`w16-final` → `main`).
3. Run `pytest -q` on `main` (expect 64 passed).
4. Tag the submission (`v1.0-final`) after the report/PPT are frozen.
