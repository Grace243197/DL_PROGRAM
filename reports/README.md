# W13 Results Dashboard

Open `w13_dashboard.html` in Chrome or Edge. It is a single self-contained page
except for Plotly and the Google Fonts stylesheet, so it needs internet access
the first time. No server or install is required.

## What it shows

- **Main comparison** — subject-disjoint, within-subject, or both; metrics:
  test/validation Macro-F1, QWK, video Macro-F1, and per-class recall.
- **Model chips** — show or hide RF-Prior and the four CNN cells.
- **Show seed values** — overlay the three seed values on the bars.
- **Per-class recall** — alert / low-vigilant / drowsy, with the alert collapse
  visible at a glance.
- **Confusion matrices** — RF-Prior vs CNN-GRU-Fusion, subject-disjoint test,
  3-seed mean or one seed.
- **H3 honesty gap** — subject-disjoint → within-subject, with gap labels and
  table.
- **2×2 effects** — temporal, prior, and interaction effects with seed dots.
- **Mechanism and reliability** — FiLM gate statistics, linear probe, CV,
  9-subject validation failure, RF reproduction.
- **Data and caveats** — split counts, hashes, test-peeking and within-saturation
  warnings.

## Data

`w13_dashboard_data.json` is the compact snapshot embedded in the page. It is
built from:

- `experiments/main/runs.csv` (12 subject-disjoint runs)
- `experiments/within/runs.csv` (12 within runs)
- `experiments/within/summary.csv`
- `results/rf_prior_full_*.json`
- `figures/source_data/Figure2_confusion_counts.csv`

No new experiments were run for this page. The page is a presentation layer;
`W13_中期结果表_draft.md` remains the single source of truth for the report.

## Notes

- Light and dark themes follow the viewer's system/theme setting.
- The main chart and H3 chart have table views; the per-class and confusion
  views are tables themselves.
- RF has no video-level or bootstrap CI, so it is omitted from the video metric
  and marked “—” in the report table.
