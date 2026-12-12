"""Render the checked error exports as an offline, self-contained case explorer."""
import argparse
import json
from pathlib import Path

if __package__:
    from . import summarize_w15 as core
else:
    import summarize_w15 as core


def source_rows():
    test = core.test_windows()
    models = {}
    for cell, _, errs in core.fitted_errors(test):
        models[cell] = {r.Index: [core.LABELS.index(r.pred_name), round(r.confidence, 8)]
                        for r in errs.itertuples()}
    return [[r.subject_id, r.video_key, int(r.window_index), core.LABELS.index(r.class_name),
             r.Index, [model.get(r.Index) for model in models.values()]] for r in test.itertuples()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=core.ROOT / "reports/w15/W15_cases.html")
    output = parser.parse_args().output
    template = Path(__file__).with_name("w15_cases.template.html").read_text(encoding="utf-8")
    data = json.dumps(source_rows(), separators=(",", ":")).replace("<", "\\u003c")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(template.replace("__DATA__", data), encoding="utf-8")


if __name__ == "__main__":
    main()
