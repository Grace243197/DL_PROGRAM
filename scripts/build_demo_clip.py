"""Compose a synthetic demo clip from cached test windows.

The clip is a 640x480 canvas with the 160x160 face crop enlarged to 320x320.
Each 5-second window contributes 16 frames; frames are duplicated so the
clip is 6.4 fps and the realtime demo samples every second frame.  This is a
fallback for the defense recording when no live camera is available.

Run from the project root with an ASCII path (MediaPipe cannot open CJK paths):
    subst X: "F:\\...\\项目"
    X:\\.venv\\Scripts\\python.exe X:\\scripts\\build_demo_clip.py
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "defense"
CLASSES = {0: "alert", 5: "low_vigilant", 10: "drowsy"}


def compose(frame: np.ndarray, canvas_size=(480, 640), face_size=320) -> np.ndarray:
    height, width = canvas_size
    canvas = np.full((height, width, 3), 38, dtype=np.uint8)
    # Subtle vignette so MediaPipe sees a face-like region rather than a flat fill.
    yy, xx = np.mgrid[0:height, 0:width]
    radius = np.sqrt(((xx - width / 2) / (width / 2)) ** 2 + ((yy - height / 2) / (height / 2)) ** 2)
    shade = np.clip(1.15 - 0.35 * radius, 0.55, 1.0)
    canvas = (canvas.astype(np.float32) * shade[..., None]).astype(np.uint8)
    face = cv2.resize(frame, (face_size, face_size), interpolation=cv2.INTER_LINEAR)
    top = (height - face_size) // 2
    left = (width - face_size) // 2
    canvas[top:top + face_size, left:left + face_size] = face
    cv2.rectangle(canvas, (left - 1, top - 1), (left + face_size, top + face_size),
                  (70, 70, 70), 1)
    return canvas


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(ROOT / "features" / "windows.csv", dtype={"subject_id": str})
    test = manifest[manifest["split"] == "test"]
    selected = []
    for label in (0, 5, 10):
        rows = test[test["label"] == label].head(2)
        selected.extend(rows.to_dict("records"))

    target = OUT / "demo_clip.mp4"
    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), 6.4, (640, 480))
    if not writer.isOpened():
        raise SystemExit("cannot open video writer")
    written = 0
    index_rows = []
    for record in selected:
        bundle = np.load(ROOT / record["npz_path"])
        frames = bundle["frames"]
        valid = bundle["valid_mask"]
        for order, (frame, ok) in enumerate(zip(frames, valid)):
            canvas = compose(frame if ok else np.full((160, 160, 3), 90, np.uint8))
            writer.write(canvas)
            writer.write(canvas)  # duplicate -> 6.4 fps, stride 2 at 5 s / 16 frames
            written += 2
        index_rows.append({"subject": record["subject_id"], "label": int(record["label"]),
                           "class": CLASSES[int(record["label"])],
                           "npz": record["npz_path"]})
    writer.release()
    (OUT / "demo_clip_index.json").write_text(json.dumps(index_rows, indent=2), encoding="utf-8")
    print(f"wrote {target}  frames={written}  seconds={written / 6.4:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
