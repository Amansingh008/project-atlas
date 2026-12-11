"""
Deterministic synthetic test sequence (no downloads needed).

640x480 textured background with static distractors (green box, blue disc, orange stripe), and the
target: a RED rotated rectangle that moves and spins. Timeline (default 210 frames @ 30 fps):
  0-39    visible, moving
  40-54   partially occluded by a grey bar sliding over it
  55-94   visible, moving + rotating
  95-134  ABSENT (removed from the scene)  -> pipeline must report LOST with area 0
  135-209 visible again elsewhere          -> REACQUIRING -> TRACKING
Ground truth (present, centre, angle, full area) is returned for every frame.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

W, H = 640, 480


def background(seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    bg = np.full((H, W, 3), 120, np.uint8)
    noise = rng.integers(-25, 25, (H // 8, W // 8, 1), dtype=np.int16)
    noise = cv2.resize(noise.astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)[..., None]
    grad = np.linspace(-20, 20, W, dtype=np.float32)[None, :, None]
    bg = np.clip(bg + noise + grad, 0, 255).astype(np.uint8)
    cv2.rectangle(bg, (40, 340), (150, 430), (60, 170, 60), -1)  # green box
    cv2.circle(bg, (560, 90), 40, (200, 90, 40), -1)  # blue disc (BGR)
    cv2.rectangle(bg, (480, 380), (620, 400), (40, 140, 240), -1)  # orange stripe
    return bg


def target_pose(i: int) -> tuple[float, float, float]:
    if i < 95:
        t = i / 30.0
        cx = 200 + 140 * math.sin(0.9 * t)
        cy = 220 + 80 * math.sin(1.4 * t)
        ang = 20 * t  # degrees
    else:
        t = (i - 135) / 30.0
        cx = 430 - 120 * math.sin(0.8 * t)
        cy = 260 + 70 * math.cos(1.1 * t)
        ang = 35 + 25 * t
    return cx, cy, ang


def render(i: int, bg: np.ndarray, rect_wh=(90, 42)) -> tuple[np.ndarray, dict]:
    frame = bg.copy()
    present = not (95 <= i <= 134)
    cx, cy, ang = target_pose(i)
    gt = {"frame_idx": i, "present": present, "center": None, "angle_deg": None}
    if present:
        box = cv2.boxPoints(((cx, cy), rect_wh, -ang))  # cv2 angle is clockwise in image coords
        cv2.fillPoly(frame, [np.round(box).astype(np.int32)], (30, 30, 210), lineType=cv2.LINE_AA)
        gt.update(center=[cx, cy], angle_deg=ang)
    if 40 <= i <= 54:  # grey occluder sliding across
        x = int(60 + (i - 40) * 14)
        cv2.rectangle(frame, (x, 100), (x + 70, 360), (128, 128, 128), -1)
        gt["occluded"] = True
    rng = np.random.default_rng(1000 + i)  # sensor noise
    frame = np.clip(frame.astype(np.int16) + rng.integers(-6, 7, frame.shape, dtype=np.int16), 0, 255).astype(np.uint8)
    return frame, gt


def sequence(n: int = 210):
    bg = background()
    for i in range(n):
        yield render(i, bg)


def write_video(path: str, n: int = 210, fps: float = 30.0) -> list[dict]:
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    gts = []
    for frame, gt in sequence(n):
        vw.write(frame)
        gts.append(gt)
    vw.release()
    return gts


if __name__ == "__main__":
    import json
    import os
    import sys

    here = os.path.dirname(os.path.abspath(__file__))
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "samples", "synthetic_red_box.mp4")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    gts = write_video(out)
    with open(os.path.splitext(out)[0] + "_gt.json", "w") as fh:
        json.dump(gts, fh)
    print(f"wrote {out} ({len(gts)} frames) + ground truth")
