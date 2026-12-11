"""
Harder, photo-based sequence (needs scikit-image only to fetch two public-domain sample photos;
the generated video is saved in samples/ so the tests don't need it afterwards).

Camera: 640x480 window panning + zooming over the 'astronaut' photo, with brightness drift,
sensor noise, JPEG-like blur and a dark 'hand' occluder crossing the suit.
Target prompt: "the orange spacesuit" (the US flag's red stripes are a nearby distractor).
Frames 100-139 cut to the 'chelsea' cat photo — orange-brown fur, NO spacesuit: the tracker must
report LOST with area 0 there (hallucination test), then re-acquire when the camera cuts back.
"""
from __future__ import annotations

import math
import os

import cv2
import numpy as np

W, H = 640, 480
ABSENT = range(100, 140)


def _photos():
    import skimage.data as d
    astro = cv2.cvtColor(d.astronaut(), cv2.COLOR_RGB2BGR)
    astro = cv2.resize(astro, (1024, 1024), interpolation=cv2.INTER_CUBIC)
    cat = cv2.cvtColor(d.chelsea(), cv2.COLOR_RGB2BGR)
    cat = cv2.resize(cat, (W, H), interpolation=cv2.INTER_CUBIC)
    return astro, cat


def frames(n: int = 200):
    astro, cat = _photos()
    rng = np.random.default_rng(3)
    for i in range(n):
        if i in ABSENT:
            f = cat.copy()
            shift = int(10 * math.sin(i / 7))
            f = np.roll(f, shift, axis=1)
        else:
            t = i / 30.0
            zoom = 1.0 + 0.25 * math.sin(0.5 * t)  # 1.0-1.25x
            cw, ch = int(W * 1.45 / zoom), int(H * 1.45 / zoom)
            cx = 512 + int(140 * math.sin(0.6 * t))
            cy = 560 + int(60 * math.cos(0.45 * t))
            x0, y0 = max(0, min(1024 - cw, cx - cw // 2)), max(0, min(1024 - ch, cy - ch // 2))
            f = cv2.resize(astro[y0:y0 + ch, x0:x0 + cw], (W, H), interpolation=cv2.INTER_AREA)
            if 55 <= i <= 75:  # dark 'hand' occluder sweeping across
                ox = int(80 + (i - 55) * 22)
                cv2.ellipse(f, (ox, 300), (55, 120), 15, 0, 360, (35, 30, 28), -1)
        gain = 1.0 + 0.12 * math.sin(i / 23.0)  # lighting drift
        f = np.clip(f.astype(np.float32) * gain + rng.normal(0, 4, f.shape), 0, 255).astype(np.uint8)
        f = cv2.GaussianBlur(f, (3, 3), 0)
        yield i, f, i not in ABSENT


def write_video(path: str, n: int = 200, fps: float = 30.0) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for _, f, _ in frames(n):
        vw.write(f)
    vw.release()


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(here, "..", "samples", "astronaut_pan.mp4")
    write_video(out)
    print("wrote", out)
