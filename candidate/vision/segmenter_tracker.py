"""
Fast local segmentation + mask propagation (runs on EVERY frame, no network, a few ms on CPU).

Appearance model: a discriminative hue-saturation histogram, P(colour | object) / P(colour | background),
built from the grounding seed mask (object pixels) and a ring around it (local background).
Per frame:
  1. predict where the object is (constant velocity) and back-project the model inside a search window
     (whole frame when LOST, so a returning object is found without waiting for the VLM),
  2. threshold -> binary mask -> clean_mask() (open/close + best connected component near the prediction),
  3. validate: enough model evidence, plausible area vs. the learned size, no impossible jump ("teleport"),
  4. update the state machine  TRACKING <-> REACQUIRING -> LOST  and output the mask (empty when not valid).
"""
from __future__ import annotations

import math
from collections import deque

import cv2
import numpy as np

from mask_geometry import clean_mask, mask_geometry

TRACKING, REACQUIRING, LOST = "TRACKING", "REACQUIRING", "LOST"
H_BINS, S_BINS = 30, 32


class SegmenterTracker:
    def __init__(self, confirm_frames: int = 3, lost_after: int = 8, prob_thresh: int = 90,
                 min_score: float = 120.0, teleport_factor: float = 2.5, teleport_min_px: float = 60.0):
        self.confirm_frames = confirm_frames  # consecutive good frames to (re)confirm TRACKING
        self.lost_after = lost_after  # consecutive misses before declaring LOST
        self.prob_thresh = prob_thresh  # back-projection threshold (0-255)
        self.min_score = min_score  # mean back-projection inside the mask required to accept it
        self.teleport_factor = teleport_factor
        self.teleport_min_px = teleport_min_px
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        self.hist = None
        self.channels, self.ranges = [0, 1], [0, 180, 0, 256]  # switched to S-V for grey/white/black targets
        self.status = LOST
        self.expected_area = None
        self.center = None  # last accepted centroid (px)
        self.velocity = (0.0, 0.0)  # px / frame
        self.size = None  # last accepted bbox (w, h)
        self.good = 0
        self.missed = 0
        self.history = deque(maxlen=240)  # (frame_idx, bbox) for VLM drift checks
        self.last_score = 0.0
        self.rejections = {"teleport": 0, "area": 0, "score": 0, "empty": 0}

    @property
    def has_model(self) -> bool:
        return self.hist is not None

    # ------------------------------------------------------------------ model
    def seed(self, frame: np.ndarray, bbox: list[int], seed_mask: np.ndarray | None = None,
             blend: float = 1.0) -> bool:
        """(Re)build the appearance model from a grounding result on `frame` (may be a few frames old)."""
        h, w = frame.shape[:2]
        x, y, bw, bh = bbox
        fg = seed_mask if seed_mask is not None and seed_mask.any() else None
        if fg is None:  # no refined mask: use an inscribed ellipse of the box (avoids box corners)
            fg = np.zeros((h, w), np.uint8)
            cv2.ellipse(fg, (x + bw // 2, y + bh // 2), (max(1, int(bw * 0.4)), max(1, int(bh * 0.4))), 0, 0, 360, 255, -1)
        pad = int(0.5 * max(bw, bh)) + 10
        ring = np.zeros((h, w), np.uint8)
        ring[max(0, y - pad):min(h, y + bh + pad), max(0, x - pad):min(w, x + bw + pad)] = 255
        ring[fg > 0] = 0
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        sat_ok = cv2.inRange(hsv, (0, 30, 30), (180, 255, 255))
        n_fg = max(1, int(np.count_nonzero(fg)))
        colourful = np.count_nonzero(cv2.bitwise_and(fg, sat_ok)) / n_fg >= 0.5
        if colourful:
            # Hue-Saturation model; grey/dark pixels are excluded because their hue is noise.
            channels, ranges, bins = [0, 1], [0, 180, 0, 256], [H_BINS, S_BINS]
            fg_m, bg_m = cv2.bitwise_and(fg, sat_ok), cv2.bitwise_and(ring, sat_ok)
        else:
            # Silver / white / black / grey objects: hue is meaningless -> Saturation-Value model.
            channels, ranges, bins = [1, 2], [0, 256, 0, 256], [16, 32]
            fg_m, bg_m = fg, ring
        hf = cv2.calcHist([hsv], channels, fg_m, bins, ranges)
        hb = cv2.calcHist([hsv], channels, bg_m, bins, ranges)
        if hf.sum() < 20:
            return False
        if self.hist is not None and channels != self.channels:
            blend = 1.0  # colour space changed: replace, don't blend
        self.channels, self.ranges = channels, ranges
        hf /= hf.sum()
        hb /= max(hb.sum(), 1e-9)
        ratio = hf / (hb + hf + 1e-6)  # in [0,1]: ~1 = only on the object, ~0.5 = equally common, 0 = background
        ratio[hf < 0.002] = 0  # drop rare colours on the object (noise / edges)
        new_hist = (ratio * 255).astype(np.float32)
        if self.hist is None or blend >= 1.0:
            self.hist = new_hist
        else:
            self.hist = cv2.addWeighted(self.hist, 1 - blend, new_hist, blend, 0)
        area = float(np.count_nonzero(fg))
        if self.expected_area is None or blend >= 1.0:
            self.expected_area = area
        mom = cv2.moments(fg, binaryImage=True)
        if mom["m00"] > 0 and (self.center is None or blend >= 1.0):
            self.center = (mom["m10"] / mom["m00"], mom["m01"] / mom["m00"])
            self.size = (bw, bh)
            self.velocity = (0.0, 0.0)
        if blend >= 1.0:
            self.status = REACQUIRING  # must be confirmed by the local loop before TRACKING
            self.good, self.missed = 0, 0
        return True

    def demote(self) -> None:
        """External evidence (e.g. VLM says 'not visible') -> require fresh local confirmation."""
        if self.status == TRACKING:
            self.status = REACQUIRING
            self.good = 0

    # ------------------------------------------------------------------ per-frame
    def step(self, frame: np.ndarray, frame_idx: int) -> tuple[np.ndarray, dict | None]:
        h, w = frame.shape[:2]
        empty = np.zeros((h, w), np.uint8)
        if self.hist is None:
            return empty, None

        # 1. predict + choose search window
        if self.center is not None and self.status != LOST:
            px, py = self.center[0] + self.velocity[0], self.center[1] + self.velocity[1]
            sw, sh = self.size or (80, 80)
            grow = 1.0 + 0.5 * min(self.missed, 4)  # widen the window while re-acquiring
            pad = int(max(40, 0.8 * max(sw, sh)) * grow)
            x0, y0 = int(max(0, px - sw / 2 - pad)), int(max(0, py - sh / 2 - pad))
            x1, y1 = int(min(w, px + sw / 2 + pad)), int(min(h, py + sh / 2 + pad))
            if x1 - x0 < 8 or y1 - y0 < 8:
                x0, y0, x1, y1 = 0, 0, w, h
            prefer = (px - x0, py - y0)
        else:  # LOST: search the whole frame (cheap) so a returning object is caught immediately
            x0, y0, x1, y1 = 0, 0, w, h
            prefer = None

        roi = frame[y0:y1, x0:x1]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        prob = cv2.calcBackProject([hsv], self.channels, self.hist, self.ranges, 1)
        prob = cv2.GaussianBlur(prob, (5, 5), 0)
        _, binm = cv2.threshold(prob, self.prob_thresh, 255, cv2.THRESH_BINARY)

        # 2. clean
        min_area = int(max(30, 0.15 * (self.expected_area or 200)))
        # Closing kernel scales with object size: big objects get thin dividers (straps, seams, glare)
        # bridged so they stay ONE component; small objects keep a small kernel so nothing bleeds in.
        close_k = int(max(7, min(31, 0.08 * math.sqrt(self.expected_area or 400)))) | 1
        mroi = clean_mask(binm, open_k=5, close_k=close_k, min_area=min_area, prefer_point=prefer)

        # 3. validate
        accepted, reason = False, "empty"
        geom = None
        if mroi.any():
            score = float(cv2.mean(prob, mask=mroi)[0])
            self.last_score = score
            area = float(np.count_nonzero(mroi))
            exp = self.expected_area or area
            mom = cv2.moments(mroi, binaryImage=True)
            cx, cy = mom["m10"] / mom["m00"] + x0, mom["m01"] / mom["m00"] + y0
            strict = self.status == LOST  # stronger evidence needed to come back from LOST
            if score < self.min_score * (1.15 if strict else 1.0):
                reason = "score"
            elif not (0.2 * exp <= area <= 4.0 * exp):
                reason = "area"
            elif self.center is not None and self.status == TRACKING:
                pxp, pyp = self.center[0] + self.velocity[0], self.center[1] + self.velocity[1]
                jump = math.hypot(cx - pxp, cy - pyp)
                limit = max(self.teleport_min_px, self.teleport_factor * math.sqrt(exp))
                reason = "teleport" if jump > limit else "ok"
            else:
                reason = "ok"
            accepted = reason == "ok"

        # 4. state machine
        if accepted:
            mask = empty.copy()
            mask[y0:y1, x0:x1] = mroi
            geom = mask_geometry(mask)
            new_c = tuple(geom["centroid_px"])
            if self.center is not None and self.status == TRACKING:
                vx, vy = new_c[0] - self.center[0], new_c[1] - self.center[1]
                self.velocity = (0.6 * self.velocity[0] + 0.4 * vx, 0.6 * self.velocity[1] + 0.4 * vy)
            else:
                self.velocity = (0.0, 0.0)
            self.center = new_c
            self.size = (geom["bbox"][2], geom["bbox"][3])
            self.expected_area = 0.9 * (self.expected_area or geom["area_px"]) + 0.1 * geom["area_px"]
            self.missed = 0
            self.good += 1
            if self.status != TRACKING:
                self.status = TRACKING if self.good >= self.confirm_frames else REACQUIRING
            self.history.append((frame_idx, geom["bbox"]))
            if self.status != TRACKING:  # unconfirmed candidate: do not publish a mask yet
                return empty, None
            return mask, geom

        self.rejections[reason] = self.rejections.get(reason, 0) + 1
        self.good = 0
        self.missed += 1
        if self.status == TRACKING:
            self.status = REACQUIRING
        if self.status == REACQUIRING and self.missed >= self.lost_after:
            self.status = LOST
        return empty, None

    def bbox_at(self, frame_idx: int) -> list[int] | None:
        """Tracked bbox at (or nearest before) a past frame — used to check VLM keyframes for drift."""
        best = None
        for fi, bb in self.history:
            if fi <= frame_idx:
                best = bb
        return best


def iou(a: list[int] | None, b: list[int] | None) -> float:
    if not a or not b:
        return 0.0
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0
