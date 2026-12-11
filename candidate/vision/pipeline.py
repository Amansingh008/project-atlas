"""
VisionPipeline.process_frame(frame, timestamp_ms, description) -> result

The single core API used by EVERY input mode (video file, webcam, frame directory, HTTP stream, or a
caller pushing frames one by one). It never blocks on the VLM:
  - poll()s the async grounder for a finished result and applies it (seed / drift-correct / demote),
  - request()s new grounding only when useful (no model yet, periodic keyframe, or while LOST),
  - runs the fast local segmenter/tracker on this frame and returns structured spatial output.
"""
from __future__ import annotations

import math
import time

import cv2
import numpy as np

from grounder import VisionGrounder
from segmenter_tracker import LOST, REACQUIRING, TRACKING, SegmenterTracker, iou


class VisionPipeline:
    def __init__(self, grounder: VisionGrounder, work_width: int = 640, keyframe_interval_s: float = 3.0,
                 lost_reground_s: float = 1.0, tracker: SegmenterTracker | None = None):
        self.grounder = grounder
        self.work_width = work_width  # frames wider than this are processed at a scaled working resolution
        self.keyframe_interval = keyframe_interval_s
        self.lost_reground = lost_reground_s
        self.tracker = tracker or SegmenterTracker()
        self.description = None
        self.frame_idx = -1
        self.last_request_t = -1e9
        self.last_sync_t = None  # monotonic time the last grounding result was applied
        self.last_result_info = None
        self.prev_centroid = None
        self.prev_ts = None
        self.prev_call_t = None
        self.events: list[str] = []

    # ------------------------------------------------------------------ grounding
    def _apply_grounding(self, res, scale: float) -> None:
        self.last_sync_t = time.monotonic()
        info = {"frame_idx": res.frame_idx, "found": res.found, "source": res.source,
                "latency_ms": round((res.completed_at - res.requested_at) * 1000, 1), "error": res.error}
        self.last_result_info = info
        if res.error:
            self.events.append(f"[{self.frame_idx}] grounding error: {res.error}")
            return
        if not res.found:
            # The VLM sees nothing. Never invent a mask: demote so only strong local evidence keeps tracking.
            self.tracker.demote()
            self.events.append(f"[{self.frame_idx}] VLM: not visible (frame {res.frame_idx})")
            return
        bbox, seed = res.bbox_px, res.seed_mask
        frame = res.frame
        if scale != 1.0:  # results come in the original resolution of the frame that was sent
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            bbox = [int(v * scale) for v in bbox]
            if seed is not None:
                seed = cv2.resize(seed, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
        if not self.tracker.has_model or self.tracker.status == LOST:
            self.tracker.seed(frame, bbox, seed)
            self.events.append(f"[{self.frame_idx}] seeded from VLM box {bbox} (frame {res.frame_idx})")
            return
        tracked = self.tracker.bbox_at(res.frame_idx)
        overlap = iou(tracked, bbox)
        if overlap < 0.2:
            self.tracker.seed(frame, bbox, seed)  # drift: VLM disagrees with where we were tracking -> re-seed
            self.events.append(f"[{self.frame_idx}] drift (IoU {overlap:.2f}) -> re-seeded")
        else:
            self.tracker.seed(frame, bbox, seed, blend=0.3)  # agreement: gently refresh appearance
            info["iou"] = round(overlap, 3)

    def _maybe_request(self, frame_orig: np.ndarray, now: float) -> None:
        if self.grounder.busy:
            return
        st = self.tracker.status
        # Rate-limit: first request is immediate; afterwards at most one per lost_reground seconds while
        # searching (also after API errors), and one per keyframe interval while tracking.
        if not self.tracker.has_model:
            due = now - self.last_request_t >= self.lost_reground
        elif st == TRACKING:
            due = now - self.last_request_t >= self.keyframe_interval
        else:
            due = now - self.last_request_t >= self.lost_reground
        if due and self.grounder.request(frame_orig, self.description, self.frame_idx):
            self.last_request_t = now

    # ------------------------------------------------------------------ main API
    def process_frame(self, frame: np.ndarray, timestamp_ms: float, description: str) -> dict:
        t0 = time.perf_counter()
        now = time.monotonic()
        self.frame_idx += 1
        if description != self.description:  # new prompt -> forget the old target
            self.description = description
            self.tracker.reset()
            self.last_request_t = -1e9
            self.prev_centroid = None

        h0, w0 = frame.shape[:2]
        scale = min(1.0, self.work_width / float(w0))
        work = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else frame

        res = self.grounder.poll()
        if res is not None:
            self._apply_grounding(res, scale)
        self._maybe_request(frame, now)

        mask_w, geom = self.tracker.step(work, self.frame_idx)

        # Back to original-resolution coordinates.
        if geom is not None and scale < 1:
            inv = 1.0 / scale
            geom["centroid_px"] = [round(v * inv, 2) for v in geom["centroid_px"]]
            geom["bbox"] = [int(round(v * inv)) for v in geom["bbox"]]
            geom["obb"] = [[round(px * inv, 1), round(py * inv, 1)] for px, py in geom["obb"]]
            geom["area_px"] = int(round(geom["area_px"] * inv * inv))
        mask = mask_w if scale >= 1 else cv2.resize(mask_w, (w0, h0), interpolation=cv2.INTER_NEAREST)

        # Temporal metrics.
        disp, vel = None, None
        if geom is not None:
            c = geom["centroid_px"]
            if self.prev_centroid is not None and self.prev_ts is not None:
                d = math.hypot(c[0] - self.prev_centroid[0], c[1] - self.prev_centroid[1])
                dt = max(1e-3, (timestamp_ms - self.prev_ts) / 1000.0)
                disp = [round(c[0] - self.prev_centroid[0], 2), round(c[1] - self.prev_centroid[1], 2)]
                vel = round(d / dt, 1)
            self.prev_centroid, self.prev_ts = c, timestamp_ms
        else:
            self.prev_centroid = None

        latency_ms = (time.perf_counter() - t0) * 1000.0
        call_dt = (now - self.prev_call_t) if self.prev_call_t is not None else None
        self.prev_call_t = now
        status = self.tracker.status
        out = {
            "frame_idx": self.frame_idx,
            "timestamp_ms": round(float(timestamp_ms), 1),
            "status": status,
            "centroid_px": geom["centroid_px"] if geom else None,
            "centroid_norm": geom["centroid_norm"] if geom else None,
            "bbox": geom["bbox"] if geom else None,
            "obb": geom["obb"] if geom else None,
            "orientation_deg": geom["orientation_deg"] if geom else None,
            "area_px": geom["area_px"] if geom else 0,
            "area_pct": geom["area_pct"] if geom else 0.0,
            "displacement_px": disp,
            "velocity_px_s": vel,
            "fps_instant": round(1.0 / call_dt, 1) if call_dt else None,
            "latency_ms": round(latency_ms, 2),
            "vlm_sync_age_ms": round((time.monotonic() - self.last_sync_t) * 1000.0, 1) if self.last_sync_t else None,
            "vlm_busy": self.grounder.busy,
            "vlm_calls": self.grounder.calls,
        }
        return {"record": out, "mask": mask}
