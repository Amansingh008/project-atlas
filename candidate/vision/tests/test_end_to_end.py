"""
End-to-end test on the synthetic sequence, fed frame-by-frame through process_frame() at real time
(30 fps) with a deliberately slow grounder (400 ms) to exercise the asynchronous path.

Checks: status passes TRACKING -> LOST -> REACQUIRING -> TRACKING around the absence segment,
no mask is ever reported while the object is absent, centroid/angle accuracy while tracking,
the per-frame output schema, and that the frame loop never waited for the VLM.
"""
import json
import os
import sys
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from grounder import LocalColorBackend, VisionGrounder  # noqa: E402
from pipeline import VisionPipeline  # noqa: E402
import synthetic  # noqa: E402

REQUIRED = ["frame_idx", "timestamp_ms", "status", "centroid_px", "centroid_norm", "bbox", "orientation_deg",
            "area_px", "area_pct", "fps_instant", "vlm_sync_age_ms"]


def run_sequence(latency_ms=400, n=210, fps=30.0, out_path=None):
    grounder = VisionGrounder(LocalColorBackend(), sim_latency_ms=latency_ms)
    pipe = VisionPipeline(grounder, keyframe_interval_s=3.0)
    recs, gts = [], []
    t0 = time.monotonic()
    for frame, gt in synthetic.sequence(n):
        ts = gt["frame_idx"] * 1000.0 / fps
        delay = t0 + ts / 1000.0 - time.monotonic()
        if delay > 0:
            time.sleep(delay)  # deliver frames like a live 30 fps stream
        recs.append(pipe.process_frame(frame, ts, "the red box")["record"])
        gts.append(gt)
    grounder.close()
    if out_path:
        with open(out_path, "w") as fh:
            for r in recs:
                fh.write(json.dumps(r) + "\n")
    return recs, gts


class TestEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        out = os.path.join(HERE, "..", "out", "test_tracks.jsonl")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        cls.recs, cls.gts = run_sequence(out_path=out)

    def test_schema(self):
        for r in self.recs:
            for k in REQUIRED:
                self.assertIn(k, r)
            self.assertIn(r["status"], ("TRACKING", "REACQUIRING", "LOST"))

    def test_lost_reacquire_cycle(self):
        st = [r["status"] for r in self.recs]
        first_track = st.index("TRACKING")
        lost = next(i for i in range(first_track, len(st)) if st[i] == "LOST" and 95 <= i <= 134)
        reacq = next(i for i in range(lost, len(st)) if st[i] == "REACQUIRING" and i >= 135)
        back = next(i for i in range(reacq, len(st)) if st[i] == "TRACKING")
        self.assertLess(first_track, 30, "initial lock should happen within ~1 s")
        self.assertLessEqual(lost, 95 + 10, "absence should be declared LOST quickly")
        self.assertLessEqual(back, 135 + 10, "should re-acquire within ~10 frames of re-entry")

    def test_no_hallucinated_mask_when_absent(self):
        for r, g in zip(self.recs, self.gts):
            if not g["present"]:
                self.assertEqual(r["area_px"], 0, f"frame {r['frame_idx']}: mask reported for an absent object")
                self.assertIsNone(r["centroid_px"])
            if r["status"] == "LOST":
                self.assertEqual(r["area_px"], 0)

    def test_tracking_accuracy(self):
        errs, aerrs = [], []
        for r, g in zip(self.recs, self.gts):
            if r["status"] == "TRACKING" and g["present"] and not g.get("occluded"):
                errs.append(((r["centroid_px"][0] - g["center"][0]) ** 2 + (r["centroid_px"][1] - g["center"][1]) ** 2) ** 0.5)
                d = (r["orientation_deg"] - g["angle_deg"]) % 180
                aerrs.append(min(d, 180 - d))
        self.assertGreater(len(errs), 120)
        self.assertLess(max(errs), 3.0)
        self.assertLess(max(aerrs), 3.0)

    def test_loop_never_blocks_on_vlm(self):
        lat = [r["latency_ms"] for r in self.recs]
        self.assertLess(max(lat), 66.0, "a frame took longer than a 15 fps budget — something blocked")
        self.assertTrue(any(r["vlm_busy"] for r in self.recs), "VLM calls should overlap with frame processing")



class TestGreyObject(unittest.TestCase):
    """A white/silver target on a grey scene: hue is meaningless, so the tracker must switch to its
    saturation-value model. Same absence cycle, same no-hallucination rule."""

    def test_white_bar_cycle(self):
        import math
        import cv2
        import numpy as np
        bg = (synthetic.background() * 0.6).astype(np.uint8)
        g = VisionGrounder(LocalColorBackend(), sim_latency_ms=300)
        p = VisionPipeline(g)
        st, errs, t0 = [], [], time.monotonic()
        for i in range(150):
            f = bg.copy()
            present = not (70 <= i <= 99)
            cx, cy, ang = synthetic.target_pose(i if i < 70 else i + 40)
            if present:
                box = cv2.boxPoints(((cx, cy), (110, 30), -ang))
                cv2.fillPoly(f, [np.round(box).astype(np.int32)], (215, 215, 220), lineType=cv2.LINE_AA)
            f = np.clip(f.astype(np.int16) + np.random.default_rng(i).integers(-6, 7, f.shape), 0, 255).astype(np.uint8)
            d = t0 + i / 30 - time.monotonic()
            if d > 0:
                time.sleep(d)
            r = p.process_frame(f, i * 33.3, "the white bar")["record"]
            st.append(r["status"])
            if not present:
                self.assertEqual(r["area_px"], 0)
            elif r["centroid_px"]:
                errs.append(math.hypot(r["centroid_px"][0] - cx, r["centroid_px"][1] - cy))
        g.close()
        self.assertIn("TRACKING", st[:30])
        self.assertIn("LOST", st[70:100])
        self.assertIn("TRACKING", st[100:112])
        self.assertLess(max(errs), 3.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
