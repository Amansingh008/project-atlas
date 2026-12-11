"""
Real-photo stress test: samples/astronaut_pan.mp4 (moving/zooming camera, lighting drift, noise, a dark
occluder) with prompt "the orange spacesuit". Frames 100-139 cut to a cat photo with orange-brown fur
and no spacesuit -> must be LOST with NO mask (hallucination test), then re-acquired.
Grounding = scripted "correct VLM" (mock/astronaut_schedule.json) with 600 ms latency.
Regenerate the video with: python tests/real_sequence.py  (needs scikit-image once).
"""
import json
import os
import sys
import time
import unittest

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)

from grounder import MockBackend, VisionGrounder  # noqa: E402
from pipeline import VisionPipeline  # noqa: E402

VIDEO = os.path.join(ROOT, "samples", "astronaut_pan.mp4")
SCHEDULE = os.path.join(ROOT, "mock", "astronaut_schedule.json")


@unittest.skipUnless(os.path.exists(VIDEO), "run tests/real_sequence.py first to create the sample video")
class TestRealVideo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        g = VisionGrounder(MockBackend(SCHEDULE), sim_latency_ms=600)
        p = VisionPipeline(g, keyframe_interval_s=3.0)
        cap = cv2.VideoCapture(VIDEO)
        cls.recs, i, t0 = [], 0, time.monotonic()
        while True:
            ok, f = cap.read()
            if not ok:
                break
            ts = i * 1000 / 30.0
            d = t0 + ts / 1000 - time.monotonic()
            if d > 0:
                time.sleep(d)
            cls.recs.append(p.process_frame(f, ts, "the orange spacesuit")["record"])
            i += 1
        g.close()
        with open(os.path.join(ROOT, "out", "test_real_tracks.jsonl"), "w") as fh:
            for r in cls.recs:
                fh.write(json.dumps(r) + "\n")

    def test_no_mask_on_cat_frames(self):
        for r in self.recs[100:140]:
            self.assertEqual(r["area_px"], 0, f"frame {r['frame_idx']}: hallucinated a spacesuit on the cat")
        self.assertIn("LOST", [r["status"] for r in self.recs[100:140]])

    def test_tracks_while_visible_and_reacquires(self):
        st = [r["status"] for r in self.recs]
        first = st.index("TRACKING")
        visible = [s for k, s in enumerate(st) if k >= first and not 100 <= k <= 139]
        self.assertGreater(visible.count("TRACKING") / len(visible), 0.9)
        back = next(k for k in range(140, len(st)) if st[k] == "TRACKING")
        self.assertLessEqual(back, 150)

    def test_mask_is_the_suit_not_a_fragment(self):
        areas = [r["area_pct"] for r in self.recs if r["status"] == "TRACKING"]
        self.assertGreater(sorted(areas)[len(areas) // 2], 15.0)  # suit fills ~20-35 % of these frames

    def test_frame_budget(self):
        lat = sorted(r["latency_ms"] for r in self.recs)
        self.assertLess(lat[int(0.95 * len(lat))], 1000 / 15)


if __name__ == "__main__":
    unittest.main(verbosity=2)
