"""Mask-geometry unit tests against exact analytic ground truth (synthetic rotated shapes)."""
import math
import os
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from mask_geometry import clean_mask, mask_geometry  # noqa: E402

W, H = 640, 480


_YY, _XX = np.mgrid[0:H, 0:W].astype(np.float64)


def _shape_frame(cx, cy, angle_deg):
    """Pixel-centre coordinates expressed in the shape's own (major, minor) axes. Angle: CCW, y up."""
    a = math.radians(angle_deg)
    dx, dy = _XX - cx, -(_YY - cy)  # flip y so the angle is the maths convention
    u = dx * math.cos(a) + dy * math.sin(a)
    v = -dx * math.sin(a) + dy * math.cos(a)
    return u, v


def rotated_rect_mask(cx, cy, w, h, angle_deg):
    """Exact rasterisation: a pixel is ON iff its centre lies inside the rotated rectangle.
    (cv2.fillPoly also fills every pixel the edge touches, biasing area by ~half a pixel of perimeter.)"""
    u, v = _shape_frame(cx, cy, angle_deg)
    # half-open intervals [-w/2, w/2): edges that fall exactly on pixel centres are counted once, not twice
    return ((u >= -w / 2) & (u < w / 2) & (v >= -h / 2) & (v < h / 2)).astype(np.uint8) * 255


def ellipse_mask(cx, cy, a, b, angle_deg):
    u, v = _shape_frame(cx, cy, angle_deg)
    return (((u / a) ** 2 + (v / b) ** 2) <= 1.0).astype(np.uint8) * 255


def angle_diff(a, b):
    d = (a - b) % 180.0
    return min(d, 180.0 - d)


class TestMaskGeometry(unittest.TestCase):
    def test_rotated_rectangles(self):
        for ang in (-75, -40, -10, 0, 15, 33, 60, 89):
            for (cx, cy) in ((320.0, 240.0), (150.5, 330.25)):
                w, h = 140, 50
                g = mask_geometry(rotated_rect_mask(cx, cy, w, h, ang))
                with self.subTest(angle=ang, center=(cx, cy)):
                    self.assertAlmostEqual(g["centroid_px"][0], cx, delta=0.6)
                    self.assertAlmostEqual(g["centroid_px"][1], cy, delta=0.6)
                    self.assertLess(abs(g["area_px"] - w * h) / (w * h), 0.005)  # within 0.5 %
                    self.assertLess(angle_diff(g["orientation_deg"], ang), 0.25)  # within 0.25 deg
                    self.assertAlmostEqual(g["centroid_norm"][0], g["centroid_px"][0] / W, places=4)
                    self.assertAlmostEqual(g["area_pct"], 100 * g["area_px"] / (W * H), places=3)

    def test_rotated_ellipse(self):
        g = mask_geometry(ellipse_mask(300, 200, 90, 30, 25))
        self.assertAlmostEqual(g["centroid_px"][0], 300, delta=0.5)
        self.assertAlmostEqual(g["centroid_px"][1], 200, delta=0.5)
        self.assertLess(abs(g["area_px"] - math.pi * 90 * 30) / (math.pi * 90 * 30), 0.005)
        self.assertLess(angle_diff(g["orientation_deg"], 25), 0.5)

    def test_axis_aligned_bbox_exact(self):
        m = np.zeros((H, W), np.uint8)
        m[100:150, 200:290] = 255
        g = mask_geometry(m)
        self.assertEqual(g["bbox"], [200, 100, 90, 50])
        self.assertEqual(g["area_px"], 90 * 50)
        self.assertEqual(g["centroid_px"], [244.5, 124.5])
        self.assertLess(angle_diff(g["orientation_deg"], 0), 1e-6)

    def test_empty_mask(self):
        self.assertIsNone(mask_geometry(np.zeros((H, W), np.uint8)))

    def test_clean_mask_removes_noise_and_keeps_best_component(self):
        rng = np.random.default_rng(0)
        m = rotated_rect_mask(320, 240, 120, 60, 30)
        speckle = (rng.random((H, W)) > 0.995).astype(np.uint8) * 255  # salt noise
        m2 = m | speckle
        m2[400:415, 50:65] = 255  # small separate blob
        m2[236:244, 316:324] = 0  # pinhole inside the object
        c = clean_mask(m2, min_area=300)
        n, _ = cv2.connectedComponents(c)
        self.assertEqual(n - 1, 1)  # exactly one component left
        g, g0 = mask_geometry(c), mask_geometry(m)
        self.assertLess(abs(g["area_px"] - g0["area_px"]) / g0["area_px"], 0.03)
        self.assertAlmostEqual(g["centroid_px"][0], 320, delta=1.0)
        # prefer_point picks the component near the prediction even if it is smaller
        two = np.zeros((H, W), np.uint8)
        two[50:150, 50:150] = 255
        two[300:360, 400:460] = 255
        sel = mask_geometry(clean_mask(two, prefer_point=(430, 330)))
        self.assertAlmostEqual(sel["centroid_px"][0], 429.5, delta=1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
