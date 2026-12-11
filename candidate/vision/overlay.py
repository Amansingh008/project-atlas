"""Visual overlay: semi-transparent mask, cleaned contour, centroid crosshair, principal-axis arrow,
oriented box, status badge, FPS counter, VLM sync age and prompt."""
from __future__ import annotations

import math

import cv2
import numpy as np

STATUS_COLORS = {"TRACKING": (60, 200, 60), "REACQUIRING": (0, 190, 255), "LOST": (60, 60, 230)}


def draw(frame: np.ndarray, record: dict, mask: np.ndarray, prompt: str, fps_avg: float | None = None) -> np.ndarray:
    out = frame.copy()
    if mask is not None and mask.any():
        tint = np.zeros_like(out)
        tint[:] = (255, 0, 255)
        m3 = mask > 0
        out[m3] = cv2.addWeighted(out, 0.55, tint, 0.45, 0)[m3]
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, (255, 255, 0), 2, cv2.LINE_AA)
    if record.get("obb"):
        cv2.polylines(out, [np.round(np.array(record["obb"])).astype(np.int32)], True, (0, 255, 255), 1, cv2.LINE_AA)
    if record.get("centroid_px"):
        cx, cy = record["centroid_px"]
        c = (int(round(cx)), int(round(cy)))
        cv2.drawMarker(out, c, (255, 255, 255), cv2.MARKER_CROSS, 22, 2, cv2.LINE_AA)
        if record.get("orientation_deg") is not None and record.get("bbox"):
            L = 0.6 * max(record["bbox"][2], record["bbox"][3])
            a = math.radians(record["orientation_deg"])
            tip = (int(cx + L * math.cos(a)), int(cy - L * math.sin(a)))  # maths angle, y up
            cv2.arrowedLine(out, c, tip, (0, 0, 255), 2, cv2.LINE_AA, tipLength=0.2)
    st = record["status"]
    col = STATUS_COLORS.get(st, (200, 200, 200))
    cv2.rectangle(out, (8, 8), (190, 40), col, -1)
    cv2.putText(out, st, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
    fps = record.get("fps_instant")
    lines = [
        f"FPS {fps_avg:.1f}" if fps_avg else (f"FPS {fps:.1f}" if fps else "FPS --"),
        f"latency {record['latency_ms']:.1f} ms",
        f"VLM age {record['vlm_sync_age_ms']:.0f} ms" if record.get("vlm_sync_age_ms") is not None else "VLM age --",
    ]
    if record.get("centroid_px"):
        lines.append(f"c=({record['centroid_px'][0]:.0f},{record['centroid_px'][1]:.0f}) th={record['orientation_deg']:.0f}deg A={record['area_pct']:.2f}%")
    panel = out[4:28 + 18 * len(lines), 196:520]
    panel[:] = (panel * 0.35).astype(np.uint8)  # dark backing so text stays readable on any scene
    for k, t in enumerate(lines):
        cv2.putText(out, t, (200, 22 + 18 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(out, t, (200, 22 + 18 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
    h = out.shape[0]
    strip = out[h - 30:h, :]
    strip[:] = (strip * 0.35).astype(np.uint8)
    cv2.putText(out, f'prompt: "{prompt[:70]}"', (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(out, f'prompt: "{prompt[:70]}"', (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
    return out
