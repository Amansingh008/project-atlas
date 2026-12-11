"""
Sustained sampling-rate benchmark (CPU only).

Runs process_frame() back-to-back (no pacing) on:
  A) 640x480 synthetic stream, 600 frames
  B) 1280x720 frames (processed at 640-wide working resolution), 300 frames
  C) 640x480 with a 1500 ms VLM latency + 1 s keyframes (proves slow grounding never stalls the loop)
  D) optional: --video <file> --prompt "<text>" (your own footage)
Reports avg / p95 / max per-frame latency and FPS; exits non-zero if p95 is slower than 15 FPS.
Writes out/benchmark.json.
"""
import argparse
import json
import os
import statistics
import sys
import time

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from grounder import LocalColorBackend, VisionGrounder, make_grounder  # noqa: E402
from pipeline import VisionPipeline  # noqa: E402
import synthetic  # noqa: E402


def summarize(name, lat, extra=None):
    s = sorted(lat)
    p95 = s[min(len(s) - 1, int(0.95 * len(s)))]
    avg = statistics.fmean(lat)
    row = {"name": name, "frames": len(lat), "avg_ms": round(avg, 3), "p95_ms": round(p95, 3), "max_ms": round(s[-1], 3),
           "fps_avg": round(1000 / avg, 1), "fps_p95": round(1000 / p95, 1)}
    row.update(extra or {})
    print(f"  {name:<38} avg {avg:6.2f} ms | p95 {p95:6.2f} ms | max {s[-1]:6.2f} ms | {1000 / avg:7.1f} FPS avg | {1000 / p95:7.1f} FPS p95")
    return row


def bench_frames(frames, latency_ms=0.0, keyframe_s=3.0, prompt="the red box", warm_s=0.6, backend=None):
    g = VisionGrounder(backend or LocalColorBackend(), sim_latency_ms=latency_ms)
    p = VisionPipeline(g, keyframe_interval_s=keyframe_s)
    # warm-up: let the first grounding land so we time real tracking, not an idle loop
    t_end = time.monotonic() + warm_s
    i = 0
    while time.monotonic() < t_end:
        p.process_frame(frames[i % len(frames)], i * 33.3, prompt)
        i += 1
        time.sleep(0.01)
    lat, tracking = [], 0
    for j, f in enumerate(frames):
        t = time.perf_counter()
        r = p.process_frame(f, (i + j) * 33.3, prompt)["record"]
        lat.append((time.perf_counter() - t) * 1000)
        tracking += r["status"] == "TRACKING"
    calls = g.calls
    g.close()
    return lat, {"tracking_frames": tracking, "vlm_calls": calls}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video")
    ap.add_argument("--prompt", default="the red box")
    ap.add_argument("--grounder", default="local")
    args = ap.parse_args()

    print(f"OpenCV {cv2.__version__}, threads={cv2.getNumThreads()}")
    base = [f for f, _ in synthetic.sequence(210)]
    vis = [f for i, f in enumerate(base) if not (95 <= i <= 134)]
    rows = []
    frames_a = (vis * 4)[:600]
    lat, ex = bench_frames(frames_a)
    rows.append(summarize("A 640x480 synthetic (600 frames)", lat, ex))
    frames_b = [cv2.resize(f, (1280, 720)) for f in vis][:150] * 2
    lat, ex = bench_frames(frames_b, warm_s=0.8)
    rows.append(summarize("B 1280x720 -> 640 working (300 frames)", lat, ex))
    lat, ex = bench_frames(frames_a[:300], latency_ms=1500, keyframe_s=1.0, warm_s=1.8)
    rows.append(summarize("C 640x480, VLM 1500 ms, keyframe 1 s", lat, ex))
    if args.video:
        cap = cv2.VideoCapture(args.video)
        frames = []
        while len(frames) < 600:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        g = make_grounder(args.grounder)
        lat, ex = bench_frames(frames, prompt=args.prompt, warm_s=3.0, backend=g.backend)
        rows.append(summarize(f"D {os.path.basename(args.video)}", lat, ex))

    out = os.path.join(HERE, "..", "out", "benchmark.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        json.dump(rows, fh, indent=2)
    worst = max(r["p95_ms"] for r in rows)
    ok = worst <= 1000 / 15
    print(f"RESULT: {'PASS' if ok else 'FAIL'} — worst p95 {worst:.2f} ms => {1000 / worst:.1f} FPS (target >= 15 FPS). Saved {out}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
