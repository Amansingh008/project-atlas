"""
Single entry point.

  python runner.py --prompt "the red box" --video samples/synthetic_red_box.mp4
  python runner.py --prompt "the person holding a backpack" --live 0            # webcam 0
  python runner.py --prompt "the silver wrench" --live path/to/frames_dir       # directory stream
  python runner.py --prompt "..." --live http://host:8080/video                 # MJPEG / RTSP / HTTP stream

Grounder: --grounder auto (default: api if VISION_* env vars are set, else local) | api | local | mock.
Outputs: out/tracks.jsonl (one JSON object per frame) and out/annotated.mp4 (overlay video).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from grounder import load_dotenv, make_grounder  # noqa: E402
from overlay import draw  # noqa: E402
from pipeline import VisionPipeline  # noqa: E402

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def frame_source(args):
    """Yield (frame, timestamp_ms, src_fps). Same generator shape for every input mode."""
    if args.video:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            raise SystemExit(f"cannot open video {args.video}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        i = 0
        t0 = time.monotonic()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ts = i * 1000.0 / fps
            if not args.fast:  # play at the file's real frame rate, exactly like a live stream
                delay = t0 + ts / 1000.0 - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
            yield frame, ts, fps
            i += 1
        cap.release()
        return
    live = args.live
    t0 = time.monotonic()
    if os.path.isdir(live):  # sequential frame directory (also works as a growing "drop folder" stream)
        files = sorted(f for f in glob.glob(os.path.join(live, "*")) if f.lower().endswith(IMG_EXT))
        for f in files:
            frame = cv2.imread(f)
            if frame is not None:
                yield frame, (time.monotonic() - t0) * 1000.0, args.fps
        return
    cap = cv2.VideoCapture(int(live) if live.isdigit() else live)  # webcam index or URL
    if not cap.isOpened():
        raise SystemExit(f"cannot open live source {live}")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        yield frame, (time.monotonic() - t0) * 1000.0, cap.get(cv2.CAP_PROP_FPS) or args.fps
    cap.release()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Prompt-driven segmentation & localisation")
    ap.add_argument("--prompt", required=True, help="plain-English description of the target")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", help="video file")
    src.add_argument("--live", help="webcam index | frame directory | stream URL")
    ap.add_argument("--grounder", default="auto", choices=["auto", "api", "local", "mock"])
    ap.add_argument("--mock-file", help="grounding JSON for --grounder mock")
    ap.add_argument("--sim-latency-ms", type=float, default=0.0, help="add artificial VLM latency (non-blocking proof)")
    ap.add_argument("--keyframe-s", type=float, default=3.0, help="re-ground every N s while tracking")
    ap.add_argument("--work-width", type=int, default=640)
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    ap.add_argument("--no-video", action="store_true", help="skip writing annotated.mp4")
    ap.add_argument("--display", action="store_true", help="live preview window (q to quit)")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--fast", action="store_true", help="video file: process as fast as possible instead of real time")
    ap.add_argument("--fps", type=float, default=30.0, help="nominal fps for frame dirs / unknown streams")
    args = ap.parse_args(argv)

    load_dotenv(os.path.join(HERE, ".env"))
    grounder = make_grounder(args.grounder, args.mock_file, args.sim_latency_ms)
    pipe = VisionPipeline(grounder, work_width=args.work_width, keyframe_interval_s=args.keyframe_s)
    os.makedirs(args.out, exist_ok=True)
    tracks_path = os.path.join(args.out, "tracks.jsonl")
    writer = None
    lat, n, t_start = [], 0, time.monotonic()
    print(f"[vision] grounder={grounder.backend.name} prompt={args.prompt!r}")
    with open(tracks_path, "w", encoding="utf-8") as fh:
        for frame, ts, src_fps in frame_source(args):
            result = pipe.process_frame(frame, ts, args.prompt)
            rec = result["record"]
            fh.write(json.dumps(rec) + "\n")
            lat.append(rec["latency_ms"])
            n += 1
            if not args.no_video or args.display:
                fps_avg = 1000.0 / (sum(lat[-30:]) / len(lat[-30:])) if lat else None
                vis = draw(frame, rec, result["mask"], args.prompt, fps_avg)
                if not args.no_video:
                    if writer is None:
                        writer = cv2.VideoWriter(os.path.join(args.out, "annotated.mp4"),
                                                 cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (vis.shape[1], vis.shape[0]))
                    writer.write(vis)
                if args.display:
                    cv2.imshow("vision", vis)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
            for e in pipe.events:
                print("[vision]", e)
            pipe.events.clear()
            if args.max_frames and n >= args.max_frames:
                break
    if writer is not None:
        writer.release()
    grounder.close()
    if args.display:
        cv2.destroyAllWindows()
    if lat:
        s = sorted(lat)
        p95 = s[min(len(s) - 1, int(0.95 * len(s)))]
        avg = sum(lat) / len(lat)
        print(f"[vision] {n} frames | per-frame latency avg {avg:.2f} ms, p95 {p95:.2f} ms "
              f"=> {1000 / avg:.1f} FPS avg ({1000 / p95:.1f} FPS at p95) | VLM calls {grounder.calls} | "
              f"wall {time.monotonic() - t_start:.1f}s")
        print(f"[vision] wrote {tracks_path}" + ("" if args.no_video else f" and {os.path.join(args.out, 'annotated.mp4')}"))


if __name__ == "__main__":
    main()
