# Level 3 — Live Prompt-Driven Segmentation & Localization

Finds the object described in plain English (e.g. *"the orange spacesuit"*), keeps a pixel mask on it at a high frame rate, and reports its centroid, bounding boxes, orientation, area, velocity and tracking status for every frame. It works on a video file or a live stream.

## Quick start (about 2 minutes, CPU only)
```bash
cd candidate/vision
pip install -r requirements.txt                       # opencv-python, numpy

python run_tests.py                                   # all tests + FPS benchmark (no API key needed)

# offline demo, no key: colour-word grounder + 600 ms simulated VLM latency
python runner.py --prompt "the red box" --video samples/synthetic_red_box.mp4 --grounder local --sim-latency-ms 600
```
Outputs go to `out/tracks.jsonl` (one JSON per frame) and `out/annotated.mp4` (overlay video). Add `--display` to watch live (press `q` to quit).

## Evaluator: live API key + unseen video (no code edits)
```bash
cp .env.example .env          # then fill in the 3 lines below (or export them in the shell)
#   VISION_API_URL=https://api.openai.com/v1          (any OpenAI-compatible endpoint)
#   VISION_API_KEY=...
#   VISION_MODEL=gpt-4o-mini
#   Gemini: VISION_API_URL=https://generativelanguage.googleapis.com/v1beta, VISION_MODEL=gemini-2.0-flash
#           (auto-detected from the URL; or set VISION_PROVIDER=gemini)

python runner.py --prompt "the person holding a backpack" --video /path/unseen.mp4
python runner.py --prompt "the silver wrench" --live 0                    # webcam 0
python runner.py --prompt "the red coffee mug near the left edge" --live ./frames_dir
python runner.py --prompt "..." --live http://192.168.1.20:8080/video      # MJPEG / RTSP / HTTP stream
```
`--grounder auto` (the default) uses the API whenever the three `VISION_*` variables are set, and the offline grounder otherwise. Video files play at their real frame rate, like a live feed; add `--fast` to process as fast as the CPU allows.

## Architecture
```
frames ─► process_frame(frame, timestamp_ms, description)           ← same API for every input mode
            │ 1. poll() async grounder (never waits)  ──► apply result: seed / drift re-seed / "not visible" demote
            │ 2. request() grounding if useful         ──► [background thread] VLM call → bbox → GrabCut seed mask
            │      (startup, every 3 s while TRACKING, every 1 s while LOST/REACQUIRING)
            │ 3. fast local segmentation (every frame, ~2-12 ms):
            │      colour-histogram back-projection (H-S, or S-V for grey/white/black objects; object vs local background)
            │      → threshold → morphological open/close → best connected component
            │      → validate (evidence score, plausible area, no teleport) → TRACKING / REACQUIRING / LOST
            └ 4. geometry from the mask: centroid, bbox, min-area rect, moment-based angle, area, velocity
```
| File | Role |
|---|---|
| `grounder.py` | `VisionGrounder` async adapter (1 worker thread) + backends: OpenAI-compatible / Gemini REST (`api`), offline colour grounder (`local`), scripted JSON (`mock`). Structured grounding prompt: JSON only, normalised bbox, `found:false` instead of guessing. |
| `segmenter_tracker.py` | High-FPS mask propagation + validation + state machine. |
| `mask_geometry.py` | `clean_mask()` (open → close → best component) and `mask_geometry()` (all spatial metrics, computed only from the mask). |
| `pipeline.py` | `VisionPipeline.process_frame()`: the single core API. |
| `runner.py` | CLI: `--prompt` plus `--video` or `--live`, writes `tracks.jsonl` and `annotated.mp4`. |
| `overlay.py` | Mask tint, contour, centroid cross, orientation arrow, oriented box, status badge, FPS, VLM age. |
| `tests/` | Geometry unit tests, synthetic end-to-end, real-photo stress test, FPS benchmark, sample generators. |

## Per-frame output (`out/tracks.jsonl`)
`frame_idx, timestamp_ms, status (TRACKING|REACQUIRING|LOST), centroid_px, centroid_norm, bbox [x,y,w,h], obb (4 corners), orientation_deg (CCW from +x, y up, range −90..90], area_px, area_pct, displacement_px, velocity_px_s, fps_instant, latency_ms, vlm_sync_age_ms, vlm_busy, vlm_calls`. When the object is not confirmed, `area_px = 0` and the geometry fields are `null`.

## Verification (`python run_tests.py`, all measured on a 2-core cloud CPU)
| Test | Result |
|---|---|
| Geometry unit tests: rotated rectangles (8 angles × 2 centres), rotated ellipse, exact bbox, noise cleanup | centroid ≤ 0.6 px, area ≤ 0.5 %, angle ≤ 0.25° |
| Synthetic end-to-end (400 ms VLM; partial occlusion; object absent for frames 95–134) | TRACKING → LOST → REACQUIRING → TRACKING, **0 masks while absent**, centroid error < 3 px, max frame latency < 66 ms |
| White/silver object on a grey scene (hue is meaningless, so the S-V model is used) | same full cycle, 0 masks while absent, centroid error ≤ 0.5 px |
| Real-photo stress test (camera pan/zoom, lighting drift, noise, occluder, flag distractor; cut to an orange cat for 40 frames) | **0 masks on the cat**, TRACKING on > 90 % of visible frames, re-acquired ≤ 10 frames after return |
| FPS benchmark | 640×480: avg 1.6 ms, p95 2.2 ms (≈ 450 FPS) · 1280×720: p95 2.0 ms · with 1.5 s VLM latency: p95 1.7 ms · real photo, large mask: avg 11.4 ms, **p95 15.9 ms (≈ 63 FPS)** — all ≥ 15 FPS |
| API adapters | tested against local fake OpenAI and Gemini servers (auth header, fenced JSON, Gemini `box_2d`); a dead endpoint is logged, retried at most once per second, and the loop keeps running |

## Known limitations
- The fast tracker is appearance-based. It uses a hue-saturation model for colourful objects and switches automatically to saturation-brightness for silver, white, black or grey ones. The hard cases are a target **touching another object of the same colour**, or a grey object on a background of the same brightness. VLM keyframes (every 3 s) catch drift and re-seed, but between keyframes the mask can bleed into the look-alike neighbour.
- The offline `local` grounder only understands colour words plus left/right/top/bottom. Free-form prompts ("the person holding a backpack") need `--grounder api`.
- Grounding is only as good as the VLM's box. If the model says `found:false`, the pipeline will not invent a mask.
