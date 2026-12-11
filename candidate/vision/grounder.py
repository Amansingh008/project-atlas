"""
VisionGrounder: turns a plain-English description into "where is it in THIS frame" — asynchronously.

The fast loop calls request(...) (returns immediately; ignored if a request is already in flight)
and poll() (returns a finished GroundingResult once). All slow work runs on ONE background worker
thread: the VLM/LLM HTTP call, then a GrabCut refinement of the returned box into a seed mask.
OpenCV releases the GIL inside grabCut / imencode, so the frame loop keeps running at full rate.

Backends (chosen by env vars / --grounder):
  api    : VISION_API_URL + VISION_API_KEY + VISION_MODEL. OpenAI-compatible /chat/completions by
           default; Gemini REST generateContent if the URL is a Google endpoint or VISION_PROVIDER=gemini.
  local  : offline, no key. Parses colour words ("red", "blue", ...) and left/right/top/bottom hints
           from the prompt and finds the matching blob with an HSV threshold.
  mock   : replays a JSON grounding file (e.g. a response pasted from a web chat).
Every backend can add artificial latency (--sim-latency-ms) to prove the loop never blocks.
"""
from __future__ import annotations

import base64
import json
import os
import re
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np

GROUNDING_PROMPT = """You are a precise visual grounding system.
Find the single object that best matches this description: "{description}".
Reply with ONLY a JSON object, no prose, no markdown:
{{"found": true|false, "bbox": [x_min, y_min, x_max, y_max], "confidence": 0.0-1.0, "label": "<short name>"}}
- bbox coordinates are normalised to [0,1] relative to image width/height (x right, y down).
- If the object is NOT clearly visible, reply {{"found": false, "bbox": null, "confidence": 0.0, "label": ""}}.
  Never guess a location for an object you cannot see."""


@dataclass
class GroundingResult:
    found: bool
    bbox_px: list[int] | None  # [x, y, w, h] in the requested frame's pixels
    confidence: float
    frame_idx: int
    requested_at: float  # time.monotonic() when the frame was sent
    completed_at: float
    source: str
    label: str = ""
    seed_mask: np.ndarray | None = None  # GrabCut-refined mask on the requested frame
    frame: np.ndarray | None = field(default=None, repr=False)
    error: str | None = None


# --------------------------------------------------------------------------- helpers
def _parse_json_reply(text: str) -> dict:
    """Extract the first JSON object from a model reply (tolerates ```json fences / extra prose)."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"no JSON object in reply: {text[:200]!r}")
    return json.loads(m.group(0))


def _bbox_to_px(raw, w: int, h: int) -> list[int] | None:
    """Accept [x0,y0,x1,y1] normalised (0-1), 0-1000 scale, or pixels; return [x,y,w,h] px."""
    if not raw or len(raw) != 4:
        return None
    vals = [float(v) for v in raw]
    mx = max(vals)
    if mx <= 1.5:  # normalised [0,1] (what the prompt asks for)
        sx, sy = w, h
    elif max(w, h) < mx <= 1000:  # larger than the image itself -> 0-1000 grid (Gemini-style)
        sx, sy = w / 1000.0, h / 1000.0
    else:  # already pixels
        sx = sy = 1.0
    x0, y0, x1, y1 = vals[0] * sx, vals[1] * sy, vals[2] * sx, vals[3] * sy
    x0, x1 = sorted((max(0, x0), min(w - 1, x1)))
    y0, y1 = sorted((max(0, y0), min(h - 1, y1)))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    return [int(x0), int(y0), int(x1 - x0), int(y1 - y0)]


def grabcut_seed(frame: np.ndarray, bbox: list[int], iters: int = 3) -> np.ndarray | None:
    """Refine a grounding box into a pixel mask (run in the worker thread, never the fast loop)."""
    h, w = frame.shape[:2]
    x, y, bw, bh = bbox
    pad = int(0.15 * max(bw, bh)) + 4
    X0, Y0 = max(0, x - pad), max(0, y - pad)
    X1, Y1 = min(w, x + bw + pad), min(h, y + bh + pad)
    crop = frame[Y0:Y1, X0:X1]
    scale = min(1.0, 160.0 / max(crop.shape[:2]))  # GrabCut on <=160 px crop keeps it ~10-40 ms
    small = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else crop
    rect = (int((x - X0) * scale), int((y - Y0) * scale), max(2, int(bw * scale)), max(2, int(bh * scale)))
    gmask = np.zeros(small.shape[:2], np.uint8)
    try:
        cv2.grabCut(small, gmask, rect, np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64),
                    iters, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return None
    fg = np.where((gmask == cv2.GC_FGD) | (gmask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    if scale < 1:
        fg = cv2.resize(fg, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST)
    full = np.zeros((h, w), np.uint8)
    full[Y0:Y1, X0:X1] = fg
    return full if full.any() else None


# --------------------------------------------------------------------------- backends
class ApiBackend:
    """OpenAI-compatible chat/completions (default) or Gemini generateContent REST."""

    name = "api"

    def __init__(self, url: str, key: str, model: str, provider: str | None = None, timeout: float = 30.0):
        self.url, self.key, self.model, self.timeout = url.rstrip("/"), key, model, timeout
        self.provider = provider or ("gemini" if "generativelanguage.googleapis.com" in url else "openai")
        self.name = f"api:{self.provider}"

    def ground(self, frame: np.ndarray, description: str) -> dict:
        h, w = frame.shape[:2]
        scale = min(1.0, 768.0 / max(h, w))
        img = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame
        ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        b64 = base64.b64encode(jpg.tobytes()).decode()
        prompt = GROUNDING_PROMPT.format(description=description)
        if self.provider == "gemini":
            url = self.url if ":generateContent" in self.url else f"{self.url}/models/{self.model}:generateContent"
            url += ("&" if "?" in url else "?") + f"key={self.key}"
            body = {"contents": [{"parts": [{"text": prompt}, {"inline_data": {"mime_type": "image/jpeg", "data": b64}}]}],
                    "generationConfig": {"temperature": 0}}
            headers = {"Content-Type": "application/json"}
        else:
            url = self.url if self.url.endswith("/chat/completions") else f"{self.url}/chat/completions"
            body = {"model": self.model, "temperature": 0, "max_tokens": 200,
                    "messages": [{"role": "user", "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}]}]}
            headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"}
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode())
        if self.provider == "gemini":
            text = data["candidates"][0]["content"]["parts"][0]["text"]
        else:
            text = data["choices"][0]["message"]["content"]
        reply = _parse_json_reply(text)
        if "box_2d" in reply and "bbox" not in reply:  # Gemini native [ymin,xmin,ymax,xmax] on 0-1000
            y0, x0, y1, x1 = reply["box_2d"]
            reply["bbox"] = [x0 / 1000, y0 / 1000, x1 / 1000, y1 / 1000]
        return reply


COLOR_RANGES = {  # HSV (OpenCV: H 0-179)
    # Ranges checked on real photos: an orange spacesuit is H~8 / S~175, skin is H~13 but S~70,
    # blond hair H~20 / S~100 -> high saturation is what separates "orange object" from skin/hair.
    "red": [((0, 110, 60), (6, 255, 255)), ((170, 110, 60), (179, 255, 255))],
    "orange": [((4, 130, 90), (18, 255, 255))],
    "yellow": [((22, 90, 80), (35, 255, 255))],
    "green": [((36, 60, 40), (85, 255, 255))],
    "cyan": [((86, 60, 60), (99, 255, 255))],
    "blue": [((100, 80, 40), (130, 255, 255))],
    "purple": [((131, 60, 40), (160, 255, 255))],
    "pink": [((161, 50, 80), (169, 255, 255))],
    "white": [((0, 0, 200), (179, 40, 255))],
    "black": [((0, 0, 0), (179, 255, 45))],
    "silver": [((0, 0, 120), (179, 35, 220))],
    "gray": [((0, 0, 70), (179, 35, 190))],
    "grey": [((0, 0, 70), (179, 35, 190))],
}


class LocalColorBackend:
    """Offline grounding with no API key: colour words + coarse spatial hints from the prompt."""

    name = "local"

    def ground(self, frame: np.ndarray, description: str) -> dict:
        desc = description.lower()
        colors = [c for c in COLOR_RANGES if re.search(rf"\b{c}\b", desc)]
        if not colors:
            return {"found": False, "bbox": None, "confidence": 0.0, "label": "",
                    "note": "local grounder needs a colour word; use --grounder api for free-form prompts"}
        h, w = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = np.zeros((h, w), np.uint8)
        for lo, hi in COLOR_RANGES[colors[0]]:
            mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, _, stats, cents = cv2.connectedComponentsWithStats(mask)
        cands = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= max(60, 0.0004 * w * h)]
        if not cands:
            return {"found": False, "bbox": None, "confidence": 0.0, "label": colors[0]}
        key = lambda i: -stats[i, cv2.CC_STAT_AREA]  # default: largest blob
        if "left" in desc:
            key = lambda i: cents[i][0]
        elif "right" in desc:
            key = lambda i: -cents[i][0]
        elif "top" in desc or "upper" in desc:
            key = lambda i: cents[i][1]
        elif "bottom" in desc or "lower" in desc:
            key = lambda i: -cents[i][1]
        i = sorted(cands, key=key)[0]
        x, y, bw, bh = stats[i, :4]
        return {"found": True, "bbox": [x / w, y / h, (x + bw) / w, (y + bh) / h], "confidence": 0.7, "label": colors[0]}


class MockBackend:
    """Replays grounding JSON: one object, or a list of {"from":f,"to":f,...} entries by frame index."""

    name = "mock"

    def __init__(self, path: str):
        with open(path, encoding="utf-8") as fh:
            self.data = json.load(fh)

    def ground(self, frame: np.ndarray, description: str, frame_idx: int = 0) -> dict:
        entry = self.data
        if isinstance(self.data, list):
            entry = next((e for e in self.data if e.get("from", 0) <= frame_idx <= e.get("to", 10 ** 9)),
                         {"found": False, "bbox": None, "confidence": 0.0})
        if entry.get("found") and entry.get("use_local_color"):
            # scripted "correct VLM": the schedule says WHEN the object is visible, colour finds WHERE
            return LocalColorBackend().ground(frame, description)
        return entry


# --------------------------------------------------------------------------- async wrapper
class VisionGrounder:
    def __init__(self, backend, sim_latency_ms: float = 0.0, refine: bool = True):
        self.backend = backend
        self.sim_latency = sim_latency_ms / 1000.0
        self.refine = refine
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vlm")
        self._future = None
        self._lock = threading.Lock()
        self.calls = 0

    @property
    def busy(self) -> bool:
        return self._future is not None and not self._future.done()

    def request(self, frame: np.ndarray, description: str, frame_idx: int) -> bool:
        """Non-blocking. Returns False (and does nothing) if a request is already in flight."""
        with self._lock:
            if self.busy:
                return False
            self.calls += 1
            self._future = self._pool.submit(self._work, frame.copy(), description, frame_idx, time.monotonic())
            return True

    def poll(self) -> GroundingResult | None:
        """Non-blocking. Returns a finished result exactly once."""
        with self._lock:
            if self._future is None or not self._future.done():
                return None
            fut, self._future = self._future, None
        return fut.result()

    def wait_idle(self, timeout: float = 60.0) -> None:
        t0 = time.monotonic()
        while self.busy and time.monotonic() - t0 < timeout:
            time.sleep(0.005)

    def _work(self, frame, description, frame_idx, t_req) -> GroundingResult:
        h, w = frame.shape[:2]
        try:
            if self.sim_latency:
                time.sleep(self.sim_latency)
            if isinstance(self.backend, MockBackend):
                reply = self.backend.ground(frame, description, frame_idx)
            else:
                reply = self.backend.ground(frame, description)
            bbox = _bbox_to_px(reply.get("bbox") or reply.get("bbox_norm"), w, h) if reply.get("found") else None
            seed = grabcut_seed(frame, bbox) if (bbox and self.refine) else None
            return GroundingResult(bool(bbox), bbox, float(reply.get("confidence", 0.0) or 0.0), frame_idx, t_req,
                                   time.monotonic(), self.backend.name, reply.get("label", ""), seed, frame)
        except Exception as exc:  # network / parse errors must never crash the frame loop
            return GroundingResult(False, None, 0.0, frame_idx, t_req, time.monotonic(), self.backend.name,
                                   error=f"{type(exc).__name__}: {exc}")

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


def load_dotenv(path: str) -> None:
    """Minimal .env loader (no dependency). Existing environment variables win."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def make_grounder(mode: str = "auto", mock_file: str | None = None, sim_latency_ms: float = 0.0) -> VisionGrounder:
    """auto = api if VISION_API_KEY is set, else local."""
    url, key, model = os.getenv("VISION_API_URL"), os.getenv("VISION_API_KEY"), os.getenv("VISION_MODEL")
    if mode == "auto":
        mode = "api" if (url and key and model) else "local"
    if mode == "api":
        if not (url and key and model):
            raise SystemExit("--grounder api needs VISION_API_URL, VISION_API_KEY and VISION_MODEL (env or .env).")
        backend = ApiBackend(url, key, model, os.getenv("VISION_PROVIDER"))
    elif mode == "mock":
        if not mock_file:
            raise SystemExit("--grounder mock needs --mock-file path.json")
        backend = MockBackend(mock_file)
    else:
        backend = LocalColorBackend()
    return VisionGrounder(backend, sim_latency_ms=sim_latency_ms)
