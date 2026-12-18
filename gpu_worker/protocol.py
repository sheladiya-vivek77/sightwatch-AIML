"""
Wire format between SightWatch and a GPU worker. One WebSocket carries many concurrent requests.

  request  (binary)  b"SWR1" | u32 header length | header JSON | blob 0 | blob 1 | ...
                     header: {"id": int, "op": ..., "ttl": seconds, ..., "sizes": [len(blob 0), ...]}
                     ttl = how long SightWatch waits for the answer; a request still queued after
                     that is dropped (code "expired") instead of run
  response (text)    {"t": "res", "id": int, "ok": bool, ...}            (any order: match by id)
  hello    (text)    {"t": "hello", "v": PROTOCOL_VERSION, "gpu": str, "models": {name: state}, ...}
  status   (text)    {"t": "status", "models": {name: state}, ...}       when a model's state changes

Requests (blobs are JPEG images):
  vandal       one VideoMAE clip. "key" names the camera's frame cache on the worker, "seqs" the
               clip's 16 frames, "new" the frames sent with this request (one blob each, 224x224:
               the model's input size), "keep_from" the oldest frame the camera may still use.
               -> {"p": P(vandalism), "ms", "bs": clips in the GPU batch}
  smoke        one full-resolution frame -> {"people": [{box, zs, clf, combo}], "ms"}
  smoke_det    the frame at the person detector's input size -> {"boxes": [[x1, y1, x2, y2, conf]], "ms"}
  smoke_crops  upper-body crops cut from the full-resolution frame -> {"zs": [..], "clf": [..] | null, "ms"}

Model states: loading | ready | error | off.

v2 (checking every frame): vandal frames stay cached for the camera's whole clip span instead of
one clip, and smoking can travel as a small frame plus crops (smoke_det + smoke_crops).
"""
from __future__ import annotations

import json
import re
import struct
from typing import List, Optional, Sequence, Tuple
from urllib.parse import parse_qs, quote, urlsplit, urlunsplit

import cv2
import numpy as np

PROTOCOL_VERSION = 2
MAGIC = b"SWR1"
_HEAD = struct.Struct("<4sI")
MAX_HEADER = 64 * 1024


def pack_request(header: dict, blobs: Sequence[bytes] = ()) -> bytes:
    head = json.dumps({**header, "sizes": [len(b) for b in blobs]}, separators=(",", ":")).encode()
    return b"".join([_HEAD.pack(MAGIC, len(head)), head, *blobs])


def unpack_request(data: bytes) -> Tuple[dict, List[memoryview]]:
    if len(data) < _HEAD.size:
        raise ValueError("message too short")
    magic, n = _HEAD.unpack_from(data)
    if magic != MAGIC or n > MAX_HEADER or _HEAD.size + n > len(data):
        raise ValueError("not a SightWatch request")
    header = json.loads(bytes(data[_HEAD.size:_HEAD.size + n]))
    if not isinstance(header, dict):
        raise ValueError("bad header")
    view, pos, blobs = memoryview(data), _HEAD.size + n, []
    for size in header.get("sizes") or []:
        if not isinstance(size, int) or size < 0 or pos + size > len(data):
            raise ValueError("bad blob size")
        blobs.append(view[pos:pos + size])
        pos += size
    return header, blobs


def encode_jpeg(bgr: np.ndarray, quality: int, full_color: bool = False) -> bytes:
    """full_color: keep the colour at full resolution (4:4:4). JPEG's default (4:2:0) halves it,
    which shifts the scores of small images (224x224 vandalism frames) much more than the quality
    setting does."""
    params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    if full_color and hasattr(cv2, "IMWRITE_JPEG_SAMPLING_FACTOR"):    # OpenCV >= 4.5.5
        params += [int(cv2.IMWRITE_JPEG_SAMPLING_FACTOR), int(cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444)]
    ok, buf = cv2.imencode(".jpg", bgr, params)
    if not ok:
        raise ValueError("JPEG encoding failed")
    return buf.tobytes()


def decode_jpeg(blob) -> np.ndarray:
    """JPEG bytes -> BGR frame."""
    img = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("bad JPEG")
    return img


def server_url(address: str, key: str) -> str:
    """The Server URL the worker prints: its address with the access key in the #fragment, so one
    paste into SightWatch carries both. Browsers never send a #fragment to any server, and
    SightWatch sends the key as an Authorization header, never inside a URL."""
    return f"{address.rstrip('/')}/#key={quote(key, safe='')}"


def split_key(url: str) -> Tuple[str, Optional[str]]:
    """'https://name.trycloudflare.com/#key=K' -> ('https://name.trycloudflare.com', 'K');
    a URL without a key -> (url, None)."""
    base, sep, fragment = (url or "").strip().partition("#")
    key = parse_qs(fragment).get("key", [""])[0].strip() if sep else ""
    base = re.sub(r"(?<=[^:/])/+$", "", base.strip())   # 'https://x.com/' -> 'https://x.com'
    return base, (key or None)


_PLAIN_HOSTS = ("localhost", "127.", "10.", "192.168.", "172.")


def worker_ws_url(url: str) -> str:
    """The address the worker printed -> its WebSocket URL.

    'https://name.trycloudflare.com' -> 'wss://name.trycloudflare.com/ws'
    '192.168.1.50:8700'              -> 'ws://192.168.1.50:8700/ws'   (a GPU PC on the same network)
    """
    u = split_key(url)[0]
    if not u:
        raise ValueError("Paste the Server URL the GPU server printed.")
    if "://" not in u:
        host = u.split("/")[0]
        u = ("http://" if ":" in host or host.startswith(_PLAIN_HOSTS) else "https://") + u
    parts = urlsplit(u)
    scheme = {"https": "wss", "http": "ws", "wss": "wss", "ws": "ws"}.get(parts.scheme.lower())
    if not scheme or not parts.hostname:
        raise ValueError("Use the Server URL the GPU server printed, e.g. https://name.trycloudflare.com/#key=…")
    path = parts.path.rstrip("/")
    if not path.endswith("/ws"):
        path += "/ws"
    return urlunsplit((scheme, parts.netloc, path, parts.query, ""))
