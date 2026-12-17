"""
CPU scheduling helpers shared by the video pipeline and the AI engines.

On a CPU-only box the AI models (SigLIP, VideoMAE, YOLO) can easily saturate every core.
Video threads (decode, encode, the asyncio server loop) are therefore raised one priority
step, so the OS always runs them first and the AI only uses the CPU time that is left.
Torch also keeps one core free by default.

Environment:
  SW_AI_THREADS   intra-op threads for torch models (default: CPU count - 1, min 1)
"""
from __future__ import annotations

import os
import threading

_torch_configured = False
_torch_lock = threading.Lock()

# First-time imports of big packages (transformers, openvino, ...) are not safe to run from two
# threads at once: Python can hand one thread a half-initialised module ("cannot import name
# 'AutoModel' from 'transformers'"). Every AI engine loads its model while holding this lock, so
# models that are switched on together load one after another instead of failing.
MODEL_LOAD_LOCK = threading.RLock()


def ai_threads() -> int:
    env = os.getenv("SW_AI_THREADS", "").strip()
    if env.isdigit() and int(env) > 0:
        return int(env)
    return max(1, (os.cpu_count() or 2) - 1)


def configure_torch(torch) -> None:
    """Limit torch's CPU thread pools once per process (safe to call from every model)."""
    global _torch_configured
    with _torch_lock:
        if _torch_configured:
            return
        _torch_configured = True
        try:
            torch.set_num_threads(ai_threads())
        except Exception:
            pass
        try:
            torch.set_num_interop_threads(1)
        except Exception:  # only allowed before the first parallel op; harmless if too late
            pass


def tune_interpreter() -> None:
    """Hand the GIL over every 1 ms instead of Python's default 5 ms.

    Loading a model (imports, building layers, reading weights) is pure Python and holds the GIL;
    every camera frame needs the GIL a few times between OpenCV calls, so a shorter switch
    interval keeps video flowing while models load. SW_GIL_SWITCH_MS overrides it."""
    import sys

    try:
        ms = float(os.getenv("SW_GIL_SWITCH_MS", "1"))
        if ms > 0:
            sys.setswitchinterval(ms / 1000.0)
    except ValueError:
        pass


def boost_current_thread() -> None:
    """Run the calling thread one step above normal priority (Windows); no-op elsewhere."""
    if os.name != "nt":
        return
    try:
        import ctypes

        k32 = ctypes.windll.kernel32
        k32.SetThreadPriority(k32.GetCurrentThread(), 1)  # THREAD_PRIORITY_ABOVE_NORMAL
    except Exception:
        pass
