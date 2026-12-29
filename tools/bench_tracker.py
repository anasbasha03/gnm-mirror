"""Time the landmark network for a few thread counts (about 5 s each)."""
import sys, time
from pathlib import Path
import cv2, numpy as np
from ai_edge_litert.interpreter import Interpreter
root = Path(__file__).resolve().parent.parent
img = np.zeros((448, 448, 3), np.uint8)
if len(sys.argv) > 1:
    img = cv2.resize(cv2.imread(sys.argv[1]), (448, 448))[..., ::-1].copy()
for th in (2, 4, 6, 8):
    it = Interpreter(str(root / "models/glr_small.tflite"), num_threads=th)
    run = it.get_signature_runner("serving_default")
    run(image=img[None])
    ts = []
    end = time.perf_counter() + 5
    while time.perf_counter() < end:
        t = time.perf_counter(); out = run(image=img[None]); ts.append((time.perf_counter() - t) * 1e3)
    print(f"threads {th}: median {np.median(ts):.0f} ms  p95 {np.percentile(ts,95):.0f} ms  -> {1000/np.median(ts):.1f}/s", flush=True)
print({k: v.shape for k, v in out.items()})
