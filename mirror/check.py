"""Offline self-check: python -m mirror.check [--camera]. Uses no network."""
from __future__ import annotations

import argparse
import os
import shutil
import socket
import sys
import time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", action="store_true", help="also open the webcam for a moment")
    args = ap.parse_args()

    def refuse(*_a, **_k):
        raise RuntimeError("network access attempted during the offline check")

    socket.socket.connect = refuse
    failures = 0

    def step(name, run, required=True):
        nonlocal failures
        t = time.perf_counter()
        try:
            note = run()
            print(f"OK    {name}: {note}  ({time.perf_counter() - t:.1f} s)", flush=True)
        except Exception as exc:
            failures += required
            print(f"{'FAIL' if required else 'NOTE'}  {name}: {exc}", flush=True)

    def files():
        from .assets import load_lock, problem
        bad = [f"{a['file']} {problem(a)}" for a in load_lock() if problem(a)]
        if bad:
            raise RuntimeError("; ".join(bad) + " - run setup.cmd again")
        return f"{len(load_lock())} model files match their checksums"

    def model():
        from .bust import Bust
        from .gnm import Head
        check.bust = Bust(Head())
        return f"{check.bust.num_vertices} vertices, topology {check.bust.topology:08x}"

    def network():
        import numpy as np
        from .config import load
        from .vision import FaceFinder, Landmarker
        net = Landmarker(load()["tracker"]["threads"])
        frame = np.zeros((720, 1280, 3), np.uint8)
        t = time.perf_counter()
        for _ in range(5):
            net(frame, (640, 360, 500))
        ms = (time.perf_counter() - t) * 200
        return f"landmark network {ms:.0f} ms per frame, {len(FaceFinder()(frame))} faces in a black frame"

    def names():
        import numpy as np
        from .names import ExpressionNames
        n = ExpressionNames()
        return f"{len(n(np.zeros(383), np.zeros(4)))} named channels"

    def gpu():
        import moderngl
        from .config import load
        from .scene import Scene
        ctx = moderngl.create_standalone_context(require=330)
        cfg = load()["render"]
        scene = Scene(ctx, check.bust, cfg)
        for _ in range(3):
            scene.step(1.0, 0.016, -1, 9)
            scene.draw(1.0, -1)
        if scene.image().max() < 40:
            raise RuntimeError("the particle cloud rendered black")
        return f"{ctx.info['GL_RENDERER']}, shaders compiled, {cfg['width']}x{cfg['height']}"

    def camera():
        from .config import load
        from .sources import Webcam
        cam = Webcam(load()["camera"])
        try:
            frame = cam.next(8.0)
            if frame is None:
                raise RuntimeError(cam.error + " - plug in the USB webcam, or set [camera] device in config.toml")
            return cam.format
        finally:
            cam.close()

    def touchdesigner():
        base = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Derivative"
        found = [p.name for p in base.glob("TouchDesigner*")] if base.exists() else []
        if not found and not shutil.which("TouchDesigner"):
            raise RuntimeError("not installed; the built-in renderer is used")
        return ", ".join(found)

    class check:
        bust = None

    step("Model files", files)
    step("GNM head", model)
    step("Tracker", network)
    step("Expression names", names)
    step("GPU", gpu)
    step("TouchDesigner", touchdesigner, required=False)
    if args.camera:
        step("Webcam", camera)
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())
