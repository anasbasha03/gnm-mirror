"""Runs the application and saves its operator window at given moments. Synthetic input only.

The application itself has no code that writes images. This development tool refuses to run on a
real webcam: it accepts --demo, or --no-tracker beside tools/pixel_test.py.

    python tools/app_shots.py --demo --auto --windowed --seconds 20 --shot 6:build/scan.png --shot 14:build/live.png
"""
import argparse
import os
import sys
from pathlib import Path

import glfw
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("GNM_MIRROR_LOOK", str(Path(__file__).resolve().parent.parent / "build" / "look_test.json"))      # never the look somebody chose
from mirror import app, bridge


class ShotApp(app.App):
    shots: list = []
    first = None

    def present(self) -> None:
        super().present()
        t = bridge.now()
        self.first = self.first or t
        while self.shots and t - self.first >= self.shots[0][0]:
            w, h = glfw.get_framebuffer_size(self.operator.window)
            if not w or not h:                              # minimised: nothing to save
                return
            pixels = np.frombuffer(self.operator.ctx.screen.read(components=3, alignment=1), "u1")
            Image.fromarray(pixels.reshape(h, w, 3)[::-1]).save(self.shots.pop(0)[1])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--shot", action="append", default=[])
    mine, rest = ap.parse_known_args()
    if "--demo" not in rest and "--no-tracker" not in rest:
        sys.exit("synthetic input only: add --demo, or --no-tracker while tools/pixel_test.py is running")
    ShotApp.shots = sorted((float(t), path) for t, path in (s.split(":", 1) for s in mine.shot))
    app.App = ShotApp
    sys.argv[1:] = rest
    sys.exit(app.main())
