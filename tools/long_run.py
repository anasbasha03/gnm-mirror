"""Ten-minute run of the application beside tools/pixel_test.py: one line per minute.

    python tools/pixel_test.py --seconds 620        (first window)
    python tools/long_run.py 600                    (second window)
"""
import os
import sys
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("GNM_MIRROR_LOOK", str(Path(__file__).resolve().parent.parent / "build" / "look_test.json"))      # never the look somebody chose
from meminfo import private_mb
from mirror import app, bridge


class LongRun(app.App):
    mark = None

    def stats(self, t: float) -> None:
        super().stats(t)
        self.mark = self.mark or t
        if t - self.mark >= 60:
            gaps = np.diff([a for a in self.frame_times if a > self.mark]) * 1000
            ages = [a for s, a in self.ages if s > self.mark]
            pct = lambda x: "{:5.0f} {:5.0f}".format(*np.percentile(x, [50, 95])) if len(x) else "    -     -"
            print(f"minute {int((t - self.follow.states[0][0]) / 60):2d}  shown {1000 / gaps.mean():5.1f}/s  missed refreshes {100 * (gaps > 42).mean():4.1f}%  "
                  f"age p50 p95 {pct(ages)} ms  memory {private_mb():5.0f} MB  {self.follow.states[-1][1]}", flush=True)
            self.mark = t


if __name__ == "__main__":
    a = LongRun(types.SimpleNamespace(demo=False, auto=False, windowed=True, seconds=float(sys.argv[1]), press=None, report=None, no_tracker=True))
    try:
        a.run()
    finally:
        a.close()
