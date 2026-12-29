"""Drives the real application (synthetic performer) through interruptions and checks that it recovers.

    python tools/recovery_test.py        about 60 s; opens the operator window and briefly goes fullscreen
"""
import os
import sys
import types
from pathlib import Path

import glfw
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("GNM_MIRROR_LOOK", str(Path(__file__).resolve().parent.parent / "build" / "look_test.json"))      # never the look somebody chose
from mirror import app, bridge


class Recovery(app.App):
    """Each step waits for a state, acts once, and notes what it saw."""

    def __init__(self, args):
        super().__init__(args)
        self.at, self.notes, self.passed, self.darkest = bridge.now(), [], [], 255
        self.steps = iter(self.script())
        self.wait = next(self.steps)

    def note(self, ok: bool, text: str) -> None:
        self.passed.append(bool(ok))
        print(("PASS  " if ok else "FAIL  ") + text, flush=True)

    def key(self, name: str) -> None:
        self.pressed.clear()
        self.on_key(None, getattr(glfw, "KEY_" + name), 0, glfw.PRESS, 0)

    def state(self) -> str:
        return self.follow.states[-1][1] if self.follow.states else ""

    def script(self):
        """Yields (condition, longest wait in seconds)."""
        s = lambda name, held=0.0: (lambda: self.state() == name and bridge.now() - self.follow.states[-1][0] >= held)
        yield s("IDLE", 0.5), 20
        self.key("SPACE")
        yield s("FORM", 0.5), 15
        session = self.follow._session
        self.key("SPACE")
        yield s("CALIBRATE", 0.1), 1
        self.note(self.follow.positions is not None and self.follow.release >= 0, "rescan while forming: dust is released from the displayed head")
        yield s("CALIBRATE", 1.6), 3
        self.note(self.follow.positions is None, "rescan while forming: the old geometry is gone after the dissolve")
        yield s("LIVE", 1.0), 15
        self.note(self.follow._session > session, "rescan while forming: a new session reaches LIVE")
        first = self.follow.positions.copy()
        age = self.ages[-1][1]
        self.tracker.process.kill()
        killed = bridge.now()
        yield (lambda: self.state() not in ("LIVE", "LOST")), 6
        self.note(True, f"tracker killed: noticed after {bridge.now() - killed:.1f} s, output still running")
        yield s("IDLE", 0.3), 25
        self.note(self.tracker.restarts == 1 and self.follow.positions is None, f"tracker restarted by itself, idle again after {bridge.now() - killed:.1f} s, no stale head")
        self.key("SPACE")
        yield s("LIVE", 2.0), 20
        self.note(True, "scan after the restart reaches LIVE")
        self.note(self.ages[-1][1] < age + 60, f"frame age did not grow: {age:.0f} ms before, {self.ages[-1][1]:.0f} ms after")
        self.note(np.abs(self.follow.positions - first).max() < 0.5, "geometry is finite and in range")
        mirror = int(self.reader.control["mirror"][0])
        for name in "VMGDF":
            self.key(name)
        yield (lambda: True), 1
        self.note(self.big_camera and self.mesh_view and self.fullscreen_clean and int(self.reader.control["mirror"][0]) != mirror
                  and int(self.reader.control["diagnostics"][0]) == 1, "V, M, G, D and F switch their modes")
        mark = bridge.now()
        yield (lambda: bridge.now() - mark > 1.5), 3
        self.key("ESCAPE")
        for name in "VMGD":
            self.key(name)
        self.note(not self.fullscreen_clean and not self.big_camera and not self.mesh_view, "Esc leaves fullscreen; the keys switch back")
        before = int(self.reader.control["start"][0])
        self.key("SPACE")
        self.on_key(None, glfw.KEY_SPACE, 0, glfw.PRESS, 0)
        self.note(int(self.reader.control["start"][0]) == before + 1, "a doubled key press counts once")
        yield s("CALIBRATE", 1.0), 3
        self.key("R")
        yield s("IDLE", 1.5), 3
        self.note(self.follow.positions is None, "R in the middle of a scan returns to idle with nothing kept")
        self.key("Q")

    def present(self) -> None:
        super().present()
        if len(self.frame_times) % 30 == 5:                       # the picture must never go black
            self.darkest = min(self.darkest, int(self.scene.image().max()))
        condition, longest = self.wait
        t = bridge.now()
        if condition() or t - self.at > longest:
            if t - self.at > longest:
                self.note(False, f"timed out in state {self.state()} after {longest} s; states {self.follow.states[-6:]}")
                self.quit = True
                return
            self.at = t
            self.wait = next(self.steps, (lambda: False, 5))


if __name__ == "__main__":
    a = Recovery(types.SimpleNamespace(demo=True, auto=False, windowed=True, seconds=120, press=None, report=None, no_tracker=False))
    try:
        a.run()
    finally:
        process = a.tracker.process
        gaps = np.diff(np.array(a.frame_times)) * 1000
        a.close()
    a.note(process.poll() == 0, f"quit: the tracker closed by itself (exit code {process.poll()})")
    a.note(a.darkest > 40, f"no blank frame (dimmest sampled peak {a.darkest}/255)")
    print(f"longest gap between frames {gaps.max():.0f} ms, p99 {np.percentile(gaps, 99):.0f} ms")
    sys.exit(0 if all(a.passed) else 1)
