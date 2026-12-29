"""A tracker that hangs in the webcam driver must never take the window down with it."""
import subprocess

from mirror import app


class Stuck:
    """Ignores being killed for a while, as a process inside a driver call does."""
    def __init__(self): self.kills, self.code = 0, None
    def poll(self): return self.code
    def kill(self):
        self.kills += 1
        if self.kills > 1:
            raise PermissionError("already ending")
    def wait(self, timeout): raise subprocess.TimeoutExpired("tracker", timeout)


def test_a_stuck_tracker_is_replaced_without_a_crash(monkeypatch):
    clock, started = [100.0], []
    monkeypatch.setattr(app, "now", lambda: clock[0])
    monkeypatch.setattr(app.TrackerProcess, "start", lambda self: (started.append(clock[0]), setattr(self, "started", clock[0])))
    t = app.TrackerProcess([])
    t.process = stuck = Stuck()
    for _ in range(60):                                     # a minute without a heartbeat
        clock[0] += 1
        t.supervise(False)
    assert stuck.kills == 2 and len(started) == 1           # asked twice, no second tracker beside the stuck one
    stuck.code = 1                                          # the driver lets go at last
    clock[0] += 3
    t.supervise(False)
    assert len(started) == 2
    t.stop()                                                # quitting with a stuck tracker does not raise either


def test_picture_rate_leaves_time_for_tracking():
    assert app.picture_rate(0, 8) == 30 and app.picture_rate(0, 12) == 60
    assert app.picture_rate(30, 16) == 30 and app.picture_rate(60, 4) == 60      # a number in config.toml always wins


def test_falls_back_to_thirty_only_when_the_computer_is_too_busy():
    a = object.__new__(app.App)
    steady = [i / 60 for i in range(60)]
    late = [i / 60 + (i % 2) * 0.012 for i in range(60)]
    a.automatic, a.cap, a.busy, a.frame_times = True, 1 / 60, 0, [0.0]
    for k in range(8):
        a.ease(10 + k / 2, steady, [])
    assert a.cap == 1 / 60
    for k in range(3):
        a.ease(20 + k / 2, late, [])
    assert a.cap == 1 / 60                                  # a hiccup
    a.ease(22, late, [])
    assert a.cap == 1 / 30
    a.automatic, a.cap, a.busy = False, 1 / 60, 0
    for k in range(9):
        a.ease(30 + k / 2, late, [])
    assert a.cap == 1 / 60                                  # chosen by hand
