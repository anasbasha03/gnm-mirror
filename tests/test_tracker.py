"""The tracker as a whole, on pictures nobody wishes for."""
import os
import time

import numpy as np
import pytest

from mirror import bridge, config
from mirror.session import State
from mirror.sources import Frame, Performer
from mirror.tracker import Tracker, Watch
from mirror.vision import Points


class Pictures:
    """Landmarks instead of pictures: `kind` chooses what the next one looks like."""
    format, error = "test", ""

    def __init__(self, head, camera):
        self.performer, self.kind, self.count = Performer(head, camera), "good", 0

    def next(self, timeout):
        self.count += 1
        p = self.performer.landmarks(self.performer.pose_fit(5))
        if self.kind == "poor":                                     # found, but smeared: a head can be placed, only badly
            p = Points(p.xy + np.random.default_rng(self.count).normal(0, 22, p.xy.shape).astype(np.float32), p.sigma)
        return Frame(self.count, time.perf_counter(), None, None if self.kind == "none" else p, 1)

    def phase(self, scanning, live):
        pass

    def close(self):
        pass


@pytest.fixture
def tracker(head):
    from mirror.fit import Camera
    c = config.load()
    pictures = Pictures(head, Camera.from_fov(1280, 720, 60))
    t = Tracker(c, demo=True, writer=bridge.Writer(f"gnm_test_tracker_{os.getpid()}"), source=pictures)
    yield t, pictures
    t.close()


def test_a_poor_first_picture_is_survived(tracker):
    t, pictures = tracker
    for kind in ("poor", "poor", "none", "poor", "good", "good"):
        pictures.kind = kind
        t.step()
    assert t.session.state == State.IDLE and t.fit is not None and t.fit.error < 0.03


def test_one_failing_picture_does_not_end_the_visit(tracker, monkeypatch, capsys):
    t, _ = tracker
    watch, session, real = Watch(t), t.session, t.measure
    watch.step()
    monkeypatch.setattr(t, "measure", lambda frame: 1 / 0)
    for _ in range(3):
        watch.step()
    monkeypatch.setattr(t, "measure", real)
    watch.step()
    assert t.session is session and t.fit is not None and capsys.readouterr().out.count("ZeroDivisionError") == 1
    monkeypatch.setattr(t, "measure", lambda frame: 1 / 0)
    with pytest.raises(ZeroDivisionError):                          # something is really broken: let the process be restarted
        for _ in range(200):
            watch.step()
