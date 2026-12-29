"""Hologram box: scanning without a key press, picture shapes, guidance."""
import moderngl
import numpy as np
import pytest

from mirror import box, bridge
from mirror.session import HINTS, TEXT, Observation, Session, State


def feed(s, t, seconds, **k):
    for _ in range(int(seconds * 30)):
        t += 1 / 30
        s.observe(Observation(t, **k))
        s.tick(t)
    return t


def test_a_visitor_is_scanned_without_a_key_and_a_passer_by_is_not():
    s = Session(unattended=1.2)
    s.camera_ready(0)
    t = feed(s, 0, 5, ok=False)
    t = feed(s, t, 3, ok=True, yaw=40)                       # walks past, looking elsewhere
    t = feed(s, t, 0.8, ok=True, yaw=2)                      # a glance
    t = feed(s, t, 1, ok=False)
    assert s.state == State.IDLE
    t = feed(s, t, 1.5, ok=True, yaw=2)
    assert s.state == State.CALIBRATE
    t = feed(s, t, 4.5, ok=False)                            # leaves in the middle of the scan
    assert s.state == State.IDLE
    t = feed(s, t, 1.5, ok=True, yaw=0)
    assert s.state == State.CALIBRATE
    feed(s, t, 41, ok=True, yaw=0)                           # never turns the head: begins again instead of hanging
    assert t < s.since


def test_with_an_operator_nothing_starts_by_itself():
    s = Session()
    s.camera_ready(0)
    feed(s, 0, 10, ok=True)
    assert s.state == State.IDLE


def test_every_hint_has_words_and_crosses_the_bridge():
    assert all(set(box.WORDS[k]) <= set(TEXT[k]) and tuple(TEXT[k]) == HINTS for k in TEXT)
    w, r = bridge.Writer("gnm_box_test"), bridge.Reader(1, "gnm_box_test")
    try:
        w.status(1, 0, 3, 0.0, HINTS.index("close") + 1)
        assert HINTS[r.status().hint - 1] == "close"
    finally:
        r.close(); w.close()


def test_shapes():
    assert box.screen_shape(1920, 1080, 90) == (1080, 1920)
    assert box.picture_size((2160, 3840), 1) == (1080, 1920) and box.picture_size((1080, 1920), 0.6) == (648, 1152)


@pytest.mark.parametrize("size", [(540, 960), (960, 540)])
def test_the_picture_touches_no_edge_and_the_guide_shows(bust, size):
    from mirror import config
    from mirror.scene import Scene
    ctx = moderngl.create_standalone_context(require=330)
    scene, cfg = box.best_scene(ctx, bust, config.load()["render"], size, Scene, levels=((1.0, 60000),))
    v = np.concatenate([bust.head.template, bust.shoulders(bust.head.template, bust.head.template)]).astype(np.float32)
    guide = box.Guide(ctx, scene.size, "en")
    for gather, release in ((3.0, -1.0), (-1.0, 5.0)):        # a head, then the loose cloud
        if gather > 0:
            scene.set_mesh(v, bust.normals(v), True)
        for i in range(4):
            scene.step(5 + i / 30, 1 / 30, gather, release)
        scene.draw(5, gather, release=release)
        p = scene.image()
        assert max(p[0].max(), p[-1].max(), p[:, 0].max(), p[:, -1].max()) == 0 and p.max() > 60
    before = scene.image().astype(int).copy()
    status = bridge.Status(True, int(State.IDLE), 0, 0, 0.0, HINTS.index("none") + 1)
    for i in range(40):
        guide.draw(scene.out_fbo, 100 + i / 30, status, status.hint)
    change = np.abs(scene.image().astype(int) - before).max(2)
    rows = np.flatnonzero(change.max(1) > 60) / scene.size[1]
    assert rows.min() > 0.78 and rows.max() < 0.97
    scene.release()
