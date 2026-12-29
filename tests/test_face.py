"""Closed teeth, eyelids and gaze, camera angle, and the skin relief."""
import os

import numpy as np
import pytest

from mirror import bridge
from mirror.bust import OVERBITE
from mirror.eyes import IRIS, LIDS, Eyes
from mirror.fit import Camera, Fit, Fitter, face_size
from mirror.likeness import Likeness, View
from mirror.relief import EMPTY, decode
from mirror.sources import Performer, openxr_coefficients


@pytest.fixture(scope="module")
def who(head):
    p = Performer(head, Camera.from_fov(1280, 720, 60), seed=3)
    return p


@pytest.fixture(scope="module")
def close(head):
    return openxr_coefficients(head)


def slit(bust, v):
    """Height of the dark line between the front teeth; negative = the upper ones cover the lower ones."""
    return float(v[bust._upper_edge, 1].mean() - v[bust._lower_edge, 1].mean())


def test_clenched_teeth_have_no_gap(bust, head, who):
    for jaw in (0.0, 0.08, 0.16):                          # what a fit makes of clenched teeth: up to 3 mm open
        v = head.express(who.neutral, who.expression(jaw_drop=jaw, lip_corner_puller_l=.8, lip_corner_puller_r=.8))
        bust.bite(v, who.neutral)
        assert slit(bust, v) < -0.0008, jaw
    assert OVERBITE > 0.0008


def test_open_mouth_stays_open(bust, head, who):
    v = head.express(who.neutral, who.expression(jaw_drop=0.8))
    before = slit(bust, v)
    bust.bite(v, who.neutral)
    assert before > 0.010 and abs(slit(bust, v) - before) < 0.0005


def test_neighbouring_teeth_touch(bust, head):
    v = head.template.copy()
    v[bust._wide] += bust._widening
    front = [i for i in bust._wide if head.group("upper_teeth_and_gums")[i] and abs(head.template[i, 0]) < 0.02]
    x = np.sort(v[front, 0])
    assert np.diff(x).max() < 0.004 and np.abs(bust._widening).max() < 0.0015


def fake_mesh(left=1.0, right=1.0):
    p = np.zeros((478, 2), np.float32)
    p[263], p[33] = (100, 0), (-100, 0)
    for (a, b), x, o in zip(LIDS, (60, -60), (left, right)):
        p[a], p[b] = (x, -10 * o), (x, 10 * o)
    return p


def straight(head, **k):
    return Fit(np.eye(3), np.array([0, 0, -0.6]), np.zeros(head.num_expression), np.zeros(4), **k)


def test_blink_wink_and_open(head, close, who):
    e, f = Eyes(head, close), straight(head)
    lid = lambda fit, i: float((who.neutral[e.rows[i][0], 1].mean() - who.neutral[e.rows[i][1], 1].mean()) + e.gain[i] @ fit.expression)
    for _ in range(20):
        e.learn(fake_mesh(), f)
    e.finish()
    wide = lid(f, 0)
    e.measure(fake_mesh(), f, 1 / 30)
    assert np.allclose(e.apply(f, who.neutral, 1.0).expression, 0)           # open eyes are left alone
    e.measure(fake_mesh(0.2, 0.2), f, 1 / 30)
    shut = e.apply(f, who.neutral, 1.03)
    assert lid(shut, 0) < 0.12 * wide and lid(shut, 1) < 0.12 * wide         # the very same picture, no delay
    e.measure(fake_mesh(0.2, 1.0), f, 1 / 30)
    wink = e.apply(f, who.neutral, 1.06)
    assert lid(wink, 0) < 0.12 * wide and lid(wink, 1) > 0.8 * wide


def test_gaze_holds_through_a_blink(head, close, who):
    e, f = Eyes(head, close), straight(head)
    for _ in range(10):
        e.learn(fake_mesh(), f)
    e.finish()
    look = lambda a: Fit(f.rotation, f.translation, f.expression, np.array([0, a, 0, a], float))
    t = 1.0
    for _ in range(20):
        t += 1 / 30
        e.measure(fake_mesh(), f, 1 / 30)
        out = e.apply(look(0.3), who.neutral, t)
    assert np.allclose(out.gaze, look(0.3).gaze, atol=0.01)
    for _ in range(4):                                      # iris covered: whatever is measured now is meaningless
        t += 1 / 30
        e.measure(fake_mesh(0.2, 0.2), f, 1 / 30)
        out = e.apply(look(-0.5), who.neutral, t)
    assert np.allclose(out.gaze, look(0.3).gaze, atol=0.02)
    t += 1 / 30
    e.measure(fake_mesh(), f, 1 / 30)
    assert e.apply(look(-0.3), who.neutral, t).gaze[1] < -0.15                # a quick glance is not smoothed away


def test_scan_measures_the_camera_angle(head):
    true = Camera.from_fov(1280, 720, 78)
    p, rng, lm = Performer(head, true, seed=8), np.random.default_rng(1), head.landmarks.vertices
    views = []
    for yaw in (-22, -20, -1, 0, 1, 20, 22):
        f = p.pose_fit(yaw, rng.normal(0, 3))
        xy = true.project(head.express(p.neutral, f.expression)[lm] @ f.rotation.T + f.translation)
        s = face_size(xy)
        views.append(((xy + rng.normal(0, 0.003 * s, xy.shape)).astype(np.float32), np.full(len(lm), 0.006 * s, np.float32)))
    fitter = Fitter(head, Camera.from_fov(1280, 720, 60))
    fitter.solve_identity(views, 6)
    assert abs(np.degrees(2 * np.arctan(640 / fitter.camera.focal)) - 78) < 8
    assert fitter.nominal.focal == Camera.from_fov(1280, 720, 60).focal       # the next person starts fresh


def test_relief_finds_marks_and_ignores_room_light(head, bust, who):
    like, cam = Likeness(bust, 40000, 1000), Camera.from_fov(1280, 720, 60)
    fit = who.pose_fit()
    shape = head.express(who.neutral, fit.expression) @ fit.rotation.T + fit.translation
    xy = cam.project(shape)
    brow = xy[np.argmin(np.linalg.norm(head.template - [0.03, 0.318, 0.12], axis=1))]
    gray = np.full((720, 1280), 150, np.float32) * np.linspace(0.6, 1.2, 1280)[None]            # light from one side
    yy, xx = np.mgrid[:720, :1280]
    gray[(np.abs(xx - brow[0]) < 22) & (np.abs(yy - brow[1]) < 6)] *= 0.25                       # a dark brow
    out = like(who.neutral, [View(gray.astype(np.uint8), 0, 0, fit, cam)])
    assert out.dtype == np.uint8 and len(out) == 40000
    stops = decode(out)
    p = cam.project(like.blend(shape))
    value = stops[like.at] - 4
    inside = (np.abs(p[:, 0] - brow[0]) < 16) & (np.abs(p[:, 1] - brow[1]) < 4) & (like.blend(head.template)[:, 2] > 0.08)
    left, right = (((p[:, 0] - xy[:, 0].mean()) * s > 40) & (np.abs(p[:, 0] - xy[:, 0].mean()) < 90) & ~inside for s in (-1, 1))
    assert np.median(value[inside]) < -0.9
    assert abs(np.median(value[left]) - np.median(value[right])) < 0.35
    assert (stops[out == EMPTY] == 0).all()


def test_relief_crosses_the_bridge_and_is_erased(request):
    name = f"{bridge.NAME}_relief_{os.getpid()}"
    w, r = bridge.Writer(name), bridge.Reader(1, name)
    try:
        w.status(3, 0, 5, 0)
        data = np.arange(5000, dtype=np.uint8)
        w.relief(data, 5, 1.0)
        assert np.array_equal(r.relief(), data) and r.relief() is None
        w.relief(data, 4, 1.0)                             # belongs to somebody else
        assert r.relief() is None
        w.erase_relief()
        assert all(not d.any() for _, d in w._reliefs) and r.relief() is None
    finally:
        r.close(); w.close()


def test_iris_points_are_distinct():
    assert len({*IRIS, *LIDS[0], *LIDS[1]}) == 6


def test_a_still_head_holds_still_and_a_moving_one_is_followed(head):
    from mirror.fit import Smoother
    from mirror.gnm import rotation
    rng, s = np.random.default_rng(2), Smoother(45, 25, head.effect(), head.regions())
    base, angles, spots = straight(head), [], []
    for i in range(150):                                    # the grain measured in a dim room: 0.2 degrees and 1 mm in all, 17 pictures a second
        f = Fit(rotation(rng.normal(0, 0.0035, 3)), base.translation + rng.normal(0, 0.0007, 3), rng.normal(0, 0.085, head.num_expression) / head.effect(), np.zeros(4))
        out = s(f, i / 17)
        angles.append(out.angles()[:2]); spots.append(out.expression * head.effect())
    assert np.ptp(angles[20:], axis=0).max() < 0.25 and np.ptp(spots[20:], axis=0).max() < 0.15
    smile = np.zeros(head.num_expression); smile[head.regions()[0]] = 1.2
    for i in range(150, 162):          # the head first, the smile once the head has slowed down
        out = s(Fit(rotation([0, 0.25, 0]), base.translation, smile, np.zeros(4)), i / 17)
    assert out.angles()[0] > 0.93 * np.degrees(0.25) and out.expression[head.regions()[0]].min() > 1.0


def test_hair_and_shaded_eye_sockets_stay_out_of_the_relief(head, bust, who):
    from mirror.gnm import LEFT_EYE
    like, cam = Likeness(bust, 40000, 1000), Camera.from_fov(1280, 720, 60)
    fit = who.pose_fit()
    xy = cam.project(head.express(who.neutral, fit.expression) @ fit.rotation.T + fit.translation)
    rest = head.template
    at = lambda x, y: xy[np.argmin(np.linalg.norm(rest - [x, y, 0.12], axis=1))]
    gray = np.full((720, 1280), 150, np.float32)
    yy, xx = np.mgrid[:720, :1280]
    gray[yy < at(0, 0.350)[1]] = 12                         # black hair down to a hard line on the forehead
    eye = head.template_joints[LEFT_EYE]
    c = at(eye[0], eye[1])
    gray[np.hypot(xx - c[0], yy - c[1]) < 32] *= 0.2         # a socket in deep shadow
    out = decode(like(who.neutral, [View(gray.astype(np.uint8), 0, 0, fit, cam)]))[like.at] - 4
    p = like.blend(rest)
    assert np.abs(out[(p[:, 1] > 0.345) & (p[:, 2] > 0.02)]).max() < 0.1
    socket = (np.hypot(p[:, 0] - eye[0], p[:, 1] - eye[1]) < 0.014) & (p[:, 2] > 0.08)
    assert np.median(out[socket]) > -0.6 and out.min() > -1.35


def test_every_tooth_has_a_middle_a_side_and_an_edge(bust, head):
    side, up, upper = bust._side_of_tooth, bust._up_tooth, head.group("upper_teeth_and_gums")
    whole = side > 0
    assert side[whole].max() <= 1 and up[whole & upper].max() <= 1 and up[whole & ~upper].min() >= 2
