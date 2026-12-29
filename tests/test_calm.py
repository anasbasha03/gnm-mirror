"""A person who sits still gives a hologram that is still; a person who moves is followed; closed teeth are seen as closed."""
import cv2
import numpy as np
import pytest

from mirror.eyes import CORNER, INNER, IRIS, LIDS, NARROW, PITCH_GAIN, Eyes
from mirror.expression import Expression
from mirror.fit import SWAY, Camera, Fit, Smoother, swaying
from mirror.gnm import log_rotation, rotation
from mirror.sources import Performer, openxr_coefficients
from mirror.teeth import LOWER, UPPER, Teeth

RATE = 1 / 18                                               # a webcam in a dim room
CAMERA = Camera.from_fov(1280, 720, 60)


def play(head, turns, grain, seed=0):
    """Yaw shown for a series of true yaws (radians) measured with this much grain."""
    rng, s, shown = np.random.default_rng(seed), Smoother(45, 25, head.effect(), head.regions()), []
    for i, a in enumerate(turns):
        r = rotation(np.array([0, a, 0]) + rng.normal(0, grain, 3))
        out = s(Fit(r, np.array([0, 0, -.6]) + rng.normal(0, grain / 10, 3), np.zeros(head.num_expression), np.zeros(4)), i * RATE)
        shown.append(log_rotation(out.rotation))
    return np.degrees(np.array(shown))


@pytest.mark.parametrize("grain", [0.002, 0.005, 0.010])
def test_a_still_head_does_not_shake(head, grain):
    shown = play(head, np.zeros(220), grain)[90:]
    step = np.linalg.norm(np.diff(shown, axis=0), axis=1)
    raw = np.degrees(grain) * np.sqrt(6)                    # typical change between two measured pictures
    assert np.percentile(step, 95) < 0.16 * raw and step.max() < 0.35 * raw


def test_a_turn_after_rest_is_followed_without_a_hop(head):
    turns = np.concatenate([np.zeros(110), np.linspace(0, 0.5, 18), np.full(40, 0.5)])
    shown = play(head, turns, 0.002)[:, 1]
    assert np.diff(shown).max() < 1.6 * np.degrees(0.5 / 17)              # never faster than the person by much
    assert np.degrees(0.5) - shown[127] < 3.5 and abs(shown[-1] - np.degrees(0.5)) < 1.0


def test_someone_who_keeps_moving_is_not_taken_for_restless(head):
    assert swaying(0.5) == 0.5 and swaying(3 * SWAY) == 0
    s = Smoother(45, 25, head.effect(), head.regions())
    for i in range(300):                                    # looks slowly from side to side, without a pause
        s(Fit(rotation([0, 0.2 * np.sin(i * RATE * 1.5), 0]), np.array([0, 0, -.6]), np.zeros(head.num_expression), np.zeros(4)), i * RATE)
    assert s.unrest.wander > 2 * SWAY and s.zone < 1.3


def test_the_mouth_rests_as_well(head):
    s, rng, r, effect = Smoother(45, 25, head.effect(), head.regions()), np.random.default_rng(2), max(head.regions(), key=len), head.effect()
    shown, wanted = [], np.zeros(head.num_expression)
    for i in range(260):
        if i == 200:
            wanted[r[0]] = 12 / effect[r[0]]                              # a smile: 12 mm on the skin
        e = wanted.copy()
        e[r] += rng.normal(0, 0.15, len(r)) / effect[r]
        shown.append(s(Fit(np.eye(3), np.array([0, 0, -.6]), e, np.zeros(4)), i * RATE).expression * effect)
    step = np.linalg.norm(np.diff(np.array(shown), axis=0)[:, r], axis=1)
    assert np.percentile(step[90:198], 95) < 0.35 * 0.15 * np.sqrt(2 * len(r))
    assert shown[204][r[0]] > 9.5                                         # there within four pictures


def mouth(lower, slit=0.0, apart=9.0):
    """A drawn mouth: lips, a row of teeth, a dark slit of so many millimetres, and what is below it. 4 pixels per millimetre."""
    img = np.full((300, 500, 3), (95, 110, 165), np.uint8)
    top, end = 150 - 2 * apart, 150 + 2 * apart
    middle = 150 + 0.4 * apart
    cv2.rectangle(img, (150, int(top)), (350, int(middle - 2 * slit)), (190, 205, 212), -1)
    cv2.rectangle(img, (150, int(middle + 2 * slit)), (350, int(end)), lower, -1)
    if slit:
        cv2.rectangle(img, (150, int(middle - 2 * slit)), (350, int(middle + 2 * slit)), (18, 16, 24), -1)
    for x in range(170, 350, 22):
        cv2.line(img, (x, int(top)), (x, int(end)), (150, 165, 175), 1)
    img = np.clip(cv2.GaussianBlur(img, (0, 0), 1.2) + np.random.default_rng(0).normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    p = np.zeros((478, 2), np.float32)
    p[263], p[33] = (426, 40), (74, 40)
    for ids, y in ((UPPER, top), (LOWER, end)):
        p[list(ids)] = np.stack([np.linspace(150, 350, len(ids)), np.full(len(ids), y)], 1)
    return img, p


def test_closed_teeth_are_seen_in_the_picture():
    tooth, tongue = (185, 200, 208), (70, 72, 150)
    assert Teeth.look(*mouth(tooth)) > 0.9
    assert Teeth.look(*mouth(tooth, slit=4.0, apart=12)) < 0.1                       # the rows are apart
    assert Teeth.look(*mouth(tongue)) < 0.1                                          # one row and the tongue below it
    assert Teeth.look(*mouth(tooth, apart=0.5)) == 0                                 # closed lips say nothing
    teeth = Teeth()
    for _ in range(8):
        teeth.measure(*mouth(tooth), RATE)
    assert teeth.together > 0.85


def test_rows_seen_together_are_drawn_together(bust, head):
    who = Performer(head, CAMERA, seed=3)
    v = head.express(who.neutral, who.expression(jaw_drop=0.34, lip_corner_puller_l=.8, lip_corner_puller_r=.8))
    gap = lambda x: float(x[bust._upper_edge, 1].mean() - x[bust._lower_edge, 1].mean())
    wrong, right = v.copy(), v.copy()
    bust.bite(wrong, who.neutral)
    bust.bite(right, who.neutral, 1.0)
    assert gap(wrong) > 0.001 and gap(right) < -0.0008


def test_the_strength_of_a_face_is_learned(head):
    rng, regions = np.random.default_rng(5), head.regions()
    learn, r, answer = Expression(regions, head.effect()), max(regions, key=len), np.zeros(head.num_expression)

    def strength():
        """Share of a new expression that is shown before the next precise answer."""
        want = np.zeros_like(answer)
        want[r] = rng.normal(0, 1.5, len(r))
        for k in range(12):                                 # until older corrections are worked in
            got = learn(1000, 0.6 * (want - answer), 500 + k * 0.1)
        return (got - answer)[r] @ (want - answer)[r] / ((want - answer)[r] @ (want - answer)[r])

    learn.adopt(0, answer, None)
    learn(0, answer, 0.0)
    assert abs(strength() - 0.6) < 0.01
    for i in range(1, 150):                                 # the mesh of this person shows only 60 % of what the mouth does
        new = np.zeros_like(answer)
        new[r] = rng.normal(0, 1.5, len(r))
        said = 0.6 * (new - answer)
        learn(i, said, i * 0.25)
        learn.adopt(i, new, said * 0)
        answer = new
    assert 0.8 < strength() < 1.05


def eye_mesh(eyes, fit, pitch, yaw, lid=0.010):
    """The few mesh points the eyes need, seen by the camera."""
    p = np.zeros((478, 2), np.float32)
    see = lambda x: CAMERA.project((fit.rotation @ x + fit.translation)[None])[0]
    for e, side in ((0, 1), (1, -1)):
        c, m = eyes.centres[e], eyes.centres[e] + eyes.middle[e]
        p[IRIS[e]] = see(c + rotation([0, yaw, 0]) @ rotation([pitch, 0, 0]) @ [0, 0, eyes.radius])
        p[CORNER[e]], p[INNER[e]] = see(m + [0.015 * side, 0, 0]), see(m - [0.015 * side, 0, 0])
        p[LIDS[e][0]], p[LIDS[e][1]] = see(m + [0, lid / 2, 0.004]), see(m - [0, lid / 2, -0.004])
    return p


@pytest.fixture(scope="module")
def close(head):
    return openxr_coefficients(head)


def test_gaze_is_read_between_the_corners_of_the_eye(head, close):
    eyes = Eyes(head, close)
    for turn in (0, 25, -25):
        fit = Fit(rotation([0.1, np.radians(turn), 0]), np.array([0.02, -0.3, -0.6]), np.zeros(head.num_expression), np.zeros(4))
        for pitch, yaw in ((0, 0), (0, 0.35), (0.2, -0.3)):
            got = eyes.reading(eye_mesh(eyes, fit, pitch, yaw), fit, CAMERA.focal) / (PITCH_GAIN, 1)
            assert np.degrees(np.abs(got - (pitch, yaw))).max() < 3, (turn, pitch, yaw)


def test_eyes_rest_although_the_fit_trembles(head, close):
    eyes, rng, who = Eyes(head, close), np.random.default_rng(3), Performer(head, CAMERA, seed=3)
    still = Fit(np.eye(3), np.array([0, -0.3, -0.6]), np.zeros(head.num_expression), np.zeros(4))
    for _ in range(20):
        eyes.learn(eye_mesh(eyes, still, 0, 0), still)
    eyes.finish()
    out = []
    for i in range(220):
        yaw = 0.35 if i >= 200 else 0.0
        gaze = np.tile([0, yaw], 2) + np.tile(rng.normal(0, 0.035, 2), 2)           # 2 degrees of grain in what the fitted head says
        fit = Fit(rotation(rng.normal(0, 0.006, 3)), still.translation, still.expression, gaze)
        eyes.measure(eye_mesh(eyes, still, 0, yaw) + rng.normal(0, 0.15, (478, 2)), fit, RATE, 1.0, CAMERA.focal)
        out.append(np.degrees(eyes.apply(fit, who.neutral, i * RATE).gaze[1]))
    assert np.percentile(np.abs(np.diff(out[90:198])), 95) < 0.35
    assert out[202] > 0.7 * np.degrees(0.35)                                        # a glance is there within three pictures


def test_a_scan_with_closed_eyes_does_not_make_the_lids_flutter(head, close):
    eyes = Eyes(head, close)
    fit = Fit(np.eye(3), np.array([0, -0.3, -0.6]), np.zeros(head.num_expression), np.zeros(4))
    for _ in range(20):
        eyes.learn(eye_mesh(eyes, fit, 0, 0, lid=0.0015), fit)
    eyes.finish()
    assert (eyes.wide >= NARROW).all()
    for _ in range(int(20 / RATE)):                         # later the person opens them
        eyes.measure(eye_mesh(eyes, fit, 0, 0, lid=0.010), fit, RATE, 1.0, CAMERA.focal)
    assert (eyes.wide > 0.07).all()
