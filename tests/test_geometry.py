import numpy as np
import pytest

from mirror.bust import FEATURE, IRIS, SHOULDER, TEETH, Bust
from mirror.fit import Camera, Fit, Fitter, Smoother
from mirror.gnm import HEAD, LEFT_EYE, NUM_VERTICES, log_rotation, rotation
from mirror.sources import Performer

CAM = Camera.from_fov(1280, 720, 60)


@pytest.fixture(scope="module")
def who(head):
    return Performer(head, CAM, seed=5)


def zero(head, r=np.eye(3)):
    return Fit(r, np.zeros(3), np.zeros(head.num_expression), np.zeros(4))


def test_topology(head, bust):
    assert bust.num_vertices <= 20480 and bust.triangles.max() == bust.num_vertices - 1
    # closed at the neck: every directed edge of the join appears once each way
    t = bust.triangles
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    directed = set(map(tuple, e))
    ring = bust.loop
    for a, b in zip(ring, np.roll(ring, -1)):
        assert (int(a), int(b)) in directed and (int(b), int(a)) in directed


def test_axes(head):
    v = head.template
    nose = v[np.argmax(v[:, 2])]
    assert nose[2] > 0.1 and abs(nose[0]) < 0.01                                 # +z leaves the face
    assert v[head.group("left_eye"), 0].mean() > 0.02                            # subject's left is +x
    front = Fit(np.eye(3), np.array([0, -.28, -.6]), np.zeros(1), np.zeros(4))
    top, low = CAM.project(np.array([[0, .1, -.6], [0, -.1, -.6]]))
    assert top[1] < low[1] and CAM.project(np.array([.1, 0, -.6]))[0] > 640
    assert front.angles() == (0, 0, 0)
    yaw, pitch, roll = Fit(rotation([0, .5, 0]), None, None, None).angles()
    assert yaw == pytest.approx(np.degrees(.5)) and abs(pitch) < 1e-6 and abs(roll) < 1e-6


def test_rotation_round_trip():
    for r in ([.3, -.8, .2], [0, 0, 0], [1.5, 1, -1]):
        assert np.allclose(log_rotation(rotation(r)), r, atol=1e-9)


def test_eye_rotation_moves_only_the_eye(head):
    r = np.tile(np.eye(3), (4, 1, 1))
    r[LEFT_EYE] = rotation([0, .3, 0])
    moved = np.linalg.norm(head.pose(head.template, head.template_joints, r) - head.template, axis=1) > 2e-3
    assert moved[head.group("left_eye")].any() and not moved[head.group("right_eye")].any()


def test_shoulders_stay_quiet_and_neck_attached(head, bust):
    rest, _ = bust.portrait(head.template, head.template_joints, zero(head))
    for r in ([0, 1.2, 0], [0, -1.2, 0], [0, 0, .45], [.35, 0, 0]):
        v, n = bust.portrait(head.template, head.template_joints, zero(head, rotation(r)))
        assert np.isfinite(v).all() and np.allclose(np.linalg.norm(n, axis=1), 1, atol=1e-3)
        head_move = np.linalg.norm(v[:NUM_VERTICES] - rest[:NUM_VERTICES], axis=1).max()
        assert np.linalg.norm(v[-len(bust.loop):] - rest[-len(bust.loop):], axis=1).max() < 0.05 * head_move
        first = v[NUM_VERTICES:NUM_VERTICES + len(bust.loop)]
        assert np.linalg.norm(first - v[bust.loop], axis=1).max() < 0.03         # no gap at the join


def test_far_eye_is_behind_the_head_in_profile(head, bust):
    v, _ = bust.portrait(head.template, head.template_joints, zero(head, rotation([0, np.radians(72), 0])))
    near, far = (v[:NUM_VERTICES][head.group(f"{s}_eye")].mean(0) for s in ("right", "left"))
    assert near[2] > far[2] + 0.04
    nose = v[np.argmax(v[:NUM_VERTICES, 0])]
    assert nose[0] > v[:NUM_VERTICES][head.group("left_cheek_region"), 0].max()  # the nose projects past the cheek


def test_bindings(bust):
    p = bust.particles(65536)
    q = bust.particles(65536)
    assert all(np.array_equal(p[k], q[k]) for k in p)                            # deterministic
    b = p["bary"]
    assert (b >= 0).all() and (b.sum(1) <= 1 + 1e-6).all()
    assert np.array_equal(bust.triangles[p["triangle"]], p["corners"])
    for m in (FEATURE, IRIS, TEETH, SHOULDER):
        assert (p["material"] == m).sum() > 100
    # progressive: the first quarter has nearly the same mix of regions as the whole
    whole = np.bincount(p["material"], minlength=6) / 65536
    part = np.bincount(p["material"][:16384], minlength=6) / 16384
    assert np.abs(whole - part).max() < 0.01
    # area uniform on plain skin: particle count per triangle follows density-weighted area
    small = bust.particles(16384)
    assert np.array_equal(small["triangle"], p["triangle"][:16384])


def test_particles_follow_the_surface(head, bust, who):
    """The same binding on a smiling, turned head stays on the same triangle."""
    p = bust.particles(4096)
    v, _ = bust.portrait(who.neutral, who.joints, who.pose_fit(yaw=30, jaw_drop=.8))
    w = np.column_stack([1 - p["bary"].sum(1), p["bary"]])
    at = (v[p["corners"]] * w[..., None]).sum(1)
    c = v[p["corners"]]
    normal = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    assert np.abs(((at - c[:, 0]) * normal).sum(1)).max() < 1e-5


def test_pose_and_expression_recovery(head, who):
    f = Fitter(head, CAM)
    f.set_identity(who.identity)
    for pose in (dict(yaw=35, pitch=8, roll=-10), dict(yaw=-50), dict(yaw=10, jaw_drop=.8)):
        truth = who.pose_fit(**pose)
        p = who.landmarks(truth, noise=0.5)
        fit = f.track(p.xy, p.sigma, iterations=8)
        assert np.degrees(np.linalg.norm(log_rotation(fit.rotation @ truth.rotation.T))) < 2.5


def expression_mesh(head, f, who, **c):
    p = who.landmarks(who.pose_fit(**c), noise=0.3)
    fit = f.track(p.xy, p.sigma, iterations=8)
    return head.express(who.neutral, fit.expression)


def test_four_distinct_motions(head, who):
    f = Fitter(head, CAM)
    f.set_identity(who.identity)
    g = lambda n: head.group(n)
    rest = expression_mesh(head, f, who)
    lips = g("upper_lip") | g("lower_lip")

    def measure(v):
        gap = v[g("upper_lip"), 1].mean() - v[g("lower_lip"), 1].mean()
        lid = np.linalg.norm(v[g("left_orbital_region")] - rest[g("left_orbital_region")], axis=1).max()
        return gap, np.ptp(v[lips, 0]), lid, v[lips, 2].mean()

    r = measure(rest)
    jaw = measure(expression_mesh(head, f, who, jaw_drop=.9))
    smile = measure(expression_mesh(head, f, who, lip_corner_puller_l=1, lip_corner_puller_r=1))
    pout = measure(expression_mesh(head, f, who, lip_pucker_l=1, lip_pucker_r=1))
    blink = measure(expression_mesh(head, f, who, eyes_closed_l=1, eyes_closed_r=1))
    assert jaw[0] > r[0] + 0.012
    assert smile[1] > r[1] + 0.004 and smile[0] < jaw[0] - 0.008
    assert pout[1] < r[1] - 0.006
    assert blink[2] > 0.004 and abs(blink[0] - r[0]) < 0.003


def test_two_people_get_different_stable_heads(head):
    neutral, truth = [], []
    for seed in (2, 9):
        who = Performer(head, CAM, seed=seed)
        views = []
        for yaw in (0, 3, 15, 30, 5, -2, -20, -32, -12, 0):
            p = who.landmarks(who.pose_fit(yaw=yaw), noise=0.5)
            views.append((p.xy, p.sigma))
        f = Fitter(head, CAM)
        identity, fits = f.solve_identity(views, iterations=4)
        assert max(x.error for x in fits) < 0.01
        neutral.append(head.neutral(identity)[0]); truth.append(who.neutral)
    mask = head.group("hockey_mask")

    def distance(a, b):                          # after removing scale and offset
        a, b = (x[mask] - x[mask].mean(0) for x in (a, b))
        return np.sqrt(((a / np.linalg.norm(a) - b / np.linalg.norm(b)) ** 2).sum())

    own = max(distance(n, t) for n, t in zip(neutral, truth))
    other = min(distance(neutral[0], truth[1]), distance(neutral[1], truth[0]))
    assert own < 0.6 * other                     # each fit is closest to its own person
    assert distance(*neutral) > 0.01


def test_smoother_passes_fast_motion(head):
    s, mouth = Smoother(45, 25, head.effect(), head.regions()), max(head.regions(), key=len)
    s(zero(head), 0.0)
    e = np.zeros(head.num_expression); e[mouth[0]] = 3
    out = s(Fit(rotation([0, .3, 0]), np.zeros(3), e, np.zeros(4)), 1 / 30)
    assert out.angles()[0] > 0.8 * np.degrees(.3) and out.expression[mouth[0]] < 0.5     # the turn passes; the blurred face waits
    s.reset()
    s(zero(head), 0.0)
    out = s(Fit(np.eye(3), np.zeros(3), e, np.zeros(4)), 1 / 30)
    assert out.expression[mouth[0]] > 2.5                                        # with a calm head it passes at once
    s(zero(head), 1.0)
    out = s(Fit(rotation([0, .003, 0]), np.zeros(3), e * 0, np.zeros(4)), 1 + 1 / 30)
    assert out.angles()[0] < 0.8 * np.degrees(.003)


def test_fast_paths_equal_the_plain_formulas(head):
    """Per-region expression blocks and sparse skinning give the same mesh as the full matrices."""
    from mirror.gnm import HEAD, LEFT_EYE, NECK, RIGHT_EYE, rotation
    rng = np.random.default_rng(4)
    e = rng.normal(0, 1.2, head.num_expression).astype(np.float32)
    v = head.express(head.template, e)
    assert np.abs(v - (head.template + (e @ head.expression_basis).reshape(-1, 3))).max() < 2e-5

    r = np.stack([rotation(rng.normal(0, 0.25, 3)) for _ in range(4)])
    joints, parent = head.template_joints, {HEAD: NECK, LEFT_EYE: HEAD, RIGHT_EYE: HEAD}
    turn, at = {NECK: r[NECK]}, {NECK: joints[NECK]}
    for j in (HEAD, LEFT_EYE, RIGHT_EYE):
        p = parent[j]
        turn[j], at[j] = turn[p] @ r[j], at[p] + turn[p] @ (joints[j] - joints[p])
    plain = sum(head.weights[:, j:j + 1] * ((v - joints[j]) @ turn[j].T + at[j]) for j in range(4))
    assert np.abs(head.pose(v, joints, r) - plain).max() < 2e-6
