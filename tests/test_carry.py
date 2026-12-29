"""Pinned face points: the landmarks must stay on the face however far it turns between two precise answers."""
import numpy as np
import pytest

from mirror.carry import Carry
from mirror.fit import Camera, Fit, Fitter, face_size
from mirror.gnm import LEFT_EYE, RIGHT_EYE, log_rotation, rotation

CAMERA = Camera.from_fov(1280, 720, 60)


@pytest.fixture(scope="module")
def stage(head):
    fitter = Fitter(head, CAMERA)
    around = np.min([np.linalg.norm(head.template[head.landmarks.vertices] - head.template_joints[j], axis=1) for j in (LEFT_EYE, RIGHT_EYE)], axis=0)
    # A stand-in for the fast face mesh: 478 other points of the same surface.
    skin = np.flatnonzero(head.group("hockey_mask") & (head.template[:, 2] > 0.03))
    spots = np.random.default_rng(0).choice(skin, 478, replace=False)

    def see(yaw=0.0, x=0.0, expression=None):
        r = rotation([0, np.radians(yaw), 0])
        e = np.zeros(head.num_expression, np.float32) if expression is None else expression
        fit = Fit(r, np.array([x, -0.05, -0.62]) - r @ head.template_joints[1], e, np.zeros(4))
        v = head.express(head.template, e)
        return fitter.landmarks(fit)[0].astype(np.float32), CAMERA.project(v[spots] @ r.T + fit.translation).astype(np.float32), fit

    lids = np.flatnonzero(fitter.face & (around < 0.0165))
    return fitter, see, lambda: Carry(fitter, lids, (np.flatnonzero(fitter.eye_l), np.flatnonzero(fitter.eye_r)))


def test_points_stay_on_the_face_through_a_quick_turn(stage):
    fitter, see, build = stage
    carry, sigma = build(), np.full(729, 1.5, np.float32)
    assert carry(see()[1]) is None                                  # nothing pinned yet
    for yaw in (0, 30, -30):                                        # as in a scan
        points, mesh, fit = see(yaw)
        assert carry.pin(fitter, points, sigma, mesh, None)
    assert carry.pin(fitter, *[see()[0], sigma, see()[1]], None)
    for yaw, x in ((25, 0.0), (-32, 0.10), (0, -0.20)):             # each in a single step, without pictures in between
        points, mesh, fit = see(yaw, x)
        got = carry(mesh)
        off = np.linalg.norm(got - points, axis=1)[fitter.face] / face_size(points)
        assert np.median(off) < 0.012 and np.percentile(off, 90) < 0.04
        assert np.degrees(np.linalg.norm(log_rotation(carry.pose[0] @ fit.rotation.T))) < 3


def test_expression_is_carried_as_well(stage, head):
    fitter, see, build = stage
    carry, sigma = build(), np.full(729, 1.5, np.float32)
    points, mesh, _ = see()
    carry.pin(fitter, points, sigma, mesh, None)
    e = np.zeros(head.num_expression, np.float32)
    e[head.regions()[2][0]] = 1.5
    moved, mesh, _ = see(5, 0.01, e)
    calm = see(5, 0.01)[0]
    mouth = np.argsort(-np.linalg.norm(moved - calm, axis=1))[:40]
    got = carry(mesh)
    assert np.linalg.norm(got - moved, axis=1)[mouth].mean() < 0.45 * np.linalg.norm(calm - moved, axis=1)[mouth].mean()


def test_a_mesh_that_is_not_on_the_face_is_refused(stage):
    fitter, see, build = stage
    carry, sigma = build(), np.full(729, 1.5, np.float32)
    points, mesh, _ = see()
    carry.pin(fitter, points, sigma, mesh, None)
    assert carry(np.random.default_rng(1).uniform(200, 500, (478, 2)).astype(np.float32)) is None
    assert carry(mesh) is not None                                  # and the next good picture works again
