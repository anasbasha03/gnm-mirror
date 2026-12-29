"""What the renderers are told to show, through a real bridge with an artificial clock."""
import numpy as np
import pytest

from mirror import bridge, follow
from mirror.session import State

NAME = bridge.NAME + "_follow_test"


@pytest.fixture
def link(bust):
    w, f = bridge.Writer(NAME), follow.Follower(bust.topology, NAME)
    n = bust.num_vertices

    def show(state, session, t, x=None, at=None):
        w.status(state, 10, session, bridge.now())
        if x is not None:
            w.mesh(np.full((n, 3), x, np.float32), np.tile(np.float32([0, 0, 1]), (n, 1)), session, t, bust.topology)
        return f.update(at or t)

    yield show, f
    f.close()
    w.close()


def test_gather_motion_and_release(link):
    show, f = link
    show(State.IDLE, 0, 0.0)
    assert f.positions is None and f.gather < 0
    show(State.FORM, 1, 1.0, 0.10)
    assert f.gather == 0 and f.fresh and np.allclose(f.positions, 0.10)
    f.fresh = False
    shown = []
    for i in range(90):                                              # 15 heads and 30 pictures per second, moving 0.1 per second
        t = 1.0 + (i + 1) / 30
        show(State.LIVE, 1, t, 0.10 + (t - 1.0) * 0.1 if i % 2 else None)
        shown.append(f.positions[0, 0])
    steps = np.diff(shown[30:])
    assert np.allclose(steps, 0.1 / 30, atol=0.0004)                 # as even as the movement itself, although every other picture has no new head
    late = (0.10 + 3.0 * 0.1 - shown[-1]) / 0.1
    assert 0.03 < late < follow.LATEST + 0.04 and not f.fresh
    for i in range(12):
        show(State.LIVE, 1, 4.0 + (i + 1) / 30)
    assert np.allclose(f.positions, 0.40, atol=1e-4)                 # arrives, and never goes past it
    show(State.CALIBRATE, 2, 5.0)
    assert f.gather < 0 and f.release == 0 and f.positions is not None and not f.soft
    show(State.CALIBRATE, 2, 5.0 + follow.CLEAR_AFTER + 0.1)
    assert f.positions is None and f.captured is None                # nothing of the last person is left


def test_lost_softens_and_returns(link):
    show, f = link
    show(State.LIVE, 1, 1.0, 0.1)
    f.fresh = False                                                  # the renderer has taken it
    show(State.LOST, 1, 2.0)
    assert f.soft and f.release == 0
    show(State.LOST, 1, 2.0 + follow.CLEAR_AFTER + 0.3)
    assert f.positions is not None                                   # the same person may still come back
    show(State.FORM, 1, 3.6, 0.2)
    assert f.gather == 0 and not f.fresh


def test_mesh_of_an_older_session_is_not_formed(link):
    show, f = link
    show(State.LIVE, 1, 1.0, 0.1)
    show(State.FORM, 2, 1.1)                                         # state is ahead of the geometry
    assert f.gather < 0
    show(State.FORM, 2, 1.2, 0.3)
    assert f.gather == 0 and f.fresh and np.allclose(f.positions, 0.3)


def test_one_wrong_head_is_no_jolt(link):
    show, f = link
    show(State.LIVE, 1, 1.0, 0.0)
    shown = []
    for i in range(60):
        t = 1.0 + (i + 1) / 30
        show(State.LIVE, 1, t, 0.02 if i == 31 else 0.0 if i % 2 else None)
        shown.append(float(f.positions[0, 0]))
    assert 0.005 < max(shown) < 0.02 and np.abs(np.diff(shown)).max() < 0.011


@pytest.mark.parametrize("gap", [0.06, 0.12, 0.3, 0.8])
def test_a_gap_in_tracking_is_no_jolt(link, gap):
    show, f = link
    seen = [(c, 0.0) for c in np.arange(1, 2, 1 / 17)] + [(c, 0.1) for c in np.arange(2 + gap, 3.5 + gap, 1 / 17)]
    shown = []
    for t in np.arange(1.07, 3.4 + gap, 1 / 60):                     # the head is 0.1 further on when it is seen again
        if seen and seen[0][0] + 0.06 <= t:
            show(State.LIVE, 1, *seen.pop(0), at=t)
        else:
            show(State.LIVE, 1, t)
        shown.append(float(f.positions[0, 0]))
    steps = np.diff(shown)
    real = 0.1 / 60 / (2 + gap - np.arange(1, 2, 1 / 17)[-1])         # what the head itself did per picture while it was not seen
    assert steps.max() < max(0.012, 2 * real) and steps.min() > -1e-4     # it catches up without a leap, and never goes back
    assert abs(shown[-1] - 0.1) < 1e-4
