import math

import pytest

from mirror.session import CALL_S, CLEAR_S, FINALIZE_S, FORM_S, HOLD_S, STEPS, TEXT, Observation, Session, State

DT = 1 / 30


def ready():
    s = Session()
    s.camera_ready(0.0)
    return s


def turn(t, first=1):
    """0 -> +32 -> 0 -> -32 -> 0 degrees over about five seconds, then still."""
    keys = [(0, 0), (.8, 0), (1.5, 32), (2, 32), (2.8, 0), (3.2, 0), (3.9, -32), (4.4, -32), (5.2, 0), (99, 0)]
    for (a, x), (b, y) in zip(keys, keys[1:]):
        if a <= t <= b:
            return first * (x + (y - x) * (t - a) / (b - a))


def play(s, t0, seconds, yaw=lambda t: 0.0, **kw):
    n = round(seconds / DT)
    for i in range(1, n + 1):
        t = t0 + i * DT
        s.observe(Observation(t, kw.get("ok", True), yaw(t - t0), kw.get("reason", "none")))
        s.tick(t)
    return t0 + n * DT


def scanned(first=1):
    s = ready()
    s.start(0.0)
    t = 0.0
    while s.state == State.CALIBRATE and t < 12:
        t += DT
        s.observe(Observation(t, True, turn(t, first)))
        s.tick(t)
    return s, t


def live():
    s, t = scanned()
    assert s.fit_ready(s.session_id, t)
    return s, play(s, t, FINALIZE_S + FORM_S + 0.2)


@pytest.mark.parametrize("first", [1, -1])
def test_either_direction_completes_in_ten_steps(first):
    s, t = scanned(first)
    assert s.state == State.FINALIZE and s.progress == STEPS and 4 < t < 7
    yaws = s.cal.accepted
    assert min(yaws) < -20 and max(yaws) > 20 and abs(yaws[-1]) <= 10


def test_still_or_absent_person_never_finishes():
    s = ready(); s.start(0)
    play(s, 0, 30)
    assert s.state == State.CALIBRATE and s.progress == 2
    s = ready(); s.start(0)
    play(s, 0, 30, ok=False)
    assert s.progress == 0 and s.message == TEXT["en"]["none"]


def test_one_sided_turn_never_finishes():
    s = ready(); s.start(0)
    play(s, 0, 20, lambda t: abs(30 * math.sin(t)))
    assert s.state == State.CALIBRATE and s.progress <= 6


def test_frozen_frame_is_not_evidence():
    s = ready(); s.start(0)
    for _ in range(500):
        s.observe(Observation(1.0, True, 0.0))
    assert s.progress == 1


def test_stalled_camera_leaves_calibration():
    s = ready(); s.start(0); play(s, 0, 1)
    s.tick(5.0, camera_alive=False)
    assert s.state == State.IDLE and s.progress == 0 and "amera" in s.message


def test_second_face_or_gap_restarts_evidence():
    s = ready(); s.start(0); t = play(s, 0, 1.2, turn)
    session = s.session_id
    assert s.progress >= 2
    s.observe(Observation(t + DT, False, 0, "many"))
    assert s.progress == 0 and s.session_id == session + 1 and s.message == TEXT["en"]["many"]
    s = ready(); s.start(0); t = play(s, 0, 1.2, turn)
    s.observe(Observation(t + 1.0, True, 0))
    assert s.progress == 1 and s.session_id == 2


def test_no_hold_at_nine():
    s, _ = scanned()
    assert s.state == State.FINALIZE


def test_reveal_waits_for_the_fit_and_old_fits_are_ignored():
    s, t = scanned()
    t = play(s, t, 1.0)
    assert s.state == State.FINALIZE
    assert not s.fit_ready(s.session_id - 1, t)
    t = play(s, t, 0.5)
    assert s.state == State.FINALIZE
    assert s.fit_ready(s.session_id, t)
    s.tick(t)
    assert s.state == State.FORM


def test_reset_during_formation_discards_everything():
    s, t = scanned()
    old = s.session_id
    s.fit_ready(old, t)
    t = play(s, t, 0.6)
    assert s.state == State.FORM
    s.reset(t)
    assert s.state == State.IDLE and not s.fit_ready(old, t)
    play(s, t, 1)
    assert s.state == State.IDLE


def test_recalibrate_while_forming():
    s, t = scanned()
    s.fit_ready(s.session_id, t)
    t = play(s, t, 0.6)
    assert s.start(t) and s.state == State.CALIBRATE and s.progress == 0


def test_short_dropout_holds_then_disperses_then_clears():
    s, t = live()
    assert s.state == State.LIVE
    t = play(s, t, HOLD_S - 0.1, ok=False)
    assert s.state == State.LIVE
    t = play(s, t, 0.2, ok=False)
    assert s.state == State.LOST
    play(s, t, CLEAR_S + 0.1, ok=False)
    assert s.state == State.IDLE and s.progress == 0


def test_blur_during_the_scan_is_not_a_new_person():
    s = ready(); s.start(0); t = play(s, 0, 1.2, turn)
    step, session = s.progress, s.session_id
    for i in range(45):                                             # 1.5 s of pictures that show the same face, blurred
        t += DT
        s.observe(Observation(t, False, 0, "blur", followed=True))
        s.tick(t)
    s.observe(Observation(t + DT, True, 0))
    assert s.session_id == session and s.progress >= step >= 2


def test_visitor_who_steps_aside_is_not_scanned_again():
    s, t = live()
    session = s.session_id
    t = play(s, t, CALL_S + 1.0, ok=False)
    assert s.state == State.LOST and s.message == TEXT["en"]["none"]
    t = play(s, t, 3.0, ok=False)
    play(s, t, 0.1)
    assert s.state == State.FORM and s.session_id == session and not s.message


def test_brief_loss_gathers_again():
    s, t = live()
    t = play(s, t, HOLD_S + 0.2, ok=False)
    assert s.state == State.LOST
    play(s, t, 0.1)
    assert s.state == State.FORM


def test_other_participant_clears_at_once():
    s, t = live()
    s.observe(Observation(t + DT, True, 0, changed_person=True))
    assert s.state == State.IDLE


def test_languages_match():
    assert TEXT["en"].keys() == TEXT["fr"].keys()
