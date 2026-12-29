"""Operator state machine. Pure logic on a caller-supplied monotonic clock."""
from __future__ import annotations

import enum
from dataclasses import dataclass, field


class State(enum.IntEnum):
    WARMUP = 0
    IDLE = 1
    CALIBRATE = 2
    FINALIZE = 3
    FORM = 4
    LIVE = 5
    LOST = 6


STEPS = 10
FINALIZE_S = 0.30
FORM_S = 1.20
HOLD_S = 0.45        # keep the last pose this long; a blurred moment must not scatter the head
CLEAR_S = 8.0        # somebody who steps aside for a moment need not be scanned again
CALL_S = 1.2         # after this long without a face, say what to do
CONTINUITY_S = 0.6   # longest gap tolerated inside one calibration

TEXT = {
    "en": dict(
        warm="Starting camera and tracker", ready="Press SPACE to scan",
        turn="Turn your head slowly", centre="Look at the screen", other="Now turn to the other side",
        left="Turn a little further to the left", right="Turn a little further to the right",
        back="Come back to the centre", hold="Hold still, facing the screen",
        none="No face in view", many="One person at a time", close="Move closer",
        light="More light", bright="Too much light", blur="Hold a little steadier", poor="Face the camera",
        camera="Camera stopped - check the cable", fit="Fit failed - press SPACE to retry",
    ),
    "fr": dict(
        warm="Démarrage de la caméra", ready="Appuyez sur ESPACE pour scanner",
        turn="Tournez doucement la tête", centre="Regardez l'écran", other="Tournez maintenant de l'autre côté",
        left="Tournez un peu plus à gauche", right="Tournez un peu plus à droite",
        back="Revenez au centre", hold="Ne bougez plus, face à l'écran",
        none="Aucun visage visible", many="Une personne à la fois", close="Approchez-vous",
        light="Plus de lumière", bright="Trop de lumière", blur="Bougez moins vite", poor="Regardez la caméra",
        camera="Caméra arrêtée - vérifiez le câble", fit="Échec - appuyez sur ESPACE pour réessayer",
    ),
}

HINTS = tuple(TEXT["en"])     # their order numbers them in shared memory, from 1
ALONE_YAW = 15.0              # degrees; somebody passing by looks elsewhere
GONE_S, STUCK_S = 4.0, 40.0   # unattended: give up a scan nobody is in front of, or that gets nowhere


@dataclass
class Observation:
    """What one *new* camera frame measured. `yaw` is degrees, positive to screen right."""
    t: float
    ok: bool = False
    yaw: float = 0.0
    reason: str = "none"      # key into TEXT when not ok
    changed_person: bool = False
    followed: bool = False    # the face is there and never left, only this picture is no evidence (blur, light, distance)


@dataclass
class Calibration:
    """Ten real observations: 2 centre, 2 side, 2 centre, 2 other side, 1 returning, 1 frontal."""
    centre: float
    side: float
    interval: float
    step: int = 0
    first_side: int = 0
    last_accept: float = -1e9
    last_seen: float | None = None
    travelled: bool = False
    accepted: list[float] = field(default_factory=list)

    def wants(self, yaw: float) -> bool:
        s = self.step
        if s < 2 or s in (4, 5):
            return abs(yaw) <= self.centre
        if s == 2:
            return abs(yaw) >= self.side * 0.7
        if s == 3:
            return yaw * self.first_side >= self.side
        if s in (6, 7):
            return -yaw * self.first_side >= self.side * (0.7 if s == 6 else 1.0)
        if s == 8:
            return -yaw * self.first_side <= self.side * 0.8
        return abs(yaw) <= self.centre

    def offer(self, obs: Observation) -> bool:
        if obs.t - self.last_accept < self.interval or not self.wants(obs.yaw):
            return False
        if self.step == 2:
            self.first_side = 1 if obs.yaw > 0 else -1
        self.step += 1
        self.last_accept = obs.t
        self.accepted.append(obs.yaw)
        return True

    def hint(self) -> str:
        s = self.step
        if s < 2:
            return "centre"
        if s == 2:
            return "turn"
        if s in (3, 6, 7):
            if s == 6:
                return "other"
            sign = self.first_side if s == 3 else -self.first_side
            return "right" if sign > 0 else "left"
        if s in (4, 5, 8):
            return "back"
        return "hold"


class Session:
    """Feed `start`/`reset` commands, observations and ticks; read `state`, `progress`, `message`."""

    def __init__(self, centre=10.0, side=20.0, interval=0.3, language="en", unattended: float | None = None):
        """`unattended`: seconds a visitor must face the screen before the scan starts by itself; None = SPACE only."""
        self.unattended = unattended
        self.facing_since: float | None = None
        self._cal_args = (centre, side, interval)
        self.text = TEXT[language]
        self.state = State.WARMUP
        self.since = 0.0
        self.session_id = 0
        self.progress = 0
        self.message = self.text["warm"]
        self.cal: Calibration | None = None
        self.had_head = False
        self.last_ok = self.last_good = -1e9
        self.last_obs_t: float | None = None
        self.timing: dict[str, float] = {}
        self._t_start = 0.0

    # -- commands -----------------------------------------------------------
    def start(self, t: float) -> bool:
        if self.state == State.WARMUP:
            return False
        self.session_id += 1
        self.cal = Calibration(*self._cal_args)
        self.progress = 0
        self.timing = {}
        self._t_start = t
        self._go(State.CALIBRATE, t)
        self.message = self.text["turn"]
        return True

    def reset(self, t: float) -> None:
        self.session_id += 1
        self.cal = None
        self.progress = 0
        self.had_head = False
        if self.state != State.WARMUP:
            self._go(State.IDLE, t)
        self.message = self.text["ready"]

    # -- measurements -------------------------------------------------------
    def camera_ready(self, t: float) -> None:
        if self.state == State.WARMUP:
            self._go(State.IDLE, t)
            self.message = self.text["ready"]

    def observe(self, obs: Observation) -> bool:
        """Returns True when this observation was accepted as calibration evidence."""
        if self.last_obs_t is not None and obs.t <= self.last_obs_t:
            return False                     # a frozen or replayed frame is not evidence
        self.last_obs_t = obs.t
        if (obs.ok or obs.followed) and not obs.changed_person:
            self.last_ok = obs.t
        if obs.ok:
            self.last_good = obs.t
        if obs.changed_person and self.state in (State.CALIBRATE, State.FINALIZE, State.FORM, State.LIVE, State.LOST):
            restart = self.state == State.CALIBRATE
            self.reset(obs.t)
            if restart:
                self.start(obs.t)
            return False
        if self.state == State.IDLE:
            self.message = self.text["ready"] if obs.ok else self.text[obs.reason]
            if self.unattended is not None:
                if not obs.ok or abs(obs.yaw) > ALONE_YAW:
                    if obs.ok or obs.reason != "blur" and obs.t - self.last_good > 0.4:
                        self.facing_since = None
                elif self.facing_since is None:
                    self.facing_since = obs.t
                elif obs.t - self.facing_since >= self.unattended:
                    self.start(obs.t)
        elif self.state == State.CALIBRATE:
            return self._calibrate(obs)
        elif self.state == State.LOST and obs.ok and obs.t - self.since < CLEAR_S:
            self._go(State.FORM, obs.t)      # gather again from wherever the particles are
            self.message = ""
        return False

    def _calibrate(self, obs: Observation) -> bool:
        cal = self.cal
        assert cal is not None
        if not obs.ok:
            self.message = self.text[obs.reason]
            if obs.followed:
                cal.last_seen = obs.t                # a blurred picture proves nothing, but it is still the same face
            broken = cal.last_seen is not None and obs.t - cal.last_seen > CONTINUITY_S
            if cal.step and (obs.reason == "many" or broken):
                self._restart(obs.t)
            return False
        if cal.step and cal.last_seen is not None and obs.t - cal.last_seen > CONTINUITY_S:
            self._restart(obs.t)
            cal = self.cal
            assert cal is not None
        cal.last_seen = obs.t
        accepted = cal.offer(obs)
        self.progress = cal.step
        self.message = self.text["turn" if cal.step < 3 and obs.t - self.since < 2.5 else cal.hint()]
        if cal.step >= STEPS:
            self.timing["calibration_s"] = obs.t - self._t_start
            self._go(State.FINALIZE, obs.t)
            self.message = ""
        return accepted

    def _restart(self, t: float) -> None:
        """Evidence from a broken track is discarded; the session number changes with it."""
        message = self.message
        self.start(t)
        self.message = message

    def fit_ready(self, session_id: int, t: float, ok: bool = True) -> bool:
        """Identity solve finished. Results from an older session are ignored."""
        if session_id != self.session_id or self.state != State.FINALIZE:
            return False
        if not ok:
            self.reset(t)
            self.message = self.text["fit"]
            return False
        self.had_head = True
        return True

    def tick(self, t: float, camera_alive: bool = True) -> None:
        age = t - self.since
        if self.state == State.FINALIZE and self.had_head and age >= FINALIZE_S:
            self._go(State.FORM, t)
            self.timing["reveal_start_s"] = t - self._t_start
        elif self.state == State.FORM and age >= FORM_S:
            self._go(State.LIVE, t)
            self.timing["reveal_s"] = age
        if self.state in (State.FORM, State.LIVE) and t - self.last_ok > HOLD_S:
            self._go(State.LOST, t)
        elif self.state == State.LOST and t - self.since >= CLEAR_S:
            self.reset(t)
        elif self.state == State.LOST and t - self.since >= CALL_S:
            self.message = self.text["none"]
        if self.unattended is not None and self.state == State.CALIBRATE and (t - self.last_ok > GONE_S or t - self.since > STUCK_S):
            self.reset(t)
        if not camera_alive:
            self.message = self.text["camera"]
            if self.state in (State.CALIBRATE, State.FINALIZE):
                self.reset(t)
                self.message = self.text["camera"]

    def _go(self, state: State, t: float) -> None:
        if state in (State.CALIBRATE, State.IDLE):
            self.had_head = False
        self.facing_since = None
        self.state, self.since = state, t
