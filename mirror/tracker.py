"""Tracker process: camera -> landmarks -> GNM fit -> session state -> shared memory.

    python -m mirror.tracker            real webcam
    python -m mirror.tracker --demo     synthetic performer, no camera
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
import traceback
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import cv2
import numpy as np

from . import bridge, config
from .bust import Bust
from .carry import Carry
from .expression import Expression
from .eyes import Eyes, FaceMesh
from .fit import Camera, Fit, Fitter, Smoother, face_size, one_pole
from .gnm import HEAD, LEFT_EYE, RIGHT_EYE, Head, log_rotation
from .likeness import Likeness, View, crop
from .names import ExpressionNames
from .preview import Preview
from .priority import in_background, lower_this_thread
from .session import HINTS, STEPS, Observation, Session, State
from .sources import DemoSource, Frame, Webcam, openxr_coefficients
from .teeth import Teeth
from .vision import FaceFinder, FlowTracker, Landmarker, NetworkThread, Points, square_box

now = time.perf_counter
AWAY_S, GONE_S = 0.6, 2.0    # gone this long: check who comes back; gone longer: check before the hologram forms again
SAME = 0.73                  # a returning participant fits the scanned head this much better than an average head; others do not
CLEAR = 1.2                  # only pictures nearly as clear as those of the scan can tell people apart; a blurred face fits nobody
AVERAGE = 0.5, 0.0058        # score and blur of a usual scan, until those of this one are known
PATIENCE = 8                 # answers without a clear picture, after which the hologram may form while the question stays open
RESTART_S = 0.25             # shortest time between two fits from scratch, which are slow


class Rate:
    def __init__(self) -> None:
        self.t: deque[float] = deque(maxlen=45)

    def hit(self, t: float) -> None:
        self.t.append(t)

    def value(self) -> float:
        if len(self.t) < 3 or now() - self.t[-1] > 1.0:
            return 0.0
        return (len(self.t) - 1) / max(self.t[-1] - self.t[0], 1e-6)


class Worker:
    """One background thread that always runs the newest job and drops the ones it had no time for."""

    def __init__(self, name: str, background: bool = False) -> None:
        self._background = background
        self._cond = threading.Condition()
        self._job = None
        self._stop = False
        self.error: str | None = None
        self._thread = threading.Thread(target=self._loop, daemon=True, name=name)
        self._thread.start()

    def submit(self, run, *args) -> None:
        with self._cond:
            self._job = (run, args)
            self._cond.notify()

    def _loop(self) -> None:
        if self._background:
            lower_this_thread()
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._job is not None or self._stop)
                if self._stop:
                    return
                (run, args), self._job = self._job, None
            try:
                run(*args)
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"

    def close(self) -> None:
        with self._cond:
            self._stop, self._job = True, None
            self._cond.notify()
        self._thread.join(3)


class Tracker:
    def __init__(self, cfg: dict, demo: bool = False, writer: bridge.Writer | None = None, source=None, box: bool = False) -> None:
        self.cfg, self.demo, self.box = cfg, demo, box
        cam, trk, cal = cfg["camera"], cfg["tracker"], cfg["calibration"]
        self.writer = writer or bridge.Writer()
        self.writer.status(State.WARMUP, 0, 0, now())
        self.mirror = bool(cam["mirror"])
        self.session = Session(cal["centre_degrees"], cal["side_degrees"], cal["interval_ms"] / 1000, trk["language"],
                               cfg["box"]["wait_seconds"] if box else None)
        self.hints = {text: HINTS.index(key) + 1 for key, text in self.session.text.items()}
        self.head = Head()
        self.bust = Bust(self.head)
        self.names = ExpressionNames()
        self.preview = Preview(self.head.landmarks.links)
        self.camera = Camera.from_fov(cam["width"], cam["height"], cam["fov_degrees"])
        self.scan_fitter = Fitter(self.head, self.camera)       # mean head: drives calibration and idle
        self.live_fitter = Fitter(self.head, self.camera)       # this participant
        self.smooth = Smoother(trk["rotation_smooth_ms"], trk["expression_smooth_ms"], self.head.effect(), self.head.regions())
        near_eyes = self.head.landmarks.vertices
        fitter = self.scan_fitter
        around = np.min([np.linalg.norm(self.head.template[near_eyes] - self.head.template_joints[j], axis=1) for j in (LEFT_EYE, RIGHT_EYE)], axis=0)
        self.flow = FlowTracker(fitter.face & (around < 0.0165), (fitter.eye_l, fitter.eye_r))
        shapes = openxr_coefficients(self.head)
        self.carry = Carry(fitter, self.flow.lids, self.flow.balls)
        self.eyes = Eyes(self.head, shapes)
        self.expression = Expression(self.head.regions(), self.head.effect())
        self.teeth = Teeth()
        self.jaw = -1000 * self.head.expression_basis.reshape(self.head.num_expression, -1, 3)[:, self.bust._lower_edge, 1].mean(1)     # millimetres of opening
        self.told_at = -1e9
        self.pinned = -1                                        # picture of a precise answer that has just come in, or -1
        self.face_mesh = None if demo else FaceMesh()
        self.spotter = None if demo else FaceFinder(0.72 if box else 0.45)       # for the moment the fast points lose the face
        self.pool = ThreadPoolExecutor(1, "face-mesh")
        self.mesh: np.ndarray | None = None                     # 478 fast points of the current picture
        r = cfg["render"]
        self.likeness = Likeness(self.bust, r["surface_particles"], r["free_particles"]) if r["likeness"] and not demo else None
        self.relief: deque = deque(maxlen=1)                    # finished skin relief waiting to be sent
        self.felt: np.ndarray | None = None                     # expression in this picture, from the fast mesh and the last precise answer
        self.driven: Fit | None = None                          # smoothed fit with measured lids and gaze
        self.unsure = False                                     # the newest answer was no use
        self.reason, self.reasons = "", {}                      # why pictures were unusable, for the log (words only)
        self.network = None if demo else NetworkThread(in_background(lambda: Landmarker(trk["threads"])), FaceFinder(0.72 if box else 0.45), trk["answers_per_second"])
        self.source = source or (DemoSource(self.head, self.camera, cam["fps"]) if demo else Webcam(cam))
        c = self.writer.control[0]
        self.seen = {k: int(c[k]) for k in ("start", "reset", "quit")}
        self.writer.control["mirror"] = int(self.mirror)
        self.fit: Fit | None = None                             # unsmoothed, camera space
        self.evidence: list[tuple[np.ndarray, np.ndarray, Fit, View | None]] = []
        self.solver = Fitter(self.head, self.camera)            # used only by the identity thread
        self.solved = self.partial = None
        self.solving, self.solved_count = False, 0
        self.neutral = self.joints = None
        self.anchor: np.ndarray | None = None
        self.projected = self.facing = None                     # landmarks of the current fit, in the image
        self.faces = 0
        self.faces_seen_at = 0.0
        self.network_at = -1e9
        self.answer: tuple[Points, np.ndarray] | None = None    # newest answer of the network itself, and its picture
        self.last_centre = None
        self.crowd = 0                                          # looks in a row that found several faces
        self.restarted = -1e9
        self.away_since: float | None = None
        self.withheld, self.unclear = False, 0
        self.signature = AVERAGE                                # of the scan: how well the head fits this person (see `score`), how clear the pictures were
        self.votes: list[float] | None = None                   # not None: somebody came back, and it is not sure who
        self.fit_rate, self.camera_rate = Rate(), Rate()
        self.channels: list[tuple[str, float]] = []
        self.last_frame: Frame | None = None
        self.running = True
        self.log: list[str] = []
        self.mesh_worker, self.preview_worker = Worker("mesh"), Worker("preview", background=True)
        self.footer: list[str] = []
        self.footer_at = self.channels_at = 0.0
        self.work_ms: deque[float] = deque(maxlen=120)
        self.driven_at: float | None = None
        self.dropped_at = 0.0

    # -- commands -----------------------------------------------------------
    def commands(self, t: float) -> None:
        c = self.writer.control[0]
        self.mirror = bool(c["mirror"])
        for name in ("start", "reset", "quit"):
            value = int(c[name])
            if value != self.seen[name]:
                self.seen[name] = value
                if name == "quit":
                    self.running = False
                elif name == "reset":
                    self.session.reset(t)
                    self.forget()
                elif self.session.start(t):
                    self.forget()

    def forget(self) -> None:
        """Drop the participant: fitted geometry, evidence and pending work."""
        self.evidence.clear()
        self.partial, self.solved_count = None, 0
        self.neutral = self.joints = self.anchor = None
        self.live_fitter.set_identity(np.zeros_like(self.live_fitter.identity))
        self.live_fitter.use(self.camera)
        self.smooth.reset()
        self.eyes.reset()
        self.relief.clear()
        self.driven = self.answer = self.votes = self.away_since = None
        self.signature = AVERAGE
        self.carry.reset()
        self.expression.reset()
        self.teeth.reset()
        self.writer.erase_relief()
        self.channels = []

    def look_again(self) -> None:
        """Find the face anew in the next picture; the participant's head is kept."""
        self.fit = self.projected = self.facing = self.mesh = None
        self.flow.reset()
        self.carry.pose = None
        if self.face_mesh is not None:
            self.face_mesh.reset()

    # -- measurement --------------------------------------------------------
    def measure(self, frame: Frame) -> tuple[Points | None, Observation]:
        """Landmarks for this very frame and whether they are trustworthy."""
        jumped, carried_pose, self.felt = False, None, None
        if frame.bgr is None:
            points, self.faces = frame.points, frame.faces or 0
        else:
            if self.flow.xy is not None:
                box = square_box(self.flow.xy)
            else:                                               # the face finder is quick; no need to wait for the precise network
                sight = self.network.sight
                box = sight[1] if sight and now() - sight[0] < 0.5 else None
            mesh = self.pool.submit(self.look, frame.bgr, box, self.neutral is not None or self.flow.xy is not None)     # beside the optical flow, which waits on another core
            gray, k = self.flow.gray(frame.bgr)
            motion = self.flow.look(gray, k)
            self.mesh = mesh.result()
            self.flow.advance(frame.id, gray, k, frame.t, self.mesh, motion)
            self.pinned = -1
            jumped = self.answers(frame)
            carried = self.carry(self.mesh) if self.mesh is not None else None
            if self.pinned >= 0:
                self.expression.adopt(self.pinned, self.carry.pins.fit.expression, self.carry.said if carried is not None else None)
            self.felt = self.expression(frame.id, self.carry.said, frame.t) if carried is not None and self.expression.answer is not None else None
            if carried is not None:
                self.flow.follow(carried, self.carry.pins.sigma)
                turn = 0 if self.fit is None else np.linalg.norm(log_rotation(self.carry.pose[0] @ self.fit.rotation.T))
                shift = 0 if self.fit is None else np.linalg.norm(self.carry.pose[1] - self.fit.translation)
                if turn > 0.05 or shift > 0.012:
                    carried_pose = self.carry.pose
            elif self.mesh is None and self.unsure:             # neither network sees a face any more
                self.flow.xy = None
            box = square_box(self.flow.xy) if self.flow.xy is not None else None
            self.network.submit(frame.id, frame.bgr, box, self.pinning() if self.mesh is not None else None)
            points = None
            if self.flow.xy is not None and frame.t - self.network_at < (1.5 if carried is not None else 0.6):
                points = Points(self.flow.xy, self.flow.sigma)
        reason = self.quality(frame, points)
        if points is None:
            self.fit = None
            if self.session.state == State.IDLE:
                self.carry.reset()                              # the next face may be another one
            return None, Observation(frame.t, False, 0.0, reason or "none", jumped)
        fitter = self.live_fitter if self.neutral is not None else self.scan_fitter
        start = self.fit
        if start is not None and carried_pose is not None:      # one step from the last pose is not enough in a quick turn
            start = replace(start, rotation=carried_pose[0], translation=carried_pose[1])
        fit = fitter.track(points.xy, points.sigma, start)
        if (fit is None or fit.error > 0.03) and self.fit is not None and frame.t - self.restarted > RESTART_S:
            self.restarted = frame.t
            fresh = fitter.track(points.xy, points.sigma, None)     # start over instead of drifting
            if fresh is not None and (fit is None or fresh.error < fit.error):
                fit = fresh
        self.fit = fit
        if fit is None or fit.error > (0.05 if self.session.state in (State.FORM, State.LIVE) else 0.03):
            return None, Observation(frame.t, False, 0.0, "poor", jumped)
        self.projected, self.facing = fitter.landmarks(fit)
        if frame.bgr is not None:
            self.flow.guide(self.projected, self.facing, fitter.trust > 0)
            if self.votes is not None and self.withheld:        # somebody is here; whether it is the same person shows in a moment
                return None, Observation(frame.t, False, 0.0, "none", jumped)
        yaw, _, _ = fit.angles()
        return points, Observation(frame.t, reason is None, -yaw, reason or "none", jumped, reason in ("blur", "light", "bright", "close"))

    def answers(self, frame: Frame) -> bool:
        """Take in what the precise network found. True when the participant has obviously been replaced."""
        self.unsure = False
        result = self.network.take()
        if result is None:
            return False
        frame_id, found, faces, picture, pins = result
        if faces is not None:                                   # one doubtful look is not a crowd
            self.crowd = self.crowd + 1 if faces > 1 else 0
            self.faces = faces if faces < 2 or self.crowd > 1 else max(self.faces, 1)
        if found is None:
            return False
        if not self.confident(found):
            self.unsure = True                                  # a blurred picture, or the face has left
            return False
        centre = np.array([*found.xy.mean(0), face_size(found.xy)])
        jumped = False
        if self.last_centre is not None and frame.t - self.network_at < 1.0:
            jumped = bool(np.linalg.norm(centre[:2] - self.last_centre[:2]) > 1.1 * centre[2]
                          or not 0.5 < centre[2] / self.last_centre[2] < 2)
        self.last_centre = centre
        if self.neutral is not None:
            if jumped and self.votes is None:                   # a quick dodge, or somebody else? The proportions tell
                self.votes, self.withheld, self.unclear = [], False, 0
            jumped = self.stranger(found)
        elif jumped:
            self.flow.xy = None
            self.face_mesh.reset()
            self.carry.reset()
        current = pins is not None and pins.fitter is (self.live_fitter if self.neutral is not None else self.scan_fitter) and pins.camera is pins.fitter.camera
        self.flow.correct(frame_id, found, pins.near if current else None)
        self.network_at, self.answer = frame.t, (found, picture)
        if current and not jumped:
            self.carry.adopt(pins)
            self.pinned = frame_id
        return jumped

    def look(self, bgr: np.ndarray, box, wanted: bool) -> np.ndarray | None:
        """The fast points. When they lose a face that should be there, the face finder shows them where to look, in the same picture."""
        mesh = self.face_mesh(bgr, box)
        if mesh is None and wanted:
            found = self.spotter(bgr)
            if found:
                mesh = self.face_mesh(bgr, found[0])
        return mesh

    def pinning(self):
        """What the network thread does with its next answer: tie the fast points of the same picture to the fitted head."""
        fitter, mesh, fit, known = self.live_fitter if self.neutral is not None else self.scan_fitter, self.mesh, self.fit, self.carry.known
        return lambda p: self.carry.prepare(fitter, p.xy, p.sigma, mesh, fit, known) if self.confident(p) else None

    def stranger(self, found: Points) -> bool:
        """After an absence: does this face have the proportions that were scanned? Decided once, then forgotten."""
        if self.votes is None:
            return False
        if self.blur(found.xy, found.sigma) > CLEAR * self.signature[1] or (score := self.score(self.live_fitter, found.xy, found.sigma)) is None:
            self.unclear += 1
            if self.unclear >= PATIENCE:
                self.withheld = False
            return False
        self.votes.append(score)
        limit = max(SAME, self.signature[0] + 0.45 * (1 - self.signature[0]))
        if min(self.votes) < limit - 0.08 or (len(self.votes) >= 3 and np.median(self.votes) < limit):
            self.votes = None
            return False
        return len(self.votes) >= 3

    def score(self, fitter: Fitter, xy: np.ndarray, sigma: np.ndarray) -> float | None:
        """How well a head fits these points compared with the average head. Below 1 = better."""
        own, average = fitter.track(xy, sigma, None), self.scan_fitter.track(xy, sigma, None)
        return None if own is None or average is None else own.error / max(average.error, 1e-6)

    def blur(self, xy: np.ndarray, sigma: np.ndarray) -> float:
        face = self.scan_fitter.face
        return float(sigma[face].mean() / face_size(xy[face]))

    def confident(self, p: Points) -> bool:
        return bool(np.isfinite(p.xy).all() and self.blur(p.xy, p.sigma) < self.cfg["tracker"]["max_sigma"])

    def quality(self, frame: Frame, points: Points | None) -> str | None:
        cal = self.cfg["calibration"]
        if self.faces > 1 and not (self.box and self.session.state in (State.FORM, State.LIVE, State.LOST)):   # onlookers may gather behind
            return "many"
        if points is None:
            return "none"
        if frame.bgr is None or self.session.state not in (State.IDLE, State.CALIBRATE):
            return None
        lo, hi = points.xy[self.scan_fitter.face].min(0), points.xy[self.scan_fitter.face].max(0)
        h, w = frame.bgr.shape[:2]
        if hi[1] - lo[1] < cal["min_face_fraction"] * h:
            return "close"
        x0, y0 = np.clip(lo, 0, (w - 2, h - 2)).astype(int)
        x1, y1 = np.clip(hi, (x0 + 2, y0 + 2), (w, h)).astype(int)
        face = cv2.cvtColor(cv2.resize(frame.bgr[y0:y1, x0:x1], (128, 128), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        light = float(face.mean())
        contrast = (110 / np.clip(light, 30, 110)) ** 2         # the same edge is fainter in a dim room
        if light < cal["min_brightness"]:
            return "light"
        if light > cal["max_brightness"]:
            return "bright"
        if float(cv2.Laplacian(face, cv2.CV_32F).var()) * contrast < cal["min_sharpness"]:
            return "blur"
        return None

    # -- calibration --------------------------------------------------------
    def solve(self) -> None:
        """Refine the shared identity in the background while the scan is still running.

        One solve at a time, each warm-started from the last, so only a short refinement is
        left when the tenth observation arrives.
        """
        s = self.session
        count = len(self.evidence)
        if self.solving or count < 4 or count == self.solved_count or s.state not in (State.CALIBRATE, State.FINALIZE):
            return
        self.solving = True
        session, views, warm = s.session_id, list(self.evidence), self.partial

        def run() -> None:
            started = now()
            try:
                fits = [*warm[1], *[None] * count][:count] if warm else [None] * count
                fits = [f if f is not None else v[2] for f, v in zip(fits, views)]
                identity, fits = self.solver.solve_identity([v[:2] for v in views], 2 if warm else 3, fits,
                                                            warm[0] if warm else None)
                error = float(np.mean([f.error for f in fits]))
                self.solved = (session, count, identity, fits, error, now() - started, self.solver.camera)
                if count >= STEPS and self.likeness is not None:
                    neutral, pictures = self.head.neutral(identity)[0], self.pictures(views, fits, self.solver.camera)
                    for some in (pictures[:1], pictures):           # the front at once, while the face forms; then the sides as well
                        self.relief.append((session, self.likeness(neutral, some)))
                        self.log.append(f"likeness from {len(some)} pictures after {now() - started:.1f} s")
                if count >= STEPS:                          # not urgent: needed only when somebody leaves and comes back
                    front = [v[:2] for v, f in zip(views, fits) if abs(f.angles()[0]) < 14][:4]
                    signature = (float(np.median([self.score(self.solver, *v) or 1 for v in front])), float(np.median([self.blur(*v) for v in front])))
                    if session == self.session.session_id and np.isfinite(signature).all():
                        self.signature = signature
            except Exception as exc:                        # reported to the operator, never fatal
                self.solved = self.solved or (session, count, None, None, str(exc), now() - started, self.camera)
                self.log.append(f"scan: {type(exc).__name__}: {exc}")

        threading.Thread(target=run, daemon=True, name="identity").start()

    @staticmethod
    def pictures(views, fits, camera: Camera) -> list[View]:
        """The sharpest frontal scan pictures and the widest look from each side."""
        usable = [(replace(v[3], fit=f, camera=camera), f.angles()[0]) for v, f in zip(views, fits) if v[3] is not None]
        if not usable:
            return []
        sharp = lambda u: float(cv2.Laplacian(u[0].gray, cv2.CV_32F).var())
        front = sorted((u for u in usable if abs(u[1]) < 14), key=sharp, reverse=True)[:2]
        sides = [min(usable, key=lambda u: u[1]), max(usable, key=lambda u: u[1])]
        return [u[0] for u in front + [s for s in sides if not any(s is f for f in front)]]

    def collect(self, t: float) -> None:
        if self.relief and self.neutral is not None:            # the head itself comes first
            session, data = self.relief.popleft()
            if session == self.session.session_id:
                self.writer.relief(data, session, t)
        if self.solved is not None:
            session, count, identity, fits, info, seconds, camera = self.solved
            self.solved, self.solving = None, False
            s = self.session
            if session == s.session_id:                     # anything older belongs to a discarded scan
                self.solved_count = count
                self.partial = (identity, fits) if identity is not None else None
                if count >= STEPS:
                    ok = identity is not None and info < 0.03
                    if s.fit_ready(session, t, ok):
                        self.live_fitter.use(camera)            # the lens as measured by this scan
                        self.live_fitter.set_identity(identity)
                        self.eyes.finish()
                        s.timing["camera_angle_deg"] = float(np.degrees(2 * np.arctan(camera.width / 2 / camera.focal)))
                        self.neutral, self.joints = self.head.neutral(identity)
                        self.carry.reset()                      # pinned to the average head until now
                        self.expression.reset()
                        self.fit = None
                        self.smooth.reset()
                        s.timing["final_solve_s"] = seconds
                        s.timing["fit_error_percent"] = info * 100
                    self.evidence.clear()
                    self.partial = None
        self.solve()

    # -- one frame ----------------------------------------------------------
    def step(self) -> None:
        frame = self.source.next(0.1)
        t = now()
        self.commands(t)
        s = self.session
        if frame is None:
            alive = self.last_frame is not None and t - self.last_frame.t < 1.0
            s.tick(t, alive)
            if not alive and s.state == State.WARMUP and self.source.error:
                s.message = self.source.error
            self.report()
            if not alive:
                self.show(None, t)
            return
        self.last_frame = frame
        self.camera_rate.hit(frame.t)
        if frame.bgr is not None and (frame.bgr.shape[1], frame.bgr.shape[0]) != (self.camera.width, self.camera.height):
            self.camera = Camera.from_fov(frame.bgr.shape[1], frame.bgr.shape[0], self.cfg["camera"]["fov_degrees"])
            for fitter in (self.scan_fitter, self.live_fitter, self.solver):
                fitter.use(self.camera)
        s.camera_ready(t)
        points, obs = self.measure(frame)
        self.absence(frame, obs)
        self.note(obs, t)
        if self.mesh is not None and self.fit is not None and s.state == State.CALIBRATE:
            self.eyes.learn(self.mesh, self.fit)
        before, session = s.state, s.session_id
        accepted = s.observe(obs)
        if s.session_id != session:                         # evidence from a broken track
            self.forget()
        if accepted:
            # Every view gets its own pose in the solve, so a slightly older direct answer beats carried points.
            view, picture = points, frame.bgr
            if picture is not None and self.answer and frame.t - self.network_at < 0.25:
                view, picture = self.answer
            part = crop(picture, view.xy[self.scan_fitter.face], self.fit, self.camera) if picture is not None and self.likeness else None
            self.evidence.append((view.xy.copy(), view.sigma.copy(), self.fit, part))
        self.collect(t)
        s.tick(t)
        if s.session_id != session and s.state == State.IDLE:
            self.forget()
        if s.state != before:
            self.log.append(f"{t:.2f} {before.name}->{s.state.name} {({k: round(v, 2) for k, v in s.timing.items()})}")
        if self.demo:
            self.source.phase(s.state in (State.CALIBRATE, State.FINALIZE), s.state in (State.FORM, State.LIVE))

        if points is not None and self.fit is not None:
            self.fit_rate.hit(frame.t)
            if self.neutral is not None and s.state in (State.FINALIZE, State.FORM, State.LIVE, State.LOST):
                dt = 1 / 30 if self.driven_at is None else frame.t - self.driven_at
                self.driven_at = frame.t
                fit = self.smooth(self.fit if self.felt is None else replace(self.fit, expression=self.felt), frame.t)
                if self.mesh is not None:
                    self.eyes.measure(self.mesh, self.fit, dt, self.smooth.calm, self.live_fitter.camera.focal)
                    fit = replace(fit, bite=self.teeth.measure(frame.bgr, self.mesh, dt, self.smooth.calm))
                self.driven = self.eyes.apply(fit, self.neutral, frame.t)
                self.publish(self.driven, frame.t)
        if s.state == State.LIVE and self.driven is not None and t - self.told_at > 10:
            self.told_at = t                                    # numbers only: how restless the picture is, and what the teeth do
            u = self.smooth.unrest
            jaw = float(self.driven.expression @ self.jaw)
            self.log.append(f"{t:.2f} quiet moments: head grain {np.degrees(u.grain[0]):.2f} deg, wander x{u.wander:.2f}, mouth grain {u.grain[1:].max():.2f} mm, calm zone x{self.smooth.zone:.1f}; "
                            f"jaw {jaw:.1f} mm, teeth seen together {self.teeth.together:.2f}; camera {self.camera_rate.value():.0f}/s, answers {self.network.rate() if self.network else 0:.1f}/s")
        self.report()
        self.show(frame, t)
        self.work_ms.append((now() - t) * 1000)
        for w in (self.mesh_worker, self.preview_worker):
            if w.error:
                self.log.append(w.error)
                w.error = None

    def absence(self, frame: Frame, obs: Observation) -> None:
        """Whoever comes back after a while is compared with the scanned head before the hologram forms again."""
        if frame.bgr is None or self.neutral is None:
            return
        if obs.ok:
            self.away_since = None
        elif self.fit is None:
            self.away_since = self.away_since or frame.t
            gone = frame.t - self.away_since
            if gone > AWAY_S and self.votes is None:
                self.votes, self.withheld, self.unclear = [], False, 0
            self.withheld |= gone > GONE_S

    def report(self) -> None:
        s = self.session
        hint = self.hints.get(s.message, 0)
        if s.state == State.WARMUP and (self.source.error or "").startswith("camera"):
            hint = HINTS.index("camera") + 1
        self.writer.status(s.state, s.progress, s.session_id, s.since, hint)

    def note(self, obs: Observation, t: float) -> None:
        """Say in the log why tracking dropped out, how long, and how fast the camera was. Words and numbers only."""
        live = self.session.state in (State.FORM, State.LIVE, State.LOST)
        if live and not obs.ok:
            if not self.reason:
                self.dropped_at = t
            self.reason = obs.reason
            self.reasons[obs.reason] = self.reasons.get(obs.reason, 0) + 1
        elif self.reason:
            if live:
                self.log.append(f"{t:.2f} tracking back after {t - self.dropped_at:.2f} s ({self.reasons}), camera {self.camera_rate.value():.0f}/s")
            self.reason, self.reasons = "", {}

    def publish(self, fit: Fit, captured: float) -> None:
        # Head position relative to where this person usually sits, strongly damped.
        centre = fit.rotation @ self.joints[HEAD] + fit.translation
        if self.anchor is None:
            self.anchor = self.centre = centre
        moving = min(float(np.linalg.norm(centre - self.centre)) * 30 / 0.03, 1.0)      # sliding back is only allowed while nobody can see it
        self.anchor = self.anchor + one_pole(1 / 30, 4000) * moving * (centre - self.anchor)
        self.centre = centre
        offset = np.clip((centre - self.anchor) * [0.35, 0.25, 0.15], -0.035, 0.035)
        self.mesh_worker.submit(self.build, self.neutral, self.joints, fit, offset, self.session.session_id, captured)

    def build(self, neutral, joints, fit: Fit, offset, session: int, captured: float) -> None:
        v, n = self.bust.portrait(neutral, joints, fit, offset)
        self.writer.mesh(v, n, session, captured, self.bust.topology)

    def show(self, frame: Frame | None, t: float) -> None:
        s = self.session
        c = self.writer.control[0]
        contour = visible = None
        if frame is not None and self.fit is not None and self.projected is not None and s.state not in (State.CALIBRATE, State.WARMUP):
            contour, visible = self.contour()
        title, lines = s.message, []
        if s.state == State.CALIBRATE:
            title = f"Calibration {s.progress}/{STEPS} \u00b7 {s.message}"
        elif s.state in (State.FINALIZE, State.FORM, State.LIVE):
            title = f"{self.fit_rate.value():.0f} images/s"
            if self.fit is not None and frame is not None and t - self.channels_at > 0.2:      # readable, and cheap to draw
                self.channels_at = t
                shown = self.driven or self.fit
                values = self.names(self.head.full_expression(shown.expression), shown.gaze)
                self.channels = self.names.top(values)
            lines = [f"{n} {v:.2f}" for n, v in self.channels]
        if not c["diagnostics"]:
            self.footer = []
        elif t - self.footer_at > 0.5 or not self.footer:
            self.footer_at = t
            net = self.network.rate() if self.network else 0.0
            self.footer = footer = [
                f"GNM Head v4 + {'synthetic landmarks' if self.demo else 'GLR-small (CPU) + optical flow'} \u00b7 {self.source.format}",
                f"camera {self.camera_rate.value():.0f}/s   network {net:.0f}/s   fits {self.fit_rate.value():.0f}/s   "
                f"work {np.median(self.work_ms) if self.work_ms else 0:.0f} ms   display {float(c['present_fps']):.0f}/s",
                f"frame age median {float(c['age_median_ms']):.0f} ms, p95 {float(c['age_p95_ms']):.0f} ms   "
                f"fit error {self.fit.error * 100 if self.fit else 0:.2f}%   {s.state.name}",
            ]
            if s.timing:
                footer.append("   ".join(f"{k} {v:.2f}" for k, v in s.timing.items()))
        self.preview_worker.submit(self.paint, s.session_id, frame.t if frame else t, frame.bgr if frame else None, self.mirror,
                                   contour, visible, title, lines, self.footer, "DEMO \u00b7 synthetic performer" if self.demo else "")

    def paint(self, session: int, captured: float, *picture) -> None:
        self.writer.image(self.preview.draw(*picture), session, captured)

    def contour(self) -> tuple[np.ndarray, np.ndarray]:
        """Fitted landmark loops in camera pixels; back-facing points are hidden."""
        lm = self.head.landmarks.vertices
        xy = self.projected.copy()
        measured = self.head.weights[lm, 0] > 0.05              # neck guides follow the measured neck
        if self.demo or self.flow.xy is None:
            source = self.last_frame.points.xy if self.demo and self.last_frame.points else None
        else:
            source = self.flow.xy
        if source is not None:
            xy[measured] = source[measured]
        return xy, (self.facing > 0) & ~self.head.group("tongue")[lm]

    def close(self) -> None:
        self.running = False
        self.source.close()
        if self.network:
            self.network.close()
        self.pool.shutdown()
        self.mesh_worker.close()
        self.preview_worker.close()
        self.forget()
        self.writer.status(State.WARMUP, 0, 0, 0)
        self.writer.info["heartbeat"] = 0
        self.writer.close()


class Watch:
    """One picture that cannot be handled must not cost the visitor the scan. Only a lasting fault ends the process, which is then restarted."""

    LIMIT = 60

    def __init__(self, tracker: Tracker) -> None:
        self.tracker, self.failures = tracker, 0

    def step(self) -> None:
        try:
            self.tracker.step()
            self.failures = 0
        except Exception:
            self.failures += 1
            if self.failures > self.LIMIT:
                raise
            if self.failures == 1:
                traceback.print_exc(file=sys.stdout)
            self.tracker.look_again()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="synthetic GNM performer instead of a webcam")
    ap.add_argument("--auto", action="store_true", help="with --demo: start calibration by itself")
    ap.add_argument("--seconds", type=float, default=0, help="stop after this long")
    ap.add_argument("--box", action="store_true", help="hologram box: visitors are scanned without a key press")
    ap.add_argument("--surface", type=int, help="surface particles, when the window chose another number than config.toml")
    args = ap.parse_args()
    cfg = config.load()
    if args.surface:
        cfg["render"]["surface_particles"] = args.surface
    cv2.setNumThreads(2)
    sys.setswitchinterval(0.0005)                       # several short jobs per picture take turns; the default lets one block the others
    tracker = Tracker(cfg, args.demo, box=args.box)
    watch, began, started = Watch(tracker), now(), False
    try:
        while tracker.running:
            watch.step()
            for line in tracker.log:
                print(line, flush=True)
            tracker.log.clear()
            if args.demo and args.auto and not started and now() - began > 2:
                started = tracker.session.start(now())
                tracker.forget()
            if args.seconds and now() - began > args.seconds:
                break
            beat = float(tracker.writer.control["renderer_beat"][0])
            if beat and now() - beat > 8 and beat > began:
                print("renderer gone; closing the camera", flush=True)
                break
    except KeyboardInterrupt:
        pass
    finally:
        tracker.close()


if __name__ == "__main__":
    main()
