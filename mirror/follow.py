"""Turns bridge data into what a renderer needs each frame. Used by the local app and by TouchDesigner.

Standard library and NumPy only.
"""
from __future__ import annotations

import numpy as np

from . import bridge
from .session import State

SPARE = 0.010                # seconds of reserve before the next head is needed
LATEST = 0.20                # seconds; never show more of a delay than this on purpose
BRIDGE = 0.20                # seconds without a head after which the old ones say nothing about the movement any more
SOFT = 18.0                  # 1/s; a late head is caught up with in about 0.25 s, without a leap
KEEP = 5                     # heads remembered to glide between
CLEAR_AFTER = 1.2            # seconds a dissolving head is still needed by the particles


class Follower:
    def __init__(self, topology: int, name: str = bridge.NAME) -> None:
        self.reader = bridge.Reader(topology, name)
        self.positions = self.normals = None    # mesh to show now, or None
        self.fresh = False                      # first mesh of a session: carry no velocity over
        self.gather = -1.0                      # seconds since the particles were called in, or -1
        self.release = 9.0                      # seconds since they were let go
        self.soft = False                       # let go because tracking was lost
        self.captured = None                    # capture time of the newest mesh
        self.relief = None                      # light and dark of the skin, bytes per particle, or None
        self.relief_new = False                 # set when `relief` changed; the renderer clears it
        self.states: list[tuple[float, str]] = []
        self._to = None
        self._heads: list = []                  # [captured, positions, normals] of the last few, oldest first
        self._rest = None                       # what is shown minus what the heads say, and how fast that changes
        self._every, self._ready = 1 / 30, 0.04  # seconds between heads, and from the picture to its head; measured
        self._t = 0.0
        self._session = -1
        self._gather_at = self._release_at = None

    def update(self, t: float) -> bridge.Status:
        s = self.reader.status()
        state = State(s.state) if s.alive else State.WARMUP
        if not self.states or self.states[-1][1] != state.name:
            self.states.append((t, state.name))
        mesh = self.reader.mesh() if s.alive else None
        if mesh is not None:
            if mesh.session != self._session or self.positions is None:
                self._session, self.fresh = mesh.session, True
                self.positions, self.normals = mesh.positions, mesh.normals
                self._heads, self._rest = [], None
            self._to = mesh
            self._add(mesh, t)
            self.captured = mesh.captured
        relief = self.reader.relief() if s.alive else None
        if relief is not None:
            self.relief, self.relief_new = relief, True
        attract = state in (State.FORM, State.LIVE) and self._to is not None and self._to.session == s.session
        if attract and self._gather_at is None:
            self._gather_at, self._release_at = t, None
        elif not attract and self._gather_at is not None:
            self._gather_at, self._release_at = None, t
            self.soft = state == State.LOST
        self.gather = t - self._gather_at if self._gather_at is not None else -1.0
        self.release = t - self._release_at if self._release_at is not None else 9.0
        if self._to is not None and self._gather_at is None and state != State.LOST and self.release > CLEAR_AFTER:
            # Nothing of the last participant is kept once the dust has let go.
            if self._to.session != s.session or state in (State.IDLE, State.CALIBRATE, State.WARMUP):
                self.positions = self.normals = self._to = self.captured = self._rest = None
                self._heads = []
                if self.relief is not None:
                    self.relief, self.relief_new = None, True
        if self._to is not None:
            if attract:
                self.positions, self.normals = self._soften(self._glide(t), t - self._t)
        self._t = t
        return s

    def _add(self, mesh, t: float) -> None:
        heads, before = self._heads, None
        if heads:
            before = self._glide(t)
            step = mesh.captured - heads[-1][0]
            if 0 < step <= BRIDGE:
                self._every += (step - self._every) * 0.08
                self._ready += (min(max(t - mesh.captured, 0), 0.15) - self._ready) * 0.08
            else:                                           # tracking was gone
                heads.clear()
        heads.append([mesh.captured, mesh.positions, mesh.normals])
        del heads[:-KEEP]
        if before is not None:
            leap = [a - b for a, b in zip(before, self._glide(t))]
            if np.abs(leap[0]).max() > 2e-5:                # the head came later than it was needed
                rest = self._rest or [np.zeros_like(x) for x in leap + leap]
                self._rest = [rest[0] + leap[0], rest[1] + leap[1], rest[2], rest[3]]

    def _soften(self, head, dt: float):
        """Lets the leaps of late heads fade away with an even speed, like a well damped spring."""
        if self._rest is None:
            return head
        dt = min(max(dt, 0.0), 0.1)
        fade, rest = np.float32(np.exp(-SOFT * dt)), self._rest
        for i in (0, 1):
            pull = rest[i + 2] + SOFT * rest[i]
            rest[i], rest[i + 2] = (rest[i] + pull * dt) * fade, (rest[i + 2] - SOFT * dt * pull) * fade
        if np.abs(rest[0]).max() < 2e-5:                    # a fiftieth of a millimetre
            self._rest = None
        return head[0] + rest[0], head[1] + rest[1]

    def _glide(self, t: float):
        """The webcam gives 17 to 30 heads per second, unevenly and a little wrong in blurred pictures. Showing each one as it
        arrives is a series of jolts. So the picture runs one head behind and moves evenly from one to the next; averaging
        over the time of one webcam picture rounds the corners."""
        heads = self._heads
        times = np.array([h[0] for h in heads])
        at = t - min(self._every + self._ready + SPARE, LATEST)
        u = np.clip(at + np.linspace(-0.5, 0.5, 9) * self._every, times[0], times[-1])
        share = np.array([np.interp(u, times, row).mean() for row in np.eye(len(times))], np.float32)
        used = np.flatnonzero(share > 1e-4)
        if len(used) == 1:
            return heads[used[0]][1], heads[used[0]][2]
        return tuple(sum(share[i] * heads[i][k] for i in used) for k in (1, 2))

    def waiting(self) -> bool:
        """True when a newer head than the shown one lies in shared memory."""
        return self.reader.newer()

    def close(self) -> None:
        self.reader.close()
