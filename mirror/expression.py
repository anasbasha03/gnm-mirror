"""The expression in every picture, from the fast face mesh and the last precise answer.

The precise network answers four times a second and 0.3 s late. In between, the 478 mesh points show how the skin has moved
since the picture of that answer. Which expression moves the skin like that follows from the head model itself; how strongly
the mesh reacts differs from face to face, and is learned from one precise answer to the next while the program runs. What
was learned stays in memory and goes with the scan.
"""
from __future__ import annotations

import numpy as np

from .eyes import closest
from .fit import Fitter, leave

# Closed lips lie on each other. These points say which lip they belong to, whatever is nearest.
UPPER = (61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308,
         76, 184, 74, 73, 72, 11, 302, 303, 304, 408, 306, 62, 183, 42, 41, 38, 12, 268, 271, 272, 407, 292)
LOWER = (146, 91, 181, 84, 17, 314, 405, 321, 375, 95, 88, 178, 87, 14, 317, 402, 318, 324,
         77, 90, 180, 85, 16, 315, 404, 320, 307, 96, 89, 179, 86, 15, 316, 403, 319, 325)
LIPS = np.array(UPPER + LOWER)
STIFF_EYES, STIFF_MOUTH = 40.0, 150.0      # how much movement of the skin it takes to believe in an expression, brows and eyes / the rest
OWN = 60.0                                  # how much evidence it takes to change the usual strengths into those of this face
LATER = 0.12                                # seconds in which a small correction by a precise answer is worked in
UNSURE = 1.4                                # millimetres on the skin, all channels of a region together: two answers about the same face differ by this much


class Translator:
    """Which change of expression moves the mesh points in a given way."""

    def __init__(self, fitter: Fitter) -> None:
        head = fitter.head
        at = head.landmarks.vertices
        lip = lambda *names: np.any([head.group(n)[at] for n in names], axis=0)
        free = fitter.trust > 0.4
        self.pools = [(np.setdiff1d(np.arange(478), LIPS), np.flatnonzero(free)),
                      (np.array(UPPER), np.flatnonzero(free & lip("upper_lip", "upper_lip_region"))),
                      (np.array(LOWER), np.flatnonzero(free & lip("lower_lip", "lower_lip_region", "chin_region")))]
        self.stiff = np.full(head.num_expression, STIFF_MOUTH)
        self.regions = head.regions()
        for i, name in enumerate(head.expression_names[k] for k in head.kept):
            if "eye" in name:
                self.stiff[i] = STIFF_EYES
        self.weight = np.ones(478, np.float32)
        self.weight[LIPS] = 2.0

    def __call__(self, fitter: Fitter, shape: np.ndarray, mesh: np.ndarray, clear: np.ndarray) -> np.ndarray:
        """(E, 956): expression per millimetre of mesh movement (x right, y up). `shape` and `mesh` in head space."""
        basis = np.zeros((478, len(self.stiff), 2), np.float32)
        for mine, theirs in self.pools:
            d, i = closest(mesh[mine], shape[theirs], 3)
            w = 1 / (d + 0.001) ** 2 * (d.min(1) < 0.012)[:, None]
            w /= np.maximum(w.sum(1, keepdims=True), 1)
            basis[mine] = np.einsum("enkc,nk->nec", fitter.expr[:, theirs[i], :2], w.astype(np.float32)) * 1000
        basis *= ((clear > 0.3) * self.weight)[:, None, None]
        b = basis.transpose(1, 0, 2).reshape(len(self.stiff), -1).astype(np.float64)
        a = b @ b.T
        a[np.diag_indices_from(a)] += self.stiff
        return (np.linalg.solve(a, b) * np.repeat((clear > 0.3) * self.weight, 2)).astype(np.float32)


class Expression:
    def __init__(self, regions, effect: np.ndarray) -> None:
        self.regions, self.effect = regions, effect
        self.reset()

    def reset(self) -> None:
        n = len(self.effect)
        self.gain = np.eye(n)
        self.moved = np.zeros((n, n))                       # sums over pairs of answers: what the mesh said, and what was true
        self.meant = np.zeros((n, n))
        self.answer: np.ndarray | None = None
        self.owed = np.zeros(n)                             # correction still to be worked in
        self.now: np.ndarray | None = None
        self.said: dict[int, np.ndarray] = {}               # picture -> what the mesh said since the present answer
        self.t = 0.0

    def adopt(self, frame_id: int, answer: np.ndarray, said_now: np.ndarray | None) -> None:
        """A precise answer about picture `frame_id`. `said_now`: what the mesh says about the present picture since then."""
        if self.answer is not None and frame_id in self.said:
            z, y = self.said[frame_id], answer - self.answer
            self.moved = self.moved * 0.995 + np.outer(z, z)
            self.meant = self.meant * 0.995 + np.outer(y, z)
            for r in self.regions:
                at, eye = np.ix_(r, r), OWN * np.eye(len(r))
                self.gain[at] = np.linalg.solve(self.moved[at] + eye, (self.meant[at] + eye).T).T
        self.answer, self.said = answer.copy(), {}
        if self.now is not None and said_now is not None:
            off = self.now - (answer + self.gain @ said_now)
            for r in self.regions:                          # a clear contradiction counts at once; the usual scatter of the answers is averaged
                off[r] *= 1 - max(float(leave(np.linalg.norm(off[r] * self.effect[r]), 2 * UNSURE)), 0.0)
            self.owed = off
        else:
            self.owed = np.zeros_like(answer)

    def __call__(self, frame_id: int, said: np.ndarray, t: float) -> np.ndarray:
        self.said[frame_id] = said
        self.owed = self.owed * np.exp(-max(t - self.t, 0) / LATER)
        self.t = t
        self.now = np.clip(self.answer + self.gain @ said + self.owed, -5, 5)
        return self.now
