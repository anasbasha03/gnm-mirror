"""Google GNM Head v4 in plain NumPy: identity, expression, joints, skinning, normals.

Same maths as google/GNM `gnm_xnp.GNM.__call__` (template + linear bases + pose
correctives + linear blend skinning over neck, head, left eye, right eye), reduced to
what a real-time loop needs. Units are metres; +x is the subject's left, +y up, +z out
of the face.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from .assets import path_of

NECK, HEAD, LEFT_EYE, RIGHT_EYE = range(4)
NUM_VERTICES = 17821
NUM_TRIANGLES = 35324


def rotation(rvec: np.ndarray) -> np.ndarray:
    """Axis-angle to matrix."""
    x, y, z = (float(v) for v in rvec)
    a = float(np.sqrt(x * x + y * y + z * z))
    if a < 1e-9:
        return np.eye(3)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]]) / a
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * (k @ k)


def log_rotation(r: np.ndarray) -> np.ndarray:
    """Matrix to axis-angle (rotations below 180 degrees)."""
    c = np.clip((np.trace(r) - 1) / 2, -1, 1)
    a = float(np.arccos(c))
    v = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    if a < 1e-6:
        return v / 2
    return v * a / (2 * np.sin(a))


def fractional(r: np.ndarray, amount: float) -> np.ndarray:
    return rotation(log_rotation(r) * amount)


@dataclass
class Landmarks:
    """The 729 GLR points, each one exactly one GNM vertex."""
    vertices: np.ndarray      # (729,) vertex index
    links: np.ndarray         # (L, 2) landmark index pairs


def load_landmarks() -> Landmarks:
    meta = json.loads(path_of("glr_small.json").read_text(encoding="utf-8"))
    head = meta["signatures"][0]["tasks"][0]["landmarks"]
    links = np.array([[c["first"], c["second"]] for c in head["connectivity"]], np.int32)
    return Landmarks(np.array(head["landmark_indices"], np.int32), links)


class Head:
    """The model plus a truncated expression basis used for live fitting."""

    # PCA components kept per region: enough for lips, lids and brows, small enough for a CPU.
    KEEP = {"left_eye_region": 28, "right_eye_region": 28, "lower_face_region": 60, "tongue": 8}

    def __init__(self) -> None:
        d = np.load(path_of("gnm_head.npz"))
        self.template = d["template_vertex_positions"]
        self.template_joints = d["template_joint_positions"]
        self.identity_basis = d["vertex_identity_basis"].reshape(253, -1)
        self.identity_joints = d["joint_identity_basis"]
        self.triangles = d["triangles"]
        self.weights = d["skinning_weights"].T.copy()                     # (V, 4)
        self.correctives = d["pose_correctives_regressor"]
        self.groups = {str(n): w for n, w in zip(d["vertex_group_names"], d["vertex_groups"])}
        self.expression_names = [str(n) for n in d["expression_names"]]
        basis = d["expression_basis"]
        kept = []
        for i, name in enumerate(self.expression_names):
            region, _, number = name.rpartition("_")
            if region not in self.KEEP or not number.isdigit() or int(number) < self.KEEP[region]:
                kept.append(i)
        self.kept = np.array(kept)
        self.expression_basis = basis[self.kept].reshape(len(kept), -1).copy()
        self.landmarks = load_landmarks()
        self._validate()
        self._corners = self.triangles.ravel()
        self._has_correctives = bool(np.abs(self.correctives).max() > 1e-7)       # all zero in v4.0
        self._patches = self._expression_patches()
        self._partial = [(j, np.flatnonzero(self.weights[:, j] > 0)) for j in (NECK, LEFT_EYE, RIGHT_EYE)]

    @property
    def num_expression(self) -> int:
        return len(self.kept)

    def _validate(self) -> None:
        t = self.triangles
        if self.template.shape != (NUM_VERTICES, 3) or t.shape != (NUM_TRIANGLES, 3):
            raise ValueError(f"unexpected GNM topology {self.template.shape} {t.shape}")
        if t.min() < 0 or t.max() >= NUM_VERTICES or self.landmarks.vertices.max() >= NUM_VERTICES:
            raise ValueError("GNM indices out of range")
        if not np.allclose(self.weights.sum(1), 1, atol=1e-3):
            raise ValueError("GNM skinning weights do not sum to one")
        if not all(np.isfinite(a).all() for a in (self.template, self.weights, self.expression_basis)):
            raise ValueError("GNM contains non-finite values")

    def group(self, name: str) -> np.ndarray:
        return self.groups[name] > 0.5

    def _expression_patches(self) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Each facial region moves only its own patch of vertices: (coefficients, vertices, dense block)."""
        basis = self.expression_basis.reshape(len(self.kept), -1, 3)
        reach = np.abs(basis).max(2) > 1e-6
        regions: dict[str, list[int]] = {}
        for row, i in enumerate(self.kept):
            regions.setdefault(self.expression_names[i].rpartition("_")[0], []).append(row)
        out = []
        for rows in regions.values():
            vertices = np.flatnonzero(reach[rows].any(0))
            if len(vertices):
                out.append((np.array(rows), vertices, np.ascontiguousarray(basis[np.ix_(rows, vertices)].reshape(len(rows), -1))))
        return out

    # -- evaluation ---------------------------------------------------------
    def neutral(self, identity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Bind-pose vertices and joints of one person."""
        identity = np.asarray(identity, np.float32)
        n = len(identity)
        v = self.template + (identity @ self.identity_basis[:n]).reshape(-1, 3)
        j = self.template_joints + np.tensordot(identity, self.identity_joints[:n], 1)
        return v, j

    def pose(self, vertices: np.ndarray, joints: np.ndarray, rotations: np.ndarray,
             translation: np.ndarray | None = None) -> np.ndarray:
        """Correctives and skinning. `rotations` is (4, 3, 3), each local to its parent."""
        if self._has_correctives:
            feat = (np.asarray(rotations) - np.eye(3)).reshape(-1).astype(np.float32)
            vertices = vertices + (feat @ self.correctives).reshape(-1, 3)
        r_n = rotations[NECK]
        t_n = joints[NECK] + (0 if translation is None else translation)
        r_h = r_n @ rotations[HEAD]
        t_h = t_n + r_n @ (joints[HEAD] - joints[NECK])
        world = [(r_n, t_n), (r_h, t_h)]
        for e in (LEFT_EYE, RIGHT_EYE):
            world.append((r_h @ rotations[e], t_h + r_h @ (joints[e] - joints[HEAD])))
        move = lambda v, i: v @ world[i][0].T.astype(np.float32) + (world[i][1] - world[i][0] @ joints[i]).astype(np.float32)
        whole = move(vertices, HEAD)                       # most of the head follows one joint only
        out = whole.copy()
        for i, some in self._partial:
            out[some] += self.weights[some, i:i + 1] * (move(vertices[some], i) - whole[some])
        return out

    def effect(self) -> np.ndarray:
        """How far one unit of each expression coefficient moves the skin at most, in millimetres."""
        return np.linalg.norm(self.expression_basis.reshape(self.num_expression, -1, 3), axis=2).max(1) * 1000

    def regions(self) -> list[np.ndarray]:
        """The expression coefficients of each facial region."""
        return [np.asarray(rows) for rows, _, _ in self._patches]

    def express(self, neutral: np.ndarray, expression: np.ndarray) -> np.ndarray:
        out = np.array(neutral, np.float32)
        expression = np.asarray(expression, np.float32)
        for rows, vertices, block in self._patches:
            out[vertices] += (expression[rows] @ block).reshape(-1, 3)
        return out

    def full_expression(self, expression: np.ndarray) -> np.ndarray:
        """Kept coefficients placed back in the 383-value layout."""
        out = np.zeros(383, np.float32)
        out[self.kept] = expression
        return out

    def normals(self, vertices: np.ndarray) -> np.ndarray:
        t = self.triangles
        a, b, c = vertices[t[:, 0]], vertices[t[:, 1]], vertices[t[:, 2]]
        u, w = b - a, c - a
        n = np.empty_like(u)
        n[:, 0] = u[:, 1] * w[:, 2] - u[:, 2] * w[:, 1]
        n[:, 1] = u[:, 2] * w[:, 0] - u[:, 0] * w[:, 2]
        n[:, 2] = u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]
        out = np.empty_like(vertices)
        for k in range(3):
            out[:, k] = np.bincount(self._corners, np.repeat(n[:, k], 3), len(vertices))
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
        return out
