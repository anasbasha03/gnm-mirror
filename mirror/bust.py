"""Portrait geometry: the GNM head joined to a quiet shoulder surface, plus static render topology."""
from __future__ import annotations

import numpy as np

from .bridge import topology_id
from .fit import Fit
from .gnm import HEAD, LEFT_EYE, NECK, RIGHT_EYE, NUM_VERTICES, Head, fractional, rotation

ROWS = 16
PARTICLE_W = 1024          # texture width of the per-particle data
OVERBITE = 0.0013          # metres the upper front teeth cover the lower ones when the jaw is shut
SHUT, PARTED = 0.0036, 0.0066   # jaw opening below which the rows meet, and above which they are left alone
NECK_SHARE = 0.28          # part of the head turn carried by the neck; the rest is the head joint

# Particle materials, shared with shaders/core.glsl
SKIN, FEATURE, IRIS, SCLERA, TEETH, SHOULDER = range(6)


class VertexSum:
    """Area-weighted vertex normals with precomputed adjacency."""

    def __init__(self, triangles: np.ndarray, vertices: int) -> None:
        self.a, self.b, self.c = (np.ascontiguousarray(triangles[:, i]) for i in range(3))
        flat = triangles.ravel()
        order = np.argsort(flat, kind="stable")
        self.faces = (order // 3).astype(np.int32)
        self.used, self.starts = np.unique(flat[order], return_index=True)
        self.vertices = vertices

    def normals(self, v: np.ndarray) -> np.ndarray:
        a = np.take(v, self.a, 0)
        u, w = np.take(v, self.b, 0) - a, np.take(v, self.c, 0) - a
        n = np.empty_like(u)
        n[:, 0] = u[:, 1] * w[:, 2] - u[:, 2] * w[:, 1]
        n[:, 1] = u[:, 2] * w[:, 0] - u[:, 0] * w[:, 2]
        n[:, 2] = u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]
        total = np.add.reduceat(np.take(n, self.faces, 0), self.starts, axis=0)
        total /= np.maximum(np.sqrt(np.einsum("ij,ij->i", total, total)), 1e-12)[:, None]
        if len(self.used) == self.vertices:
            return total
        out = np.zeros_like(v)
        out[self.used] = total
        return out


class Bust:
    def __init__(self, head: Head) -> None:
        self.head = head
        self.loop = self._neck_loop()
        self.triangles = np.concatenate([head.triangles, self._shoulder_triangles()]).astype(np.int32)
        self.num_vertices = NUM_VERTICES + ROWS * len(self.loop)
        self.topology = topology_id(self.triangles)
        ring = head.template[self.loop]
        # lateral = 1 at the sides, 0 at the front and back
        a = np.arctan2(ring[:, 0], ring[:, 2] - ring[:, 2].mean())
        self._lateral = np.abs(np.sin(a))[None, :, None]
        self._side = np.sin(a)[None, :]
        self._front = np.cos(a)[None, :]
        self._summer = VertexSum(self.triangles, self.num_vertices)
        self._teeth()

    def _teeth(self) -> None:
        """Static data that keeps the rows of teeth free of gaps."""
        h, v = self.head, self.head.template
        teeth, upper = h.group("teeth"), h.group("upper_teeth_and_gums")
        self._lower = np.flatnonzero(h.group("lower_teeth_and_gums"))
        # One connected piece of mesh per tooth.
        label = np.where(teeth, np.arange(len(v)), -1)
        t = h.triangles[teeth[h.triangles].all(1)]
        while True:
            low = np.repeat(label[t].min(1), 3)
            new = label.copy()
            np.minimum.at(new, t.ravel(), low)
            if np.array_equal(new, label):
                break
            label = new
        pieces = [np.flatnonzero(label == k) for k in np.unique(label[teeth])]
        front = lambda row: [p for p in pieces if upper[p[0]] == row and abs(v[p, 0].mean()) < 0.010]
        edge = lambda p, sign: p[np.argsort(sign * v[p, 1])[:4]]
        self._upper_edge = np.concatenate([edge(p, 1) for p in front(True)])
        self._lower_edge = np.concatenate([edge(p, -1) for p in front(False)])
        # The model leaves 0.2-0.8 mm between neighbours; widen every tooth until they touch.
        self._wide = np.flatnonzero(teeth)
        offset = np.zeros_like(v)
        self._side_of_tooth = np.where(h.group("gums"), -1.0, 0.0).astype(np.float32)        # 0 middle ... 1 seam, -1 gum
        self._up_tooth = np.zeros(len(v), np.float32)                                        # 0 biting edge ... 1 root; + 2 in the lower row
        for row in (True, False):
            order = sorted((p for p in pieces if upper[p[0]] == row),
                           key=lambda p: np.arctan2(v[p, 0].mean(), v[p, 2].mean() - 0.075))
            for p in order:
                across = np.cross([0, 1, 0], v[p].mean(0) * [1, 0, 1] - [0, 0, 0.075])
                s = np.abs((v[p] - v[p].mean(0)) @ (across / np.linalg.norm(across)))
                self._side_of_tooth[p] = s / s.max()
                y = v[p, 1] if row else -v[p, 1]
                self._up_tooth[p] = (y - y.min()) / np.ptp(y) + (0 if row else 2)
            for a, b in zip(order, order[1:]):
                d = np.linalg.norm(v[a][:, None] - v[b][None], axis=2)
                along = (v[b].mean(0) - v[a].mean(0)) * [1, 0, 1]
                along /= np.linalg.norm(along)
                for piece, sign in ((a, 1), (b, -1)):
                    s = (v[piece] - v[piece].mean(0)) @ along * sign
                    offset[piece] += np.clip(s / s.max(), 0, 1)[:, None] * along * sign * (d.min() / 2 + 0.0003)
        self._widening = offset[self._wide].astype(np.float32)

    def bite(self, v: np.ndarray, neutral: np.ndarray, seen: float = 0.0) -> None:
        """Close the teeth. The rows of the fitted head only just touch, so the smallest jaw error shows as a dark slit.
        `seen`: how surely the picture itself shows closed teeth (see teeth.py)."""
        opening = float(neutral[self._lower_edge, 1].mean() - v[self._lower_edge, 1].mean())
        x = np.clip((opening - SHUT) / (PARTED - SHUT), 0, 1)
        shut = max(1 - x * x * (3 - 2 * x), seen)
        if shut > 0:
            rest = neutral[self._lower].copy()
            rest[:, 1] += neutral[self._upper_edge, 1].mean() - neutral[self._lower_edge, 1].mean() + OVERBITE
            v[self._lower] += (rest - v[self._lower]) * np.float32(shut)
        v[self._wide] += self._widening

    def _neck_loop(self) -> np.ndarray:
        t, v = self.head.triangles, self.head.template
        e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
        key = np.sort(e, axis=1)
        _, first, count = np.unique(key, axis=0, return_index=True, return_counts=True)
        edges = e[first[count == 1]]
        nxt = {int(a): int(b) for a, b in edges}
        rim = np.unique(edges)
        start = int(rim[np.argmin(v[rim, 1])])           # the lowest open edge is the neck base
        loop = [start]
        while nxt[loop[-1]] != start:
            loop.append(nxt[loop[-1]])
            if len(loop) > len(edges):
                raise ValueError("neck boundary is not a simple loop")
        return np.array(loop)

    def _shoulder_triangles(self) -> np.ndarray:
        """Boundary edges are reversed so the new faces keep the outward winding."""
        n = len(self.loop)
        rows = [self.loop] + [NUM_VERTICES + r * n + np.arange(n) for r in range(ROWS)]
        out = []
        for upper, lower in zip(rows, rows[1:]):
            u2, l2 = np.roll(upper, -1), np.roll(lower, -1)
            out += [np.stack([u2, upper, lower], 1), np.stack([u2, lower, l2], 1)]
        return np.concatenate(out)

    def shoulders(self, posed: np.ndarray, rest: np.ndarray) -> np.ndarray:
        """Rows that start on the (moving) neck edge and settle on a level, resting shoulder line."""
        ring, still = posed[self.loop], rest[self.loop]
        s = (np.arange(1, ROWS + 1) / ROWS)[:, None]
        centre = still.mean(0)
        reach = 1 - (1 - s) ** 1.6
        x = still[None, :, 0] * (1 - reach) + self._side * 0.235 * reach
        z = still[None, :, 2] * (1 - reach) + (centre[2] - 0.012 + self._front * 0.088) * reach
        fall = self._lateral[..., 0] * 0.052 + (1 - self._lateral[..., 0]) * 0.085
        y = still[None, :, 1] - fall * s ** 1.15
        out = np.stack([x, np.broadcast_to(y, x.shape), z], -1)
        follow = (1 - s[..., None]) ** 2.2
        return (out + follow * (ring - still)[None]).reshape(-1, 3)

    def normals(self, v: np.ndarray) -> np.ndarray:
        return self._summer.normals(v)

    def portrait(self, neutral: np.ndarray, joints: np.ndarray, fit: Fit,
                 offset: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Posed vertices and normals in metres. The neck root never rotates away from the shoulders."""
        r = np.tile(np.eye(3), (4, 1, 1))
        r[NECK] = fractional(fit.rotation, NECK_SHARE)
        r[HEAD] = r[NECK].T @ fit.rotation
        r[LEFT_EYE], r[RIGHT_EYE] = rotation([*fit.gaze[:2], 0]), rotation([*fit.gaze[2:], 0])
        shape = self.head.express(neutral, fit.expression)
        self.bite(shape, neutral, fit.bite)
        skin = self.head.pose(shape, joints, r)
        if offset is not None:                       # small natural sway, fading out toward the shoulders
            rise = np.clip((neutral[:, 1:2] - 0.08) / 0.12, 0, 1)
            skin = skin + rise * rise * (3 - 2 * rise) * np.asarray(offset, np.float32)
        v = np.concatenate([skin, self.shoulders(skin, neutral).astype(np.float32)]).astype(np.float32)
        return v, self.normals(v).astype(np.float32)

    # -- static render data -------------------------------------------------
    def occluder_triangles(self) -> np.ndarray:
        """Everything that hides particles. The clear corneas are left out so the irises stay visible."""
        cornea = np.zeros(self.num_vertices, bool)
        cornea[:NUM_VERTICES] = self.head.group("eye_exteriors")
        return self.triangles[~cornea[self.triangles].any(1)]

    def particles(self, count: int, seed: int = 7) -> dict[str, np.ndarray]:
        """Area-weighted, well-spread bindings that never change while the head moves.

        Any prefix of the arrays still covers the whole surface, so a smaller count is a
        uniformly thinner head.
        """
        h, t = self.head, self.triangles
        v = np.concatenate([h.template, self.shoulders(h.template, h.template)]).astype(np.float32)
        tri = v[t]
        area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2

        def mask(name):
            m = np.zeros(self.num_vertices, bool)
            m[:NUM_VERTICES] = h.group(name)
            return m[t].all(1)

        def near(vertices, radius):
            """Triangles within `radius` metres of a vertex set."""
            pts, mid = h.template[vertices][::2], tri.mean(1)
            d = np.full(len(mid), np.inf, np.float32)
            for p in pts:
                np.minimum(d, ((mid - p) ** 2).sum(1), out=d)
            return np.sqrt(d) < radius

        shoulder = t[:, 0] >= NUM_VERTICES
        shoulder |= t.max(1) >= NUM_VERTICES
        skin = mask("skin_exterior")
        lips = mask("upper_lip") | mask("lower_lip")
        irises, scleras, teeth, gums = mask("irises"), mask("scleras"), mask("teeth"), mask("gums")
        eyes = np.flatnonzero(h.group("irises"))
        lids = skin & near(eyes, 0.0125)
        ears = mask("ears")
        nose = mask("nose_region") & (tri.mean(1)[:, 1] < np.quantile(tri.mean(1)[mask("nose_region"), 1], 0.35))

        density = np.zeros(len(t), np.float32)
        density[skin] = 1.0
        rear = skin & (tri.mean(1)[:, 2] < -0.02)
        density[rear] = 0.6
        mid = tri.mean(1)
        density[skin & (mid[:, 2] > 0.045) & (mid[:, 1] > 0.185)] = 1.8      # the face itself carries the likeness
        density[ears] = 1.5
        density[lids] = 3.6
        density[lips] = 3.2
        density[nose] = 2.4
        density[scleras], density[irises], density[teeth] = 9.0, 12.0, 1.0
        density[scleras & (mid[:, 2] < h.template_joints[LEFT_EYE, 2] + 0.002)] = 0.3        # the back of the eyeball is never seen
        density[teeth & (np.abs(mid[:, 0]) < 0.028) & (self._outward(v) > 0)] = 10.0     # many fine grains: only then does each tooth read as one
        density[gums] = 2.2
        density[shoulder] = 0.55
        weight = area * density
        cdf = np.cumsum(weight / weight.sum())

        # Low-discrepancy sequence (R3, Roberts): spread evenly for every prefix length.
        g = 1.2207440846057596
        n = np.arange(1, count + 1, dtype=np.float64)
        # Even along the surface, random inside each triangle: no gaps and no visible lattice.
        u = np.random.default_rng(seed + 1).random((count, 3))
        u[:, 0] = (0.5 + n / g) % 1
        order = np.argsort(self._morton(tri.mean(1)), kind="stable")       # neighbours in the CDF are neighbours in space
        cdf = np.cumsum((weight / weight.sum())[order])
        chosen = order[np.minimum(np.searchsorted(cdf, u[:, 0] * cdf[-1]), len(order) - 1)]
        root = np.sqrt(u[:, 1])
        bary = np.stack([root * (1 - u[:, 2]), root * u[:, 2]], 1)         # weights of corners 1 and 2

        material = np.full(len(t), SKIN, np.int32)
        material[lids | lips | nose] = FEATURE
        material[irises], material[scleras], material[teeth | gums] = IRIS, SCLERA, TEETH
        material[shoulder] = SHOULDER
        cavity, late = self._relief(v)
        corner_w = np.column_stack([1 - bary.sum(1), bary])
        pick = lambda values: (values[t[chosen]] * corner_w).sum(1).astype(np.float32)
        # accent: radius inside the iris (0 pupil centre ... 1 rim), or closeness to the eyelid margin on skin
        accent = np.zeros(self.num_vertices, np.float32)
        for side in ("left_eye", "right_eye"):
            iris = np.flatnonzero(h.group(side) & h.group("irises"))
            pupil = v[np.flatnonzero(h.group(side) & h.group("pupils"))].mean(0)
            r = np.linalg.norm((v[iris] - pupil)[:, :2], axis=1)
            accent[iris] = r / r.max()
        white = v[np.flatnonzero(h.group("scleras") | h.group("irises"))]
        lid_vertices = np.unique(t[lids])
        gap = np.sqrt(((v[lid_vertices, None] - white[None]) ** 2).sum(-1)).min(1)
        accent[lid_vertices] = np.clip(1 - (gap - 0.0008) / 0.0022, 0, 1)
        bite = self._side_of_tooth != 0
        accent[:NUM_VERTICES][bite] = self._side_of_tooth[bite]
        whole = self._side_of_tooth > 0
        cavity[:NUM_VERTICES][whole] = self._up_tooth[whole]               # teeth have no hollows; the slot tells the height on the tooth
        gain = 1 / density[chosen]
        back = np.clip((np.abs(v[t[chosen], 0].mean(1)) - 0.009) / 0.017, 0, 1)
        gain[(teeth | gums)[chosen]] *= (1 - 0.70 * back)[(teeth | gums)[chosen]]            # the lips shade the side teeth
        rng = np.random.default_rng(seed)
        return dict(accent=pick(accent), cavity=pick(cavity), late=pick(late), triangle=chosen.astype(np.int32), corners=t[chosen].astype(np.int32),
                    bary=bary.astype(np.float32), material=material[chosen],
                    gain=gain.astype(np.float32), seed=rng.random(count, np.float32))

    def _outward(self, v: np.ndarray) -> np.ndarray:
        """How much each triangle faces away from the inside of the mouth."""
        t = self.triangles
        n = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
        return np.einsum("ij,ij->i", n, v[t].mean(1) * [1, 0, 1] - [0, 0, 0.075])

    def _relief(self, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Large-scale hollows (+) and ridges (-) of the rest surface, and the reveal order (0 nose ... 1 shoulders)."""
        t = self.triangles
        e = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1), axis=0)
        i, j = np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]])
        degree = np.maximum(np.bincount(i, minlength=len(v)), 1)[:, None]
        n = self.normals(v)

        def smooth(x, rounds):
            for _ in range(rounds):
                x = np.stack([np.bincount(i, x[j, k], len(v)) for k in range(x.shape[1])], 1) / degree
            return x

        broad = np.einsum("ij,ij->i", smooth(v.astype(np.float64), 55) - v, n) / 0.0036
        fine = np.einsum("ij,ij->i", smooth(v.astype(np.float64), 14) - v, n) / 0.0011
        plain = v[:NUM_VERTICES, 1] > 0.2                      # a plain convex skull counts as flat
        broad -= np.quantile(broad[:NUM_VERTICES][plain], 0.45)
        fine -= np.median(fine[:NUM_VERTICES][plain])
        cavity = smooth((0.45 * broad + 0.60 * fine)[:, None], 2)[:, 0]
        cavity[NUM_VERTICES:] = 0
        nose = v[np.argmax(v[:NUM_VERTICES, 2])]
        late = np.clip(np.linalg.norm(v - nose, axis=1) / 0.24, 0, 0.75)
        late = np.where(v[:, 1] < 0.17, np.maximum(late, np.clip(0.75 + (0.17 - v[:, 1]) / 0.2, 0, 1)), late)
        return np.clip(cavity, -1.5, 1.5).astype(np.float32), late.astype(np.float32)

    @staticmethod
    def _morton(p: np.ndarray) -> np.ndarray:
        q = ((p - p.min(0)) / np.ptp(p, axis=0).max() * 1023).astype(np.uint64)
        code = np.zeros(len(p), np.uint64)
        for bit in range(10):
            for axis in range(3):
                code |= ((q[:, axis] >> np.uint64(bit)) & np.uint64(1)) << np.uint64(3 * bit + axis)
        return code


def bindings(bust: Bust, surface: int, free: int) -> dict[str, np.ndarray]:
    """Static per-particle textures. Free dust is bound to spots it may break away from."""
    a, b = bust.particles(surface), bust.particles(free * 2, seed=11)
    keep = np.flatnonzero(b["material"] <= FEATURE)[:free]         # from skin only: no dust inside the mouth or on the eyes
    keep = np.resize(keep, free)
    total = surface + free
    rows = -(-total // PARTICLE_W)
    out = {k: np.zeros((rows * PARTICLE_W, 4), np.float32) for k in "abc"}
    # Neighbours in memory are neighbours on the mesh: about halves the cost of the mesh lookups.
    for start, p, pick in ((0, a, np.argsort(a["corners"].min(1), kind="stable")),
                           (surface, b, keep[np.argsort(b["corners"][keep].min(1), kind="stable")])):
        n = len(p["seed"][pick])
        at = slice(start, start + n)
        out["a"][at] = np.column_stack([p["corners"][pick], p["material"][pick]])
        out["b"][at] = np.column_stack([p["bary"][pick], p["gain"][pick], p["seed"][pick]])
        out["c"][at, :3] = np.column_stack([p["cavity"][pick], p["accent"][pick], p["late"][pick]])
    return {k: v.reshape(rows, PARTICLE_W, 4) for k, v in out.items()}
