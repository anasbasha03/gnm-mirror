"""Local shared-memory bridge between the tracker process and any renderer.

Only the standard library and NumPy are used, so TouchDesigner's bundled Python can
import this file directly. Nothing here touches disk or the network.

Layout (little endian, offsets in bytes)
    0      GLOBAL header, 256 bytes
    256    CONTROL block, 256 bytes, written by the renderer
    512    3 mesh slots   = 256-byte slot header + float32 positions (V,3) + float32 normals (V,3)
    ...    2 image slots  = 256-byte slot header + uint8 RGB (H,W,3), top row first
    ...    2 relief slots = 256-byte slot header + uint8 per surface particle (see likeness.py)

Units are metres. Axes are +x image right (camera not mirrored), +y up, +z toward the
viewer. The origin is the GNM model origin with the neck joint held near its rest position.

Publication is a sequence lock per slot: `begin` is raised, the payload is copied, then
`end` is set equal to `begin`. A reader copies to private memory and accepts the copy only
if both numbers match before and after. Readers never block the tracker.
"""
from __future__ import annotations

import mmap
import os
import sys
import time
import zlib
from dataclasses import dataclass, field

import numpy as np

NAME = os.environ.get("GNM_MIRROR_BRIDGE") or ("Local\\gnm_mirror_v1" if sys.platform == "win32" else "gnm_mirror_v1")      # another name for tests beside an open program
MAGIC = 0x4D4D4E47          # 'GNMM'
SCHEMA = 2
MESH_SLOTS = 3
IMAGE_SLOTS = 2
RELIEF_SLOTS = 2
BLOCK = 256
MAX_VERTICES = 20480
IMAGE_W, IMAGE_H = 960, 540
MAX_PARTICLES = 1 << 20

GLOBAL = np.dtype([
    ("magic", "<u4"), ("schema", "<u4"), ("total_size", "<u8"), ("max_vertices", "<u4"),
    ("image_w", "<u4"), ("image_h", "<u4"), ("tracker_pid", "<u4"),
    ("heartbeat", "<f8"),       # time.perf_counter() seconds, shared by all processes
    ("mesh_latest", "<i4"), ("image_latest", "<i4"), ("relief_latest", "<i4"), ("spare", "<i4"),
    ("state", "<u4"), ("progress", "<u4"), ("session", "<u4"),
    ("hint", "<u4"),            # what the participant should do: number in session.HINTS, 0 = nothing
    ("state_since", "<f8"),     # when `state` was entered
])
SLOT = np.dtype([
    ("begin", "<u8"), ("end", "<u8"), ("session", "<u4"), ("valid", "<u4"),
    ("sequence", "<u8"), ("captured", "<f8"), ("published", "<f8"),
    ("topology", "<u4"), ("vertices", "<u4"), ("payload", "<u8"), ("header_crc", "<u4"), ("pad", "<u4"),
])
CONTROL = np.dtype([
    ("start", "<u4"), ("reset", "<u4"), ("quit", "<u4"),        # counters: a change is one request
    ("mirror", "<u4"), ("diagnostics", "<u4"), ("pad", "<u4"),
    ("present_fps", "<f8"), ("age_median_ms", "<f8"), ("age_p95_ms", "<f8"), ("renderer_beat", "<f8"),
])
MESH_STRIDE = BLOCK + MAX_VERTICES * 24
IMAGE_STRIDE = BLOCK + IMAGE_W * IMAGE_H * 3
MESH_AT = 2 * BLOCK
IMAGE_AT = MESH_AT + MESH_SLOTS * MESH_STRIDE
RELIEF_STRIDE = BLOCK + MAX_PARTICLES
RELIEF_AT = IMAGE_AT + IMAGE_SLOTS * IMAGE_STRIDE
TOTAL = RELIEF_AT + RELIEF_SLOTS * RELIEF_STRIDE

now = time.perf_counter


def topology_id(triangles: np.ndarray) -> int:
    return zlib.crc32(np.ascontiguousarray(triangles, "<i4").tobytes()) & 0xFFFFFFFF


def _header_crc(h) -> int:
    key = (int(h["session"]), int(h["valid"]), int(h["sequence"]), float(h["captured"]),
           int(h["topology"]), int(h["vertices"]), int(h["payload"]))
    return zlib.crc32(repr(key).encode())


class _Map:
    def __init__(self, name: str = NAME) -> None:
        if sys.platform == "win32":
            self._mm = mmap.mmap(-1, TOTAL, tagname=name)
        else:
            from multiprocessing import shared_memory
            try:
                self._shm = shared_memory.SharedMemory(name, create=True, size=TOTAL)
            except FileExistsError:
                self._shm = shared_memory.SharedMemory(name)
            self._mm = self._shm.buf
        self._views: list = []
        self.info = self._view(GLOBAL, 0)
        self.control = self._view(CONTROL, BLOCK)

    def _view(self, dtype, offset, count=1):
        a = np.frombuffer(self._mm, dtype, count, offset)
        self._views.append(a)
        return a

    def close(self) -> None:
        self.info = self.control = None
        self.__dict__.pop("_slots", None)
        self.__dict__.pop("_images", None)
        self.__dict__.pop("_reliefs", None)
        self._views.clear()
        try:
            self._mm.close() if sys.platform == "win32" else self._shm.close()
        except BufferError:
            pass                       # a caller still holds a view; the OS frees it at exit


class Writer(_Map):
    """Tracker side. Attaching again after a crash reuses the same mapping."""

    def __init__(self, name: str = NAME) -> None:
        import os
        import threading
        super().__init__(name)
        self._lock = threading.Lock()                       # mesh and picture come from different threads
        self._slots = [(self._view(SLOT, MESH_AT + i * MESH_STRIDE),
                        self._view("<f4", MESH_AT + i * MESH_STRIDE + BLOCK, MAX_VERTICES * 6))
                       for i in range(MESH_SLOTS)]
        self._images = [(self._view(SLOT, IMAGE_AT + i * IMAGE_STRIDE),
                         self._view("u1", IMAGE_AT + i * IMAGE_STRIDE + BLOCK, IMAGE_W * IMAGE_H * 3))
                        for i in range(IMAGE_SLOTS)]
        self._reliefs = [(self._view(SLOT, RELIEF_AT + i * RELIEF_STRIDE),
                          self._view("u1", RELIEF_AT + i * RELIEF_STRIDE + BLOCK, MAX_PARTICLES))
                         for i in range(RELIEF_SLOTS)]
        g = self.info
        self._sequence = 0
        g["magic"] = 0
        for h, _ in self._slots + self._images + self._reliefs:
            h["begin"] = h["end"] = 0
        g["schema"], g["total_size"], g["max_vertices"] = SCHEMA, TOTAL, MAX_VERTICES
        g["image_w"], g["image_h"], g["tracker_pid"] = IMAGE_W, IMAGE_H, os.getpid()
        g["mesh_latest"] = g["image_latest"] = g["relief_latest"] = -1
        g["state"] = g["progress"] = g["session"] = 0
        g["heartbeat"] = now()
        g["magic"] = MAGIC

    def _publish(self, slots, latest: str, parts, session, captured, topology, vertices, payload, valid):
        i = (int(self.info[latest][0]) + 1) % len(slots)
        h, data = slots[i]
        with self._lock:
            self._sequence += 1
            sequence = self._sequence
        h["begin"] = sequence
        at = 0
        for part in parts:
            flat = part.reshape(-1)
            data[at:at + flat.size] = flat
            at += flat.size
        h["session"], h["valid"], h["sequence"] = session, valid, sequence
        h["captured"], h["published"] = captured, now()
        h["topology"], h["vertices"], h["payload"] = topology, vertices, payload
        h["header_crc"] = _header_crc(h[0])
        h["end"] = sequence
        self.info[latest] = i

    def mesh(self, positions, normals, session: int, captured: float, topology: int) -> None:
        n = len(positions)
        if n > MAX_VERTICES or positions.shape != (n, 3) or normals.shape != (n, 3):
            raise ValueError("mesh does not fit the bridge layout")
        self._publish(self._slots, "mesh_latest", (positions, normals), session, captured, topology, n, n * 24, 1)

    def image(self, rgb, session: int, captured: float) -> None:
        if rgb.shape != (IMAGE_H, IMAGE_W, 3):
            raise ValueError("preview has the wrong size")
        self._publish(self._images, "image_latest", (rgb,), session, captured, 0, 0, rgb.size, 1)

    def relief(self, values: np.ndarray, session: int, captured: float) -> None:
        """Light and dark of the participant's skin, one byte per surface particle."""
        if values.dtype != np.uint8 or values.ndim != 1 or len(values) > MAX_PARTICLES:
            raise ValueError("relief does not fit the bridge layout")
        self._publish(self._reliefs, "relief_latest", (values,), session, captured, 0, len(values), len(values), 1)

    def erase_relief(self) -> None:
        """Nothing about a participant's face outlives the session."""
        self.info["relief_latest"] = -1
        for h, data in self._reliefs:
            h["begin"] = h["end"] = 0
            data[:] = 0

    def status(self, state: int, progress: int, session: int, since: float, hint: int = 0) -> None:
        g = self.info
        g["state"], g["progress"], g["session"], g["state_since"], g["hint"] = state, progress, session, since, hint
        g["heartbeat"] = now()


@dataclass
class Mesh:
    positions: np.ndarray
    normals: np.ndarray
    session: int
    sequence: int
    captured: float
    published: float


@dataclass
class Status:
    alive: bool
    state: int = 0
    progress: int = 0
    session: int = 0
    since: float = 0.0
    hint: int = 0


class Reader(_Map):
    """Renderer side. Every method returns immediately; None means "keep the last intact frame"."""

    def __init__(self, topology: int, name: str = NAME) -> None:
        super().__init__(name)
        self.topology = topology
        self.rejected: dict[str, int] = {}
        self._mesh_seq = self._image_seq = self._relief_seq = 0
        self._pid = -1

    def _reject(self, why: str):
        self.rejected[why] = self.rejected.get(why, 0) + 1
        return None

    def compatible(self) -> bool:
        g = self.info[0]
        return (int(g["magic"]) == MAGIC and int(g["schema"]) == SCHEMA and int(g["total_size"]) == TOTAL
                and int(g["max_vertices"]) == MAX_VERTICES)

    def status(self, stale_after: float = 1.0) -> Status:
        if not self.compatible():
            return Status(False)
        g = self.info[0]
        if int(g["tracker_pid"]) != self._pid:              # tracker restarted: sequences begin again
            self._pid = int(g["tracker_pid"])
            self._mesh_seq = self._image_seq = self._relief_seq = 0
        return Status(now() - float(g["heartbeat"]) < stale_after, int(g["state"]), int(g["progress"]),
                      int(g["session"]), float(g["state_since"]), int(g["hint"]))

    def _copy(self, base: int, stride: int, count: int, latest: str, after: int, dtype, limit: int):
        if not self.compatible():
            return None
        i = int(self.info[latest][0])
        if not 0 <= i < count:
            return None
        at = base + i * stride
        h = np.frombuffer(self._mm, SLOT, 1, at)[0].copy()
        if h["sequence"] == after and h["begin"] == h["end"]:
            return None
        if h["begin"] != h["end"]:
            return self._reject("partial")
        if int(h["header_crc"]) != _header_crc(h):
            return self._reject("header")
        size = int(h["payload"])
        if size > limit:
            return self._reject("size")
        data = np.frombuffer(self._mm, "u1", size, at + BLOCK).copy()
        again = np.frombuffer(self._mm, SLOT, 1, at)[0].copy()
        if again["begin"] != h["begin"] or again["end"] != h["end"]:
            return self._reject("partial")
        return h, data.view(dtype)

    def mesh(self) -> Mesh | None:
        got = self._copy(MESH_AT, MESH_STRIDE, MESH_SLOTS, "mesh_latest", self._mesh_seq, "<f4", MAX_VERTICES * 24)
        if got is None:
            return None
        h, data = got
        n = int(h["vertices"])
        if int(h["topology"]) != self.topology or data.size != n * 6:
            return self._reject("topology")
        if int(h["session"]) != int(self.info["session"][0]):
            return self._reject("session")
        if not np.isfinite(data).all():
            return self._reject("nonfinite")
        self._mesh_seq = int(h["sequence"])
        data = data.reshape(2, n, 3)
        return Mesh(data[0], data[1], int(h["session"]), self._mesh_seq, float(h["captured"]), float(h["published"]))

    def newer(self) -> bool:
        i = int(self.info["mesh_latest"][0])
        if not 0 <= i < MESH_SLOTS:
            return False
        h = np.frombuffer(self._mm, SLOT, 1, MESH_AT + i * MESH_STRIDE)[0]
        return bool(h["begin"] == h["end"] and int(h["sequence"]) != self._mesh_seq)

    def image(self) -> np.ndarray | None:
        got = self._copy(IMAGE_AT, IMAGE_STRIDE, IMAGE_SLOTS, "image_latest", self._image_seq, "u1",
                         IMAGE_W * IMAGE_H * 3)
        if got is None or got[1].size != IMAGE_W * IMAGE_H * 3:
            return None
        self._image_seq = int(got[0]["sequence"])
        return got[1].reshape(IMAGE_H, IMAGE_W, 3)

    def relief(self) -> np.ndarray | None:
        """A new skin relief of the current session, once."""
        got = self._copy(RELIEF_AT, RELIEF_STRIDE, RELIEF_SLOTS, "relief_latest", self._relief_seq, "u1", MAX_PARTICLES)
        if got is None or int(got[0]["session"]) != int(self.info["session"][0]):
            return None
        self._relief_seq = int(got[0]["sequence"])
        return got[1]
