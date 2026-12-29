# Lives in the `driver` text DAT. One bridge read per frame, shared by every Script TOP.
import sys

root = me.parent().fetch("root")
if root not in sys.path:
    sys.path.insert(0, root)
import numpy as np
from mirror import bridge
from mirror.follow import Follower
from mirror.relief import decode

COMP = me.parent()
STATIC = np.load(root + "/build/td_static.npz")
MESH_ROWS = int(STATIC["mesh_rows"])
CLEAR = np.zeros((MESH_ROWS, 256, 4), np.float32)
memory = dict(follower=None, last=None, start=None, primed=False)
data = dict(mesh_p=CLEAR.copy(), mesh_n=CLEAR.copy(), mesh_old=CLEAR.copy(),
            bind_a=STATIC["bind_a"], bind_b=STATIC["bind_b"], bind_c=STATIC["bind_c"], camera_view=None)


def pack(xyz):
    out = CLEAR.copy()
    flat = out.reshape(-1, 4)
    flat[:len(xyz), :3], flat[:len(xyz), 3] = xyz, 1
    return out


def update():
    if memory["follower"] is None:
        memory["follower"] = Follower(int(STATIC["topology"]))
    f, t = memory["follower"], bridge.now()
    memory["start"] = memory["start"] or t
    dt = min(max(t - (memory["last"] or t), 0.001), 0.05)
    memory["last"] = t
    f.update(t)
    c = f.reader.control
    c["renderer_beat"], c["present_fps"] = t, project.cookRate if not memory["primed"] else 1 / dt
    if f.positions is not None:
        new = pack(f.positions)
        data["mesh_old"] = new if f.fresh else data["mesh_p"]
        data["mesh_p"], data["mesh_n"] = new, pack(f.normals)
        f.fresh = False
    else:
        data["mesh_p"] = data["mesh_n"] = data["mesh_old"] = CLEAR
    if f.relief_new:
        extra = data["bind_c"].reshape(-1, 4)
        extra[:, 3] = 0
        if f.relief is not None:
            extra[:len(f.relief), 3] = decode(f.relief)
        f.relief_new = False
        COMP.op("bind_c").cook(force=True)
    image = f.reader.image()
    if image is not None:
        rgba = np.full((*image.shape[:2], 4), 255, np.uint8)
        rgba[..., :3] = image[::-1]
        data["camera_view"] = rgba
        COMP.op("camera_view").cook(force=True)
    side = -1.0 if int(c["mirror"][0]) else 1.0
    COMP.store("clock", [t - memory["start"] + 20, dt if memory["primed"] else 0.0, f.gather, f.release, side,
                         float(f.positions is not None), float(f.soft), 0.0])
    memory["primed"] = True
    for name in ("mesh_p", "mesh_n", "mesh_old"):
        COMP.op(name).cook(force=True)


def cook(script_top):
    a = data.get(script_top.name)
    if a is not None:
        script_top.copyNumpyArray(a if a.dtype == np.uint8 else np.ascontiguousarray(a, np.float32))


def static_mesh(sop):
    """Posed in the vertex shader; each point only carries its own index in P.x."""
    sop.clear()
    triangles = STATIC["triangles"]
    points = [None] * int(STATIC["vertices"])
    for i in range(len(points)):
        p = sop.appendPoint()
        p.x, p.y, p.z = float(i), 0.0, 0.0
        points[i] = p
    for a, b, c in triangles.tolist():
        poly = sop.appendPoly(3, closed=True, addPoints=False)
        poly[0].point, poly[1].point, poly[2].point = points[a], points[b], points[c]


def key(name):
    f = memory["follower"]
    if f is None:
        return
    c = f.reader.control
    if name in ("space", " "):
        c["start"] += 1
    elif name == "r":
        c["reset"] += 1
    elif name == "d":
        c["diagnostics"] ^= 1
    elif name == "m":
        c["mirror"] ^= 1
    elif name == "f":
        COMP.op("window_audience").par.winopen.pulse()
    elif name == "esc":
        COMP.op("window_audience").par.winclose.pulse()
    elif name == "q":
        close()
        project.quit(force=True)


def close():
    if memory["follower"] is not None:
        memory["follower"].reader.control["quit"] += 1
        memory["follower"].close()
        memory["follower"] = None
