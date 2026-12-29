"""Shader compilation, the particle phases on the GPU, and a dry run of the TouchDesigner builder."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "touchdesigner"))
moderngl = pytest.importorskip("moderngl")

from mirror import config, scene
from mirror.fit import Camera
from mirror.sources import Performer

CFG = {**config.DEFAULTS["render"], "width": 640, "height": 360, "surface_particles": 65536, "free_particles": 8192}


@pytest.fixture(scope="module")
def ctx():
    try:
        return moderngl.create_standalone_context(require=330)
    except Exception as exc:
        pytest.skip(f"no OpenGL 3.3: {exc}")


@pytest.fixture(scope="module")
def stage(ctx, head, bust):
    who = Performer(head, Camera.from_fov(1280, 720, 60), seed=3)
    return scene.Scene(ctx, bust, CFG), who, bust


def particles(s):
    tex = s.state[s.now][0]
    return np.frombuffer(tex.read(), "f4").reshape(-1, 4)[:s.surface]


def test_phases(stage):
    s, who, bust = stage
    pose = lambda **k: bust.portrait(who.neutral, who.joints, who.pose_fit(**k))
    t, dt = 5.0, 1 / 30
    for _ in range(40):
        t += dt
        s.step(t, dt, -1, 9)
    s.draw(t, -1)
    cloud = s.image().astype(int)
    assert cloud.max() > 60 and np.median(cloud) < 40
    free = particles(s).copy()
    assert np.isfinite(free).all() and (free[:, 3] == 0).all()

    v, n = pose()
    s.set_mesh(v, n, True)
    before = particles(s)[:, :3].copy()
    seen = []
    for i in range(1, 46):
        t += dt
        s.set_mesh(*pose(yaw=i * 0.8), False)                      # the target keeps moving during the reveal
        s.step(t, dt, i * dt, -1)
        now = particles(s)[:, :3].copy()
        seen.append(np.percentile(np.linalg.norm(now - before, axis=1), 99))
        before = now
    assert max(seen) < 0.09                                        # particles travel, they never jump
    locked = particles(s)
    assert (locked[:, 3] > 0.9999).all()
    # settled on the current surface
    v, _ = pose(yaw=45 * 0.8)
    bind = np.frombuffer(s.bind[0].read(), "f4").reshape(-1, 4)[:s.surface]
    bary = np.frombuffer(s.bind[1].read(), "f4").reshape(-1, 4)[:s.surface]
    c = v[bind[:, :3].astype(int)]
    w = np.column_stack([1 - bary[:, 0] - bary[:, 1], bary[:, :2]])
    assert np.linalg.norm(locked[:, :3] - (c * w[..., None]).sum(1), axis=1).max() < 6e-4

    for i in range(20):                                            # settled phase: surface texture is left alone
        t += dt
        s.set_mesh(*pose(yaw=36 - i), False)
        s.step(t, dt, 2 + i * dt, -1)
    v, _ = pose(yaw=17)
    s.step(t + dt, dt, -1, dt)                                     # interruption starts from what was on screen
    start = particles(s)[:, :3]
    c = v[bind[:, :3].astype(int)]
    assert np.percentile(np.linalg.norm(start - (c * w[..., None]).sum(1), axis=1), 99) < 0.02
    for i in range(20):
        t += dt
        s.step(t, dt, -1, i * dt)
    away = np.linalg.norm(particles(s)[:, :3] - (c * w[..., None]).sum(1), axis=1)
    assert np.median(away) > 0.02 and (particles(s)[:, 3] < 0.05).mean() > 0.95


def test_no_xray(stage):
    """In profile the head hides the far iris; from the front both irises are drawn."""
    s, who, bust = stage
    def irises(yaw):
        v, n = bust.portrait(who.neutral, who.joints, who.pose_fit(yaw=yaw))
        s.set_mesh(v, n, True)
        s.draw(1.0, 9.0)
        depth = np.frombuffer(s.depth_tex.read(), "f4").reshape(s.size[1], s.size[0])
        shown = []
        for side in ("left_eye", "right_eye"):
            p = v[np.flatnonzero(bust.head.group(side) & bust.head.group("irises"))]
            e = p @ s.view[:3, :3].T + s.view[:3, 3]
            c = np.column_stack([e, np.ones(len(e))]) @ s.proj.T
            uv = c[:, :2] / c[:, 3:] * [-0.5, 0.5] + 0.5
            px = (uv * s.size).astype(int)
            shown.append((-e[:, 2] - depth[px[:, 1], px[:, 0]] < 0.0025).mean())
        return shown
    front, side = irises(0), irises(80)
    assert min(front) > 0.4 and side[0] < 0.02 and side[1] > 0.3


STUBS = """#version 330
in vec3 P;
vec3 TDPos() { return P; }
int TDInstanceID() { return gl_InstanceID; }
vec4 TDWorldToProj(vec4 v) { return v; }
"""
PIXEL = "#version 330\nvoid TDCheckDiscard() {}\nvec4 TDOutputSwizzle(vec4 c) { return c; }\n"
TOP = "#version 330\nin vec3 vUV;\nuniform sampler2D sTD2DInputs[8];\n"
TOP_VERTEX = "#version 330\nout vec3 vUV;\nvoid main() { vUV = vec3((gl_VertexID << 1) & 2, gl_VertexID & 2, 0); gl_Position = vec4(vUV.xy * 2.0 - 1.0, 0, 1); }"


def test_touchdesigner_shader_text_compiles(ctx):
    import hosts
    hosts.set_camera(np.eye(4, dtype=np.float32), scene.perspective(20, 16 / 9))
    for position in ("P", "TDPos()"):
        ctx.program(vertex_shader=STUBS + hosts.points_vertex(position), fragment_shader=PIXEL + hosts.points_pixel())
        ctx.program(vertex_shader=STUBS + hosts.depth_vertex(position), fragment_shader=PIXEL + hosts.depth_pixel())
    ctx.program(vertex_shader=TOP_VERTEX, fragment_shader=TOP + hosts.simulate())
    for name in ("down", "up", "final"):
        ctx.program(vertex_shader=TOP_VERTEX, fragment_shader=TOP + hosts.post(name))


class Par:
    def __init__(self): object.__setattr__(self, "values", {})
    def __getattr__(self, name):
        if name.startswith("__"): raise AttributeError(name)
        return self.values.setdefault(name, type("P", (), {"val": None, "expr": None, "pulse": lambda s: None})())


class Op:
    """Just enough of a TouchDesigner operator to execute the builder's Python."""
    def __init__(self, kind, name, parent=None):
        self.kind, self.name, self._parent, self.children, self.par = kind, name, parent, [], Par()
        self.storage, self.text, self.inputs = {}, "", {}
        self.inputConnectors = [type("C", (), {"connect": lambda s, o, i=i: self.inputs.__setitem__(i, o)})() for i in range(16)]
    path = property(lambda s: (s._parent.path if s._parent else "") + "/" + s.name)
    mod = property(lambda s: type("M", (), {"driver": type("D", (), {"update": staticmethod(lambda: None)})})())
    def create(self, kind, name):
        o = Op(kind, name, self); self.children.append(o); return o
    def op(self, name): return next((c for c in self.children if c.name == name), None)
    def destroy(self): self._parent.children.remove(self)
    def store(self, k, v): self.storage[k] = v
    def fetch(self, k, d=None): return self.storage.get(k, d)
    def cook(self, force=False): pass
    def errors(self): return ""
    def warnings(self): return ""
    def findChildren(self): return [d for c in self.children for d in (c, *c.findChildren())]


KINDS = ("textDAT scriptTOP executeDAT keyboardinDAT constantTOP feedbackTOP glslmultiTOP renderselectTOP cameraCOMP geometryCOMP "
         "scriptSOP glslMAT renderTOP rectangleSOP glslTOP nullTOP containerCOMP windowCOMP baseCOMP").split()


def test_touchdesigner_builder_dry_run(capsys):
    from mirror import td_export
    td_export.main()
    line = capsys.readouterr().out
    assert "PROJECT=r" in line and str(ROOT) in line
    root = Op("root", "", None)
    project1 = root.create("baseCOMP", "project1")
    other = project1.create("baseCOMP", "someone_elses_work")
    env = {k: k for k in KINDS} | dict(PROJECT=str(ROOT), app=type("A", (), {"build": "2023.12000"}), monitors=[1],
                                       op=lambda path: project1 if path == "/project1" else root)
    path = ROOT / "touchdesigner" / "build_network.py"
    code = compile(path.read_text(encoding="utf-8"), str(path), "exec")
    exec(code, dict(env)); exec(code, dict(env))                    # twice: a rebuild replaces only its own component
    assert "no operator errors" in capsys.readouterr().out
    assert [c.name for c in project1.children] == ["someone_elses_work", "particleMirror"] and project1.children[0] is other
    box = project1.op("particleMirror")
    assert box.op("OUT_CLEAN").inputs[0].name == "grade"
    assert [box.op("simulate").inputs[i].name for i in range(8)] == ["mesh_p", "mesh_n", "mesh_old", "bind_a", "bind_b", "bind_c", "last_state", "last_motion"]


def test_touchdesigner_driver_reads_the_bridge(bust, head):
    """Runs the driver DAT's code with a real bridge behind it."""
    from mirror import bridge, follow, td_export
    from mirror.session import State
    td_export.main()
    comp = Op("baseCOMP", "particleMirror"); comp.store("root", str(ROOT))
    for n in ("mesh_p", "mesh_n", "mesh_old", "camera_view"):
        comp.create("scriptTOP", n)
    me = type("Me", (), {"parent": lambda s: comp})()
    env = dict(me=me, project=type("Pr", (), {"cookRate": 60})())
    exec(compile((ROOT / "touchdesigner" / "driver.py").read_text(encoding="utf-8"), "driver", "exec"), env)
    name = bridge.NAME + "_td_test"
    w = bridge.Writer(name)
    env["memory"]["follower"] = follow.Follower(bust.topology, name)
    v = head.template
    from mirror.fit import Fit
    p, n = bust.portrait(v, head.template_joints, Fit(np.eye(3), np.zeros(3), np.zeros(head.num_expression), np.zeros(4)))
    w.status(State.FORM, 10, 3, bridge.now()); w.mesh(p, n, 3, bridge.now(), bust.topology)
    env["update"](); env["update"]()
    got = env["data"]["mesh_p"].reshape(-1, 4)
    assert np.allclose(got[:len(p), :3], p) and got[len(p) - 1, 3] == 1 and got[len(p):].sum() == 0
    clock = comp.fetch("clock")
    assert clock[2] >= 0 and clock[5] == 1
    env["key"]("space"); assert int(w.control["start"][0]) == 1
    env["close"](); w.close()
