"""Particle portrait on the GPU (ModernGL). Knows nothing about windows, cameras or files other than shaders."""
from __future__ import annotations

import moderngl
import numpy as np

from .bust import PARTICLE_W, Bust, bindings
from .look import Look
from .paths import ROOT

SHADERS = ROOT / "shaders"
MESH_W = 256
CAMERA_FOV = 20.0            # degrees, vertical
VIEW_HEIGHT = 0.385          # metres visible at the head
CENTRE_Y = 0.246
LEVELS = 6
SETTLED = 1.5                # seconds after which every surface particle has arrived

HOST = """#version 330
#define LOOK
#define MESH_P uMeshP
#define MESH_N uMeshN
#define MESH_OLD uMeshOld
#define BIND_A uBindA
#define BIND_B uBindB
#define BIND_C uBindC
#define STATE uState
#define MOTION uMotion
#define PARTICLE_W %d
uniform sampler2D uMeshP, uMeshN, uMeshOld, uBindA, uBindB, uBindC, uState, uMotion;
""" % PARTICLE_W

SIM_MAIN = """
layout(location = 0) out vec4 outState;
layout(location = 1) out vec4 outMotion;
void main() {
    ivec2 at = ivec2(gl_FragCoord.xy);
    simulate(at.y * PARTICLE_W + at.x, at, outState, outMotion);
}
"""

POINT_MAIN = """
out vec4 vColour;
void main() {
    vec3 world, colour; vec4 clip; float size;
    bool shown = particle(gl_VertexID, world, clip, colour, size);
    gl_Position = shown ? clip : vec4(2.0, 2.0, 2.0, 1.0);
    gl_PointSize = shown ? size : 1.0;
    vColour = vec4(colour, size);
}
"""


def smooth(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def read(name: str) -> str:
    return (SHADERS / name).read_text(encoding="utf-8")


def perspective(fov: float, aspect: float, near: float = 0.2, far: float = 4.0) -> np.ndarray:
    f = 1 / np.tan(np.radians(fov) / 2)
    m = np.zeros((4, 4), np.float32)
    m[0, 0], m[1, 1] = f / aspect, f
    m[2, 2], m[2, 3], m[3, 2] = (far + near) / (near - far), 2 * far * near / (near - far), -1
    return m


class Scene:
    def __init__(self, ctx: moderngl.Context, bust: Bust, cfg: dict) -> None:
        self.ctx, self.cfg = ctx, cfg
        self.surface, self.free = cfg["surface_particles"], cfg["free_particles"]
        self.size = (cfg["width"], cfg["height"])
        core = HOST + read("core.glsl")
        quad = "#version 330\n" + read("quad.vert")
        frag = lambda name: "#version 330\n" + read(name)
        post = lambda name: "#version 330\nin vec2 vUV; out vec4 fragColour;\n#define UV vUV\n" + read(name)
        self.sim = ctx.program(vertex_shader=quad, fragment_shader=core + read("simulate.glsl") + SIM_MAIN)
        self.points = ctx.program(vertex_shader=core + read("particle.glsl") + POINT_MAIN, fragment_shader=frag("points.frag"))
        self.depth = ctx.program(vertex_shader=core + read("depth.vert"), fragment_shader=frag("depth.frag"))
        self.solid = ctx.program(vertex_shader=core + read("depth.vert"), fragment_shader=frag("mesh.frag"))
        self.down = ctx.program(vertex_shader=quad, fragment_shader=post("down.frag"))
        self.up = ctx.program(vertex_shader=quad, fragment_shader=post("up.frag"))
        self.final = ctx.program(vertex_shader=quad, fragment_shader=post("final.frag").replace("#version 330\n", "#version 330\n#define LOOK\n", 1))
        self.vao = {p: ctx.vertex_array(p, []) for p in (self.sim, self.points, self.down, self.up, self.final)}
        self.index = ctx.buffer(bust.occluder_triangles().astype("i4").tobytes())
        self.depth_vao = ctx.vertex_array(self.depth, [], index_buffer=self.index)
        self.solid_vao = ctx.vertex_array(self.solid, [], index_buffer=self.index)

        def data(w, h, content=None):
            tex = ctx.texture((w, h), 4, None if content is None else np.ascontiguousarray(content, "f4").tobytes(), dtype="f4")
            tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
            tex.repeat_x = tex.repeat_y = False
            return tex

        self.vertices = bust.num_vertices
        self.mesh_rows = -(-self.vertices // MESH_W)
        self.mesh_p, self.mesh_old, self.mesh_n = (data(MESH_W, self.mesh_rows) for _ in range(3))
        self._pad = np.zeros((self.mesh_rows * MESH_W, 4), np.float32)
        bind = bindings(bust, self.surface, self.free)
        self.rows = bind["a"].shape[0]
        self.bind = [data(PARTICLE_W, self.rows, bind[k]) for k in "abc"]
        self._extra = bind["c"]
        self.state = [(data(PARTICLE_W, self.rows), data(PARTICLE_W, self.rows)) for _ in range(2)]
        self.state_fbo = [ctx.framebuffer(list(s)) for s in self.state]
        self.now = 0
        self.primed = self.settled = False
        self.hold = 0.0
        self.has_mesh = False

        w, h = self.size
        self.depth_tex = ctx.texture((w, h), 1, dtype="f4")
        self.depth_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.depth_fbo = ctx.framebuffer([self.depth_tex], ctx.depth_renderbuffer((w, h)))

        def target(w, h):
            tex = ctx.texture((max(w, 1), max(h, 1)), 4, dtype="f2")
            tex.repeat_x = tex.repeat_y = False
            return tex, ctx.framebuffer([tex])

        self.hdr, self.hdr_fbo = target(w, h)
        self.pyramid = [target(w >> i, h >> i) for i in range(1, LEVELS + 1)]
        self.out = ctx.texture((w, h), 4)
        self.out.repeat_x = self.out.repeat_y = False
        self.out_fbo = ctx.framebuffer([self.out], ctx.depth_renderbuffer((w, h)))
        tall, centre = VIEW_HEIGHT, CENTRE_Y
        self.box = bool(cfg.get("box"))
        if self.box:                                        # room for the whole bust in either shape, and the same light in every size
            tall, centre = (0.53, 0.250) if h > w else (0.47, 0.258)
            self.cfg = cfg | dict(exposure=cfg["exposure"] * 1.15 / (h / 720) ** 1.7)
        distance = tall / 2 / np.tan(np.radians(CAMERA_FOV) / 2)
        self.view = np.eye(4, dtype=np.float32)
        self.view[:3, 3] = [0, -centre, -distance]
        self.drawn_at, self.ahead = None, 0.0               # how far the wandering colours are ahead of the clock: their speed can be changed
        self.set_look(Look())

    # -- data ---------------------------------------------------------------
    def _write(self, tex, xyz: np.ndarray) -> None:
        self._pad[:len(xyz), :3] = xyz
        self._pad[:len(xyz), 3] = 1
        tex.write(self._pad.tobytes())

    def set_mesh(self, positions: np.ndarray, normals: np.ndarray, fresh: bool) -> None:
        """Mesh to show this frame. `fresh` = first one of a session: no velocity across people."""
        self.mesh_p, self.mesh_old = self.mesh_old, self.mesh_p
        self._write(self.mesh_p, positions)
        self._write(self.mesh_n, normals)
        if fresh or not self.has_mesh:
            self._write(self.mesh_old, positions)
        self.has_mesh = True

    def set_likeness(self, stops: np.ndarray | None) -> None:
        """Light and dark of this participant's own skin, one decoded value per surface particle; None forgets it."""
        self._extra[..., 3] = 0
        if stops is not None:
            strength = self.cfg.get("likeness", 1.0)
            self._extra.reshape(-1, 4)[:len(stops), 3] = np.where(stops > 0, 4 + (stops - 4) * strength, 0)
        self.bind[2].write(self._extra.tobytes())

    def set_look(self, look: Look) -> None:
        """Colours, brightness, size and place of the avatar. Shows from the next picture on."""
        w, h = self.size
        self.look = look
        self.proj = perspective(CAMERA_FOV, w / h)
        self.proj[0, 0] *= look["scale"]
        self.proj[1, 1] *= look["scale"]
        self.proj[1, 2] = -2 * look["height"]
        values = look.uniforms()
        for prog in (self.points, self.final):
            self._set(prog, **values)
        self._set(self.final, uRay=(1 / self.proj[0, 0], 1 / self.proj[1, 1], -self.view[1, 3], -self.view[2, 3]), uRise=2 * look["height"])

    def clear_mesh(self) -> None:
        zero = np.zeros((self.vertices, 3), np.float32)
        for tex in (self.mesh_p, self.mesh_old, self.mesh_n):
            self._write(tex, zero)
        self.has_mesh = False

    # -- drawing ------------------------------------------------------------
    def _bind(self, prog, state) -> None:
        for unit, (name, tex) in enumerate((("uMeshP", self.mesh_p), ("uMeshN", self.mesh_n), ("uMeshOld", self.mesh_old),
                                            ("uBindA", self.bind[0]), ("uBindB", self.bind[1]), ("uBindC", self.bind[2]),
                                            ("uState", state[0]), ("uMotion", state[1]))):
            if name in prog:
                tex.use(unit)
                prog[name] = unit

    @staticmethod
    def _set(prog, **values) -> None:
        for k, v in values.items():
            if k in prog:
                prog[k] = v if not isinstance(v, np.ndarray) else tuple(v.T.ravel())

    def step(self, t: float, dt: float, gather: float, release: float, soft: bool = False, mirror: bool = True) -> None:
        """Advance every particle. gather/release are seconds since that phase began, or negative."""
        ctx = self.ctx
        settled = gather > SETTLED and self.has_mesh and self.primed
        if self.settled and not settled:                    # write down where everything was last drawn, then let go
            self.settled = False
            self.step(t, dt, SETTLED, -1, soft, mirror)
        self.settled = settled
        ramp = lambda x: float(np.clip(x, 0, 1)) ** 2 * (3 - 2 * float(np.clip(x, 0, 1)))
        self.hold = 1 - ramp(gather / 0.45) if gather >= 0 else ramp((release - 1.2) / 1.2)
        ctx.disable(moderngl.BLEND | moderngl.DEPTH_TEST)
        src, dst = self.state[self.now], self.state_fbo[1 - self.now]
        first = self.surface // PARTICLE_W if settled else 0  # settled skin needs no simulation, only the dust does
        dst.viewport = (0, first, PARTICLE_W, self.rows - first)
        dst.use()
        self._bind(self.sim, src)
        self._set(self.sim, uHold=self.hold, uClock=(t, dt if self.primed else 0.0, gather, release),
                  uDrive=(-1.0 if mirror else 1.0, float(self.has_mesh), float(self.surface), float(soft)))
        self.vao[self.sim].render(moderngl.TRIANGLES, 3)
        self.now, self.primed = 1 - self.now, True

    def draw(self, t: float, gather: float, mirror: bool = True, mesh_view: bool = False,
             release: float = 9.0) -> moderngl.Texture:
        ctx, (w, h) = self.ctx, self.size
        flip = -1.0 if mirror else 1.0
        self.ahead += (self.look["drift"] - 1) * (t - self.drawn_at if self.drawn_at is not None else 0)
        self.drawn_at = t
        self.depth_fbo.use()
        self.depth_fbo.clear(100.0, 0, 0, 0, depth=1.0)
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.CULL_FACE)
        if self.has_mesh:
            self._bind(self.depth, self.state[self.now])
            self._set(self.depth, uView=self.view, uProj=self.proj, uMirror=flip)
            self.depth_vao.render(moderngl.TRIANGLES)
        if mesh_view:
            self.out_fbo.use()
            self.out_fbo.clear(0, 0, 0, 1, depth=1.0)
            if self.has_mesh:
                self._bind(self.solid, self.state[self.now])
                self._set(self.solid, uView=self.view, uProj=self.proj, uMirror=flip,
                          uEyeScale=(2 / w, 2 / h, 1 / self.proj[0, 0], 1 / self.proj[1, 1]))
                self.solid_vao.render(moderngl.TRIANGLES)
            return self.out
        ctx.disable(moderngl.DEPTH_TEST)
        ctx.enable(moderngl.BLEND | moderngl.PROGRAM_POINT_SIZE)
        ctx.blend_func = moderngl.ONE, moderngl.ONE
        self.hdr_fbo.use()
        self.hdr_fbo.clear()
        self._bind(self.points, self.state[self.now])
        self.depth_tex.use(9)
        density = 262144 / max(self.surface, 1) * (h / 720) ** 2
        self._set(self.points, uHold=self.hold, uDepth=9, uView=self.view, uProj=self.proj, uLiveMesh=(float(self.has_mesh), float(self.settled)),
                  uEye=(-float(self.view[0, 3]), -float(self.view[1, 3]), -float(self.view[2, 3])),
                  uTime=(t, gather if gather >= 0 else -max(release, 1e-3), 2.0, 0.62 * density ** 0.85), uScreen=(w, h, flip, float(self.surface)), uDrift=t + self.ahead)
        self.vao[self.points].render(moderngl.POINTS, self.surface + self.free)

        ctx.disable(moderngl.BLEND)
        source = self.hdr
        for i, (tex, fbo) in enumerate(self.pyramid):
            fbo.use()
            source.use(0)
            self._set(self.down, uSource=0, uFirst=float(i == 0))
            self.vao[self.down].render(moderngl.TRIANGLES, 3)
            source = tex
        ctx.enable(moderngl.BLEND)
        for i in range(LEVELS - 1, 0, -1):
            self.pyramid[i - 1][1].use()
            self.pyramid[i][0].use(0)
            self._set(self.up, uSource=0, uWeight=0.95)
            self.vao[self.up].render(moderngl.TRIANGLES, 3)
        ctx.disable(moderngl.BLEND)
        self.out_fbo.use()
        self.hdr.use(0)
        self.pyramid[0][0].use(1)
        self.depth_tex.use(2)
        body = smooth((gather - 0.3) / 0.8) if gather >= 0 else 1 - smooth(release / 0.8)
        self._set(self.final, uSharp=0, uBloom=1, uDepth=2, uBody=body, uGrade=(self.cfg["exposure"] * self.look["exposure"], self.cfg["bloom"] * self.look["glow"]),
                  uFrame=(0.17 if h > w else 0.06, 0.12, 1 - smooth((gather - 0.2) / 0.8) if gather >= 0 else smooth(release / 1.2), float(self.box)))
        self.vao[self.final].render(moderngl.TRIANGLES, 3)
        return self.out

    def release(self) -> None:
        """Give the graphics memory back, when another size is tried."""
        for value in list(vars(self).values()):
            for item in value if isinstance(value, (list, tuple)) else value.values() if isinstance(value, dict) else [value]:
                for part in item if isinstance(item, tuple) else [item]:
                    if type(part).__module__.startswith("moderngl") and not isinstance(part, moderngl.Context):
                        part.release()

    def image(self) -> np.ndarray:
        """Last drawn picture as RGB, top row first."""
        w, h = self.size
        return np.frombuffer(self.out_fbo.read(components=3, alignment=1), "u1").reshape(h, w, 3)[::-1]
