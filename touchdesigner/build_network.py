"""Builds /project1/particleMirror inside TouchDesigner. Safe to run again: only that component is replaced.

Run  run_touchdesigner.cmd  first (it prepares the static data and starts the tracker), then paste the
single Textport line it prints.

STATUS: written against the documented API. It has NOT been executed in TouchDesigner, because
TouchDesigner is not installed on the machine this was developed on. Every parameter that the
installed build does not recognise is reported by name at the end instead of failing silently.
"""
import math
import sys
from pathlib import Path

ROOT = Path(PROJECT)                                       # supplied by the Textport command
for p in (str(ROOT), str(ROOT / "touchdesigner")):
    if p not in sys.path:
        sys.path.insert(0, p)
import importlib

import hosts
import numpy as np

importlib.reload(hosts)
STATIC = np.load(ROOT / "build" / "td_static.npz")
W, H = (int(v) for v in STATIC["size"])
SURFACE, TOTAL = int(STATIC["surface"]), int(STATIC["total"])
ROWS = STATIC["bind_a"].shape[0]
MESH_ROWS = int(STATIC["mesh_rows"])
hosts.set_camera(STATIC["view"], STATIC["proj"])
POSITION = "TDPos()" if int(str(app.build).split(".")[0]) >= 2025 else "P"
unknown = []


def setp(o, value, *names):
    """Set the first parameter name this build knows."""
    for n in names:
        par = getattr(o.par, n, None)
        if par is not None:
            try:
                par.val = value
                return
            except Exception as exc:
                unknown.append(f"{o.path}: {n} = {value!r} ({exc})")
                return
    unknown.append(f"{o.path}: none of {names}")


def make(parent, kind, name, x, y):
    o = parent.create(kind, name)
    o.nodeX, o.nodeY = x * 180, -y * 140
    return o


def wire(o, *sources):
    for i, s in enumerate(sources):
        o.inputConnectors[i].connect(s)


def vectors(o, **values):
    """Named vec4 uniforms on a GLSL TOP or MAT (sequence parameters, or the older numbered ones)."""
    if hasattr(o, "seq") and getattr(o.seq, "vec", None) is not None:
        o.seq.vec.numBlocks = len(values)
    for i, (name, v) in enumerate(values.items()):
        setp(o, name, f"vec{i}name", f"uniname{i}")
        for axis, component in zip("xyzw", v):
            for n in (f"vec{i}value{axis}", f"value{i}{axis}"):
                par = getattr(o.par, n, None)
                if par is not None:
                    if isinstance(component, str):
                        par.expr = component
                    else:
                        par.val = component
                    break
            else:
                unknown.append(f"{o.path}: uniform {name}.{axis}")


def samplers(o, **tops):
    if hasattr(o, "seq") and getattr(o.seq, "sampler", None) is not None:
        o.seq.sampler.numBlocks = len(tops)
    for i, (name, top) in enumerate(tops.items()):
        setp(o, name, f"sampler{i}name", f"samplername{i}")
        setp(o, top, f"sampler{i}top", f"top{i}")
        setp(o, "nearest", f"sampler{i}filter")


def text(name, content, x, y):
    d = make(box, textDAT, name, x, y)
    d.text = content
    return d


def fixed(o, w, h, fmt):
    setp(o, "custom", "outputresolution")
    setp(o, w, "resolutionw")
    setp(o, h, "resolutionh")
    setp(o, fmt, "format")
    setp(o, "nearest", "inputfiltertype")
    setp(o, "nearest", "filtertype")


home = op("/project1") or op("/").create(baseCOMP, "project1")
old = home.op("particleMirror")
if old:
    old.destroy()
box = home.create(baseCOMP, "particleMirror")

# ---- input -------------------------------------------------------------------------------------
driver = text("driver", (ROOT / "touchdesigner" / "driver.py").read_text(encoding="utf-8"), 0, 0)
box.store("root", str(ROOT))
arrays = {}
for i, name in enumerate(("mesh_p", "mesh_n", "mesh_old", "bind_a", "bind_b", "bind_c", "camera_view")):
    cb = text(name + "_callbacks", "def onCook(scriptOp):\n    parent().mod.driver.cook(scriptOp)\n    return\n", 1, i)
    t = make(box, scriptTOP, name, 2, i)
    setp(t, cb.name, "callbacks")
    if name != "camera_view":
        fixed(t, 256 if name.startswith("mesh") else 1024, MESH_ROWS if name.startswith("mesh") else ROWS, "rgba32float")
    arrays[name] = t
run = make(box, executeDAT, "each_frame", 0, 1)
run.text = "def onFrameStart(frame):\n    parent().mod.driver.update()\n    return\n\ndef onExit():\n    parent().mod.driver.close()\n    return\n"
setp(run, True, "active")
setp(run, True, "framestart")
setp(run, True, "exit")
keys = make(box, keyboardinDAT, "keyboard", 0, 2)
kcb = text("keyboard_callbacks", "def onKey(dat, key, character, alt, lAlt, rAlt, ctrl, lCtrl, rCtrl, shift, lShift, rShift, state, time, cmd=False, lCmd=False, rCmd=False):\n    if state:\n        parent().mod.driver.key(key)\n    return\n\ndef onShortcut(dat, shortcutName, time):\n    return\n", 0, 3)
setp(keys, kcb.name, "callbacks")

# ---- GPU simulation ----------------------------------------------------------------------------
seed = make(box, constantTOP, "seed", 3, 6)
fixed(seed, 1024, ROWS, "rgba32float")
for c in ("colorr", "colorg", "colorb", "alpha"):
    setp(seed, 0, c)
back_state = make(box, feedbackTOP, "last_state", 4, 6)
back_motion = make(box, feedbackTOP, "last_motion", 4, 7)
wire(back_state, seed)
wire(back_motion, seed)
sim = make(box, glslmultiTOP, "simulate", 5, 3)
wire(sim, *[arrays[n] for n in ("mesh_p", "mesh_n", "mesh_old", "bind_a", "bind_b", "bind_c")], back_state, back_motion)
setp(sim, text("simulate_pixel", hosts.simulate(), 5, 4).name, "pixeldat")
setp(sim, 2, "numcolorbufs", "numcolorbuffers")
fixed(sim, 1024, ROWS, "rgba32float")
D = "parent().fetch('clock', [0]*8)"
vectors(sim, uClock=[f"{D}[{i}]" for i in range(4)], uDrive=[f"{D}[4]", f"{D}[5]", float(SURFACE), f"{D}[6]"])
motion = make(box, renderselectTOP, "motion", 6, 4)
setp(motion, sim.name, "rendertop", "top")
setp(motion, 1, "bufferindex", "colorbufindex")
fixed(motion, 1024, ROWS, "rgba32float")
setp(back_state, sim.name, "top")
setp(back_motion, motion.name, "top")

# ---- hidden depth ------------------------------------------------------------------------------
cam = make(box, cameraCOMP, "camera", 7, 0)
setp(cam, float(STATIC["eye"][1]), "ty")
setp(cam, float(STATIC["eye"][2]), "tz")
setp(cam, math.degrees(2 * math.atan(math.tan(math.radians(float(STATIC["fov"])) / 2) * W / H)), "fov")   # horizontal
setp(cam, 0.2, "near")
setp(cam, 4, "far")
mesh_samplers = {n: arrays[a].name for n, a in zip(hosts.SIM_INPUTS, ("mesh_p", "mesh_n", "mesh_old", "bind_a", "bind_b", "bind_c"))}
mesh_samplers.update(STATE=sim.name, MOTION=motion.name)
SCREEN = [W, H, f"{D}[4]", float(SURFACE)]

skin = make(box, geometryCOMP, "head_mesh", 7, 2)
for child in list(skin.children):
    child.destroy()
grid = skin.create(scriptSOP, "static_mesh")
gcb = skin.create(textDAT, "static_mesh_callbacks")
gcb.text = "def onCook(scriptOp):\n    parent(2).mod.driver.static_mesh(scriptOp)\n    return\n"
setp(grid, gcb.name, "callbacks")
grid.render = grid.display = True
depth_mat = make(box, glslMAT, "depth_material", 7, 3)
setp(depth_mat, text("depth_vertex", hosts.depth_vertex(POSITION), 7, 4).name, "vdat", "vertexdat")
setp(depth_mat, text("depth_pixel", hosts.depth_pixel(), 7, 5).name, "pdat", "pixeldat")
vectors(depth_mat, uScreen=SCREEN)
samplers(depth_mat, **mesh_samplers)
setp(skin, depth_mat.path, "material")
depth = make(box, renderTOP, "head_depth", 8, 2)
setp(depth, cam.path, "camera")
setp(depth, skin.path, "geometry")
setp(depth, "aa1", "antialias")
fixed(depth, W, H, "r32float")

# ---- particles ---------------------------------------------------------------------------------
dust = make(box, geometryCOMP, "particles", 9, 2)
for child in list(dust.children):
    child.destroy()
card = dust.create(rectangleSOP, "card")
setp(card, 1, "sizex")
setp(card, 1, "sizey")
card.render = card.display = True
setp(dust, True, "instancing")
setp(dust, "manual", "instancecountmode")
setp(dust, TOTAL, "numinstances")
mat = make(box, glslMAT, "particle_material", 9, 3)
setp(mat, text("particle_vertex", hosts.points_vertex(POSITION), 9, 4).name, "vdat", "vertexdat")
setp(mat, text("particle_pixel", hosts.points_pixel(), 9, 5).name, "pdat", "pixeldat")
vectors(mat, uTime=[f"{D}[0]", f"{D}[2]", 2.0, float(STATIC["brightness"])], uScreen=SCREEN,
        uLiveMesh=[f"{D}[5]", 0.0], uEye=[float(v) for v in STATIC["eye"]])
samplers(mat, **mesh_samplers, uDepth=depth.name)
for value, name in ((True, "blending"), ("one", "srcblend"), ("one", "destblend"), (False, "depthtest"), (False, "depthwriting")):
    setp(mat, value, name)
setp(dust, mat.path, "material")
light = make(box, renderTOP, "light", 10, 2)
setp(light, cam.path, "camera")
setp(light, dust.path, "geometry")
setp(light, "aa1", "antialias")
fixed(light, W, H, "rgba16float")

# ---- bloom and tone mapping --------------------------------------------------------------------
def quad(name, shader, inputs, w, h, x, y, fmt="rgba16float", **uniforms):
    o = make(box, glslTOP, name, x, y)
    wire(o, *inputs)
    setp(o, text(name + "_pixel", hosts.post(shader), x, y + 5).name, "pixeldat")
    fixed(o, w, h, fmt)
    setp(o, "linear", "inputfiltertype")
    setp(o, "linear", "filtertype")
    setp(o, "hold", "inputextenduv", "extend")
    vectors(o, **uniforms)
    return o


levels, source = [], light
for i in range(1, 7):
    source = quad(f"down{i}", "down", [source], W >> i, H >> i, 10 + i, 2, uFirst=[float(i == 1)])
    levels.append(source)
wide = levels[-1]
for i in range(5, 0, -1):
    wide = quad(f"up{i}", "up", [wide, levels[i - 1]], W >> i, H >> i, 22 - i, 3, uWeight=[0.95])
final = quad("grade", "final", [light, wide], W, H, 23, 2, "rgba8fixed",
             uGrade=[float(STATIC["exposure"]), float(STATIC["bloom"])])
clean = make(box, nullTOP, "OUT_CLEAN", 24, 2)
wire(clean, final)

# ---- windows -----------------------------------------------------------------------------------
view = make(box, containerCOMP, "operator", 24, 4)
setp(view, 1280, "w")
setp(view, 480, "h")
setp(view, "lefttoright", "align")
for name, top in (("portrait", clean), ("camera", arrays["camera_view"])):
    pane = view.create(containerCOMP, name)
    setp(pane, 640, "w")
    setp(pane, 480, "h")
    setp(pane, top.path, "top")
    setp(pane, "fitbest" if name == "camera" else "fitoutside", "topfill")
monitors_now = list(monitors)
for name, target, screen, title in (("window_operator", view, 0, "GNM mirror - operator"),
                                    ("window_audience", clean, min(1, len(monitors_now) - 1), "GNM mirror")):
    win = make(box, windowCOMP, name, 25, 4 if "operator" in name else 2)
    setp(win, target.path, "winop")
    setp(win, title, "title")
    setp(win, screen, "monitor")
    if "audience" in name:
        setp(win, False, "borders")
        setp(win, "fillscreen", "winsize", "size")
box.op("window_operator").par.winopen.pulse()
if len(monitors_now) > 1:
    box.op("window_audience").par.winopen.pulse()

# ---- report ------------------------------------------------------------------------------------
print("\nparticleMirror built with", len(box.children), "operators")
for u in unknown:
    print("  parameter not set ->", u)
box.mod.driver.update()
clean.cook(force=True)
bad = 0
for o in box.findChildren():
    for kind in ("errors", "warnings"):
        message = getattr(o, kind)()
        if message:
            bad += kind == "errors"
            print(f"  {kind[:-1]} {o.path}: {message}")
print("  no operator errors" if not bad else f"  {bad} operators report errors")
print("Save the project with:  project.save(r'%s')" % (ROOT / "touchdesigner" / "particleMirror.toe"))
