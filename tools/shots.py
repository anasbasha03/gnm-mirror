"""Render synthetic poses to PNG for visual comparison (development only).

    python tools/shots.py OUTPUT_DIR [name ...]
"""
import sys
import time
from pathlib import Path

import cv2
import moderngl
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mirror import config
from mirror.bust import Bust
from mirror.fit import Camera
from mirror.gnm import Head
from mirror.scene import Scene
from mirror.sources import Performer

SMILE = dict(lip_corner_puller_l=.9, lip_corner_puller_r=.9, upper_lip_raiser_l=.45, upper_lip_raiser_r=.45,
             lower_lip_depressor_l=.6, lower_lip_depressor_r=.6, jaw_drop=.12)
ROUND = dict(lip_funneler_lb=.9, lip_funneler_lt=.9, lip_funneler_rb=.9, lip_funneler_rt=.9, lip_pucker_l=.5, lip_pucker_r=.5, jaw_drop=.25)
POSES = {
    "front": dict(), "smile": dict(yaw=12, **SMILE), "round": dict(yaw=-10, **ROUND), "jaw": dict(yaw=-30, roll=-12, jaw_drop=.9),
    "profile": dict(yaw=68, jaw_drop=.15), "threequarter": dict(yaw=42, jaw_drop=.85), "tilt": dict(roll=22, yaw=-12),
    "blink": dict(eyes_closed_l=1, eyes_closed_r=1),
}
TRANSITION = {"cloud": -1.0, "g0.15": .15, "g0.30": .30, "g0.45": .45, "g0.60": .60, "g0.80": .80, "g1.00": 1.0, "g1.25": 1.25}


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    wanted = sys.argv[2:]
    cfg = config.load()["render"]
    ctx = moderngl.create_standalone_context(require=330)
    print(ctx.info["GL_RENDERER"], "GL", ctx.version_code)
    head = Head()
    bust = Bust(head)
    scene = Scene(ctx, bust, cfg)
    who = Performer(head, Camera.from_fov(1280, 720, 60), seed=3)
    who.identity *= 0.6
    who.neutral, who.joints = head.neutral(who.identity)
    dt, t = 1 / 30, 11.0

    def geometry(**pose):
        return bust.portrait(who.neutral, who.joints, who.pose_fit(**pose))

    def save(name):
        cv2.imwrite(str(out / f"{name}.png"), scene.image()[:, 200:1080, ::-1])

    v, n = geometry()
    for _ in range(45):
        t += dt
        scene.step(t, dt, -1, 9)
    scene.draw(t, -1)
    save("cloud")
    scene.set_mesh(v, n, True)
    marks = sorted((g, name) for name, g in TRANSITION.items() if g > 0)
    for i in range(1, 60):
        t += dt
        scene.set_mesh(v, n, False)
        scene.step(t, dt, i * dt, -1)
        while marks and i * dt >= marks[0][0]:
            scene.draw(t, i * dt)
            save(marks.pop(0)[1])
    g = 60 * dt
    last = {}
    for name, pose in POSES.items():
        if wanted and name not in wanted:
            continue
        for k in range(1, 26):
            x = min(k / 12, 1)
            mix = {c: last.get(c, 0) * (1 - x) + pose.get(c, 0) * x for c in {*last, *pose}}
            v, n = geometry(**mix)
            t, g = t + dt, g + dt
            scene.set_mesh(v, n, False)
            scene.step(t, dt, g, -1)
        last = pose
        scene.draw(t, g)
        save(name)
        if name in ("front", "threequarter", "round"):
            scene.draw(t, g, mesh_view=True)
            save(name + "-mesh")
    for i in range(1, 25):
        t += dt
        scene.step(t, dt, -1, i * dt)
        if i in (3, 8, 15, 24):
            scene.draw(t, -1)
            save(f"release{i * dt:.2f}")
    ctx.finish()
    t0 = time.perf_counter()
    for _ in range(60):
        scene.step(t, dt, g, -1)
        scene.draw(t, g)
        ctx.finish()
    print(f"GPU frame {1000 * (time.perf_counter() - t0) / 60:.1f} ms at {scene.size}")


main()
