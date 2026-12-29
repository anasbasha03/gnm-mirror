"""Renders a loop of the synthetic performer as MP4 for a hologram box. Offline, so with more particles than live.

    python tools/make_video.py OUT.mp4 --ffmpeg PATH [--size 1080x1920] [--stills OUT.png]

Nobody's likeness: the head, its brows and its movements are made up here. Hologram boxes show black as nothing, so the
background is exactly black and everything fades out before the edge of the picture. The end flows into the start.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import cv2
import moderngl
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mirror import config, scene as scene_module
from mirror.bust import Bust
from mirror.fit import Camera
from mirror.gnm import NECK, Head
from mirror.likeness import Likeness, ramp as fade
from mirror.scene import Scene
from mirror.sources import Performer, ramp

FPS = 30
CLOUD, GONE, LENGTH, JOIN = 2.0, 36.0, 40.0, 1.5     # seconds: particles called in, let go, end, cross-fade into the start
SMILE = dict(lip_corner_puller_l=.8, lip_corner_puller_r=.8, upper_lip_raiser_l=.5, upper_lip_raiser_r=.5,
             lower_lip_depressor_l=.6, lower_lip_depressor_r=.6, cheek_raiser_l=.4, cheek_raiser_r=.4)
SOFT = dict(lip_corner_puller_l=.40, lip_corner_puller_r=.40)
ROUND = dict(lip_funneler_lb=.7, lip_funneler_lt=.7, lip_funneler_rb=.7, lip_funneler_rt=.7, lip_pucker_l=.4, lip_pucker_r=.4, jaw_drop=.25)
BROWS = dict(outer_brow_raiser_l=.8, outer_brow_raiser_r=.8, inner_brow_raiser_l=.8, inner_brow_raiser_r=.8)
OPEN = dict(jaw_drop=.55, lip_corner_puller_l=.2, lip_corner_puller_r=.2)
# seconds, yaw, pitch, roll in degrees, expression
KEYS = [(0, 0, 0, 0, {}), (4.0, 0, 0, 0, {}), (5.4, 0, 0, 0, SOFT), (7.4, 38, 0, 0, SOFT), (8.6, 40, 0, 0, SOFT), (11.0, -38, 0, 0, SOFT),
        (12.2, -40, 0, 0, SOFT), (13.8, 0, 0, 0, SOFT), (14.8, 0, 0, 0, SMILE), (17.2, 14, 0, 3, SMILE), (18.8, -12, 0, -2, SMILE),
        (20.0, 0, 0, 0, {}), (20.6, 0, 0, 0, OPEN), (20.95, 2, 0, 0, ROUND), (21.3, 3, -2, 0, OPEN), (21.65, 3, -1, 0, {}), (22.0, 1, 0, 0, OPEN),
        (22.4, -2, 0, 0, ROUND), (22.8, -3, -2, 0, OPEN), (23.3, 0, 0, 0, SOFT), (24.4, 0, -7, 0, BROWS), (25.4, 0, -7, 0, BROWS), (26.4, 0, 9, 0, {}),
        (27.6, 0, 0, 0, {}), (29.0, 8, 0, 14, SOFT), (31.0, -8, 0, -14, SOFT), (32.4, 0, 0, 0, SOFT), (33.4, 0, 0, 0, SMILE), (35.2, 0, 0, 0, SMILE),
        (36.0, 0, 0, 0, SOFT), (99, 0, 0, 0, SOFT)]
BLINKS = (6.3, 9.9, 13.2, 16.3, 19.7, 23.9, 27.0, 28.1, 31.7, 34.4)


def pose(who: Performer, t: float):
    a, b = next((a, b) for a, b in zip(KEYS, KEYS[1:]) if a[0] <= t <= b[0])
    k = ramp(t, a[0], b[0])
    mix = {n: a[4].get(n, 0) * (1 - k) + b[4].get(n, 0) * k for n in {*a[4], *b[4]}}
    shut = max(ramp(t, c - 0.09, c - 0.01) * (1 - ramp(t, c + 0.03, c + 0.17)) for c in BLINKS)
    mix["eyes_closed_l"] = mix["eyes_closed_r"] = shut
    yaw, pitch, roll = (a[i] * (1 - k) + b[i] * k for i in (1, 2, 3))
    yaw += 1.2 * np.sin(t * 0.8)
    pitch += 0.8 * np.sin(t * 0.57)
    look = np.radians([-0.55 * pitch, np.clip(-0.55 * yaw, -20, 20)])          # the eyes stay with the viewer
    return who.pose_fit(yaw, pitch, roll, look, **mix)


def marks(like: Likeness, head: Head) -> np.ndarray:
    """Invented brows and lips, in the form the renderer expects."""
    v = like.blend(head.template)
    x, y = np.abs(v[:, 0]), v[:, 1]
    along = (x - 0.012) / 0.040                             # 0 at the nose ... 1 at the temple
    line = 0.3235 + 0.0032 * np.sin(np.clip(along, 0, 1) * 3.0) - 0.0025 * np.clip(along - 0.5, 0, 1)
    half = 0.0050 * (1 - 0.55 * np.clip(along, 0, 1))
    brow = fade(np.abs(y - line) / half, 1.45, 0.40) * fade(along, -0.05, 0.16) * fade(along, 1.04, 0.85) * (v[:, 2] > 0.06)
    lips = like.blend((head.group("upper_lip") | head.group("lower_lip")).astype(np.float32))
    neck = fade(like.blend(head.weights[:, NECK].astype(np.float32)), 0.25, 0.85)
    out = np.zeros(like.count, np.float32)
    out[like.at] = 4 - 0.95 * brow - 0.22 * lips - 0.9 * neck
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--ffmpeg")
    ap.add_argument("--size", default="1080x1920")
    ap.add_argument("--particles", type=int, default=1048576)
    ap.add_argument("--stills", action="store_true", help="a sheet of single moments instead of the video")
    args = ap.parse_args()
    w, h = map(int, args.size.split("x"))
    tall, centre = (0.53, 0.250) if h > w else (0.47, 0.258)                    # metres visible, height of the middle
    scene_module.LEVELS = 7
    head = Head()
    bust = Bust(head)
    cfg = config.load()["render"] | dict(width=w, height=h, surface_particles=args.particles, free_particles=49152, exposure=1.15 / (h / 720) ** 1.7)     # the same light in every size
    scene = Scene(moderngl.create_standalone_context(require=330), bust, cfg)
    scene.view[1, 3], scene.view[2, 3] = -centre, -tall / 2 / np.tan(np.radians(scene_module.CAMERA_FOV) / 2)
    who = Performer(head, Camera.from_fov(1280, 720, 60), seed=3)
    who.neutral, who.joints = head.neutral(who.identity * 0.55)
    scene.set_likeness(marks(Likeness(bust, args.particles, 49152), head))
    y, x = np.mgrid[0:h, 0:w]
    side, foot = np.minimum(x, w - 1 - x) / w, np.minimum(y, h - 1 - y) / h
    margin = 0.17 if h > w else 0.06                        # the shoulders run out into nothing, not into the frame
    edge = (fade(side, 0.0, margin) * fade(foot, 0.0, 0.12))[..., None].astype(np.float32)
    oval = np.hypot((x - w / 2) / (0.50 * min(w, h * 0.9)), (y - 0.52 * h) / (0.40 * h))
    oval = fade(oval, 1.0, 0.35)[..., None].astype(np.float32)                 # the loose cloud floats free of every edge

    fresh, moments = [True], (1.0, 2.5, 2.9, 5.6, 8.2, 11.9, 15.4, 20.95, 24.9, 30.0, 36.7, 38.0)

    def frame(t: float) -> np.ndarray:
        gather, release = (t - CLOUD, -1.0) if CLOUD <= t < GONE else (-1.0, t - GONE if t >= GONE else 9.0)
        if CLOUD - 0.2 <= t:
            v, n = bust.portrait(who.neutral, who.joints, pose(who, max(t, 0)))
            scene.set_mesh(v, n, fresh[0])
            fresh[0] = False
        scene.step(t + 20, 1 / FPS, gather, release, False, False)
        if args.stills and not any(abs(t - m) < 0.5 / FPS for m in moments):
            return None
        scene.draw(t + 20, gather, False)
        p = scene.image().astype(np.float32)
        loose = 1 - ramp(t, CLOUD + 0.2, CLOUD + 1.0) * (1 - ramp(t, GONE, GONE + 1.2))
        return np.clip((p - 5) * (255 / 250) * (edge + (np.minimum(oval, edge) - edge) * loose), 0, 255)                   # the live picture sits on a dark blue; here it is black

    if args.stills:
        shots = [frame(i / FPS) for i in range(-30, int(LENGTH * FPS))]
        shots = [cv2.resize(s.astype(np.uint8), None, fx=720 / h, fy=720 / h, interpolation=cv2.INTER_AREA) for s in shots if s is not None]
        cv2.imwrite(str(args.out), np.vstack([np.hstack(shots[i:i + 6]) for i in (0, 6)])[..., ::-1])
        return
    began = time.perf_counter()
    encoder = subprocess.Popen([args.ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-",
                                "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-c:v", "libx264", "-preset", "medium", "-crf", "15",
                                "-maxrate", "40M", "-bufsize", "40M", "-profile:v", "high", "-level", "4.2", "-pix_fmt", "yuv420p", "-g", str(FPS),
                                "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart", str(args.out)],
                               stdin=subprocess.PIPE)
    lead = int(JOIN * FPS)
    for _ in range(30):                                     # let the dust settle in before anything is kept
        frame(-JOIN - 1 / FPS)
    start = [frame((i - lead) / FPS).astype(np.uint8) for i in range(lead)]      # the cloud just before the first picture
    count = int(LENGTH * FPS)
    whole = None
    for i in range(count):
        p = frame(i / FPS)
        if i / FPS < GONE:
            whole = p
        elif i / FPS < GONE + 0.6:                          # the head melts into its dust instead of switching to it
            k = ramp(i / FPS, GONE - 1 / FPS, GONE + 0.6)
            p = whole * (1 - k) + p * k
        k = (i - (count - lead)) / lead
        if k >= 0:
            p = p * (1 - k) + start[i - (count - lead)] * k
        encoder.stdin.write(p.astype(np.uint8).tobytes())
    encoder.stdin.close()
    if encoder.wait():
        sys.exit("the encoder failed")
    print(f"{args.out}: {count / FPS:.0f} s, {args.out.stat().st_size / 1e6:.0f} MB, rendered in {time.perf_counter() - began:.0f} s")


if __name__ == "__main__":
    main()
