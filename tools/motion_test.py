"""A restless visitor in a dim room: quick turns, swaying, nodding, ducking out of the picture and coming back.

The synthetic performer is rendered with real motion blur at the 17 pictures per second a webcam gives in poor light, and
played into the normal tracker in hologram-box mode. Reports how far the shown head lags behind, where tracking is
lost, how long it takes to come back, and whether a visitor who returns has to be scanned again.

    python tools/motion_test.py [--load] [--stay]      --load draws the hologram at the same time, as in real use
"""
import argparse
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import pixel_test as pt
from mirror import bridge, config, follow
from mirror.fit import Camera
from mirror.gnm import HEAD, Head, rotation
from mirror.session import State
from mirror.sources import Frame, Performer, ramp
from mirror.tracker import Tracker

VIDEO = ROOT / "build" / "motion_video.npz"
FPS, OPEN = 17, 0.85                                        # pictures per second; share of that time the shutter is open
SCAN = [(0, 0), (.7, 0), (1.2, 34), (1.7, 34), (2.3, 0), (2.8, 0), (3.3, -34), (3.8, -34), (4.4, 0), (9e9, 0)]
SCAN_S = 6.0
PARTS = [("still", 0, 2), ("shake", 2, 6), ("still", 6, 7.5), ("sway", 7.5, 11.5), ("still", 11.5, 13), ("nod", 13, 16), ("still", 16, 17.5),
         ("lean", 17.5, 20), ("still", 20, 21), ("duck out", 21, 24), ("still", 24, 25.5), ("look away", 25.5, 28.5), ("still", 28.5, 30),
         ("away 5 s", 30, 36), ("still", 36, 39)]
LENGTH = 39.0


def pose(t: float):
    """yaw, pitch, roll in degrees, shift in metres."""
    wave = lambda a, b, period: np.sin(2 * np.pi * (t - a) / period) * ramp(t, a, a + .2) * (1 - ramp(t, b - .3, b)) if a <= t <= b else 0.0
    gone = lambda a, b, quick=.35: ramp(t, a, a + quick) * (1 - ramp(t, b - quick, b))
    yaw = 35 * wave(2, 6, .8) + 82 * gone(25.5, 28.3, .45)
    x = .14 * wave(7.5, 11.5, 1.1) + .62 * gone(21, 23.4) - .75 * gone(30, 35.6, .5)
    return yaw, 18 * wave(13, 16, .7), 8 * wave(7.5, 11.5, 1.1), np.array([x, .03 * wave(13, 16, .7), .18 * gone(17.5, 19.8, .4)])


def render() -> None:
    import moderngl
    from mirror.bust import Bust
    c = config.load()["camera"]
    head = Head()
    camera = Camera.from_fov(c["width"], c["height"], c["fov_degrees"])
    bust, performer, g, count = Bust(head), Performer(head, camera, seed=5), head.group, len(head.template)
    colour = np.full((bust.num_vertices, 3), (0.80, 0.60, 0.50), np.float32)
    skin = colour[:count]
    skin[g("upper_lip") | g("lower_lip")] = (0.70, 0.33, 0.33)
    for side in ("left", "right"):
        skin[g(f"{side}_brow_region")] = (0.25, 0.17, 0.13)
    skin[g("mouth_sock") | g("tongue") | g("gums")] = (0.45, 0.15, 0.15)
    skin[g("teeth")] = skin[g("eye_interiors")] = (0.92, 0.92, 0.90)
    skin[g("irises")] = (0.25, 0.16, 0.10)
    skin[g("pupils")] = (0.02, 0.02, 0.02)
    skin[g("skin_exterior") & (head.template[:, 1] > 0.355)] = (0.16, 0.12, 0.10)
    colour[count:] = (0.20, 0.22, 0.28)
    ctx = moderngl.create_standalone_context(require=330)
    prog = ctx.program(vertex_shader=pt.VERTEX, fragment_shader=pt.FRAGMENT)
    prog["k"] = (2 * camera.focal / camera.width, 2 * camera.focal / camera.height, 0, 0)
    vbo = ctx.buffer(reserve=bust.num_vertices * 24, dynamic=True)
    vao = ctx.vertex_array(prog, [(vbo, "3f 3f", "p", "n"), (ctx.buffer(colour.tobytes()), "3f", "c")],
                           ctx.buffer(bust.occluder_triangles().astype("i4").tobytes()))
    fbo = ctx.simple_framebuffer((camera.width, camera.height), 3)
    y, x = np.mgrid[0:camera.height, 0:camera.width]
    back = np.stack([120 + 30 * np.sin(x / 190), 125 + 25 * np.cos(y / 130), 135 + 20 * np.sin((x + y) / 260)], -1).astype(np.uint8)
    ctx.enable(moderngl.DEPTH_TEST)
    noise = np.random.default_rng(1)
    grain = [noise.normal(0, 5.5, (camera.height, camera.width, 3)).astype(np.float32) for _ in range(5)]

    def at(t, scan):
        if scan:
            yaw = next(a[1] + (b[1] - a[1]) * ramp(t, a[0], b[0]) for a, b in zip(SCAN, SCAN[1:]) if a[0] <= t <= b[0])
            return performer.pose_fit(yaw), np.zeros(3)
        yaw, pitch, roll, shift = pose(t)
        return performer.pose_fit(yaw, pitch, roll), shift

    jpegs, turn = [], []
    for scan, length in ((True, SCAN_S), (False, LENGTH)):
        for i in range(int(length * FPS)):
            total, subs = np.zeros((camera.height, camera.width, 3), np.float32), []
            ends = [at(i / FPS + OPEN / FPS * s, scan) for s in (0, 1)]
            moving = max(np.abs(ends[0][0].rotation - ends[1][0].rotation).max() * 300, np.abs(ends[0][1] - ends[1][1]).max() * 900)
            n = int(np.clip(moving / 3, 1, 14))
            for s in range(n):
                fit, shift = at(i / FPS + OPEN / FPS * (s + .5) / n, scan)
                v, normal = bust.portrait(performer.neutral, performer.joints, fit)
                v = v + (fit.translation + shift + fit.rotation @ performer.joints[1] - performer.joints[1]).astype(np.float32)
                vbo.write(np.hstack([v, normal]).astype("f4").tobytes())
                fbo.use()
                fbo.clear(0, 0, 0)
                prog["seed"] = float(i % 97)
                vao.render()
                rgb = np.frombuffer(fbo.read(components=3), "u1").reshape(camera.height, camera.width, 3)[::-1]
                total += np.where(rgb.any(-1, keepdims=True), rgb, back)
            dim = np.clip(total / n * .52 + grain[i % 5], 0, 255).astype(np.uint8)[..., ::-1]
            jpegs.append(cv2.imencode(".jpg", dim, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].ravel())
            turn.append(at((i + OPEN / 2) / FPS, scan)[0].rotation)
    np.savez(VIDEO, data=np.concatenate(jpegs), ends=np.cumsum([len(j) for j in jpegs]), turn=turn)


class MotionSource:
    """Hands over each picture when its exposure is over, like a webcam."""
    format, error = "rendered dim video 1280x720 at 17/s", ""

    def __init__(self) -> None:
        z = np.load(VIDEO)
        self.data, self.ends = z["data"], z["ends"]
        self.first = int(SCAN_S * FPS)
        self.mode, self.start, self.count = "idle", time.perf_counter(), 0
        self.cond, self.frame, self.stop = threading.Condition(), None, False
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def set(self, mode: str) -> None:
        if mode != self.mode:
            self.mode, self.start = mode, time.perf_counter()

    def _loop(self) -> None:
        last = None
        while not self.stop:
            mode, start = self.mode, self.start
            i = int((time.perf_counter() - start) * FPS)
            time.sleep(max(start + (i + OPEN) / FPS - time.perf_counter(), 0))
            if (mode, i) == last:
                time.sleep(.004)
                continue
            last = mode, i
            index = {"idle": i % 6, "scan": i % self.first}.get(mode, min(self.first + i, len(self.ends) - 1))
            bgr = cv2.imdecode(self.data[self.ends[index - 1] if index else 0:self.ends[index]], cv2.IMREAD_COLOR)
            bgr[0, 0] = i % 251
            self.count += 1
            with self.cond:
                self.frame = Frame(self.count, time.perf_counter(), bgr)
                self.cond.notify()

    def next(self, timeout):
        with self.cond:
            self.cond.wait_for(lambda: self.frame is not None, timeout)
            f, self.frame = self.frame, None
            return f

    def close(self) -> None:
        self.stop = True
        self.thread.join(2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--load", action="store_true")
    args = ap.parse_args()
    if not VIDEO.exists():
        t = time.perf_counter()
        render()
        print(f"rendered in {time.perf_counter() - t:.0f} s", flush=True)
    cv2.setNumThreads(2)
    sys.setswitchinterval(0.0005)
    now = time.perf_counter
    writer, source = bridge.Writer(), MotionSource()
    tr = Tracker(config.load(), writer=writer, source=source, box=True)
    s, shown, seen, stop = tr.session, [], [], False
    face = np.flatnonzero(tr.head.group("hockey_mask"))[::23]
    skull = np.flatnonzero((tr.head.weights[:, 1] > .999) & (tr.head.template[:, 1] > .33))[::7]
    window = subprocess.Popen([sys.executable, "-m", "mirror.app", "--box", "--windowed", "--no-tracker", "--seconds", "75", "--report", str(ROOT / "build/motion_report.json")],
                              cwd=ROOT) if args.load else None
    if window:                                              # the window needs a few seconds before it draws
        began = now()
        while now() - began < 9:
            tr.step()
            if s.state == State.CALIBRATE:
                s.reset(now())

    def reader():
        f = follow.Follower(tr.bust.topology)
        while not stop:
            t = now()
            f.update(t)
            if f.positions is not None and tr.neutral is not None and tr.joints is not None:
                a = tr.neutral[skull] - tr.neutral[skull].mean(0)
                b = f.positions[skull] - f.positions[skull].mean(0)
                u, _, vt = np.linalg.svd(b.T @ a)
                r = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
                centre = f.positions[skull].mean(0) * 768 / .385             # pixels on a 768-line screen
                shown.append((t, np.degrees(np.arctan2(r[0, 2], r[2, 2])), np.degrees(np.arcsin(np.clip(-r[1, 2], -1, 1))), f.gather, *centre[:2], *((f.positions[face] - f.positions[skull].mean(0)) @ r * 1000).ravel()))
            time.sleep(max(0, 1 / 30 - (now() - t)))
        f.close()

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    began, scans, start, waited, work = now(), 0, None, None, []
    source.set("idle")
    while now() - began < 25 + LENGTH:
        before = s.state
        tr.step()
        for line in tr.log:
            print("   ", line[:110], flush=True)
        tr.log.clear()
        if s.state == State.CALIBRATE and before != State.CALIBRATE:
            scans += 1
        if start is None:
            if s.state == State.CALIBRATE:
                source.set("scan")
                waited = waited or now()
            elif s.state == State.IDLE and source.mode == "scan":
                source.set("idle")
            elif s.state == State.LIVE:
                print(f"scan took {now() - waited:.1f} s, attempts {scans}", flush=True)
                source.set("move")
                start = source.start
        else:
            t = now() - start
            seen.append((t, s.state.name))
            work.append(tr.work_ms[-1] if tr.work_ms else 0)
            if t > LENGTH:
                break
    stop = True
    thread.join(2)
    if window:
        window.wait()
    if start is None:
        print("never reached LIVE")
        tr.close()
        return 1
    T = np.array([x[0] for x in seen])
    names = np.array([x[1] for x in seen])
    grid = np.arange(0, LENGTH, .01)
    truth = np.array([pose(t)[:2] for t in grid])
    A = np.array(shown)
    A[:, 0] -= start
    print(f"work per picture ms p50 p95 {np.percentile(work, [50, 95]).round()}   camera {tr.camera_rate.value():.0f}/s network {tr.network.rate():.1f}/s")
    for name, a, b in PARTS:
        m = (T >= a) & (T < b)
        u, n = np.unique(names[m], return_counts=True)
        line = f"{name:10s} {a:5.1f}-{b:4.1f}  " + ", ".join(f"{k} {v / m.sum():.0%}" for k, v in zip(u, n))
        axis = {"shake": 1, "nod": 2}.get(name)
        if axis:
            g = grid[(grid > a + .3) & (grid < b - .4)]
            y = np.interp(g, A[:, 0], A[:, axis])
            lags = np.arange(0, .5, .005)
            e = [np.sqrt(np.mean((y - np.interp(g - d, grid, truth[:, axis - 1])) ** 2)) for d in lags]
            k = int(np.argmin(e))
            line += f"   shown {lags[k] * 1000:.0f} ms late, left over {e[k]:.1f} deg, without shift {e[0]:.1f} deg of {np.std(np.interp(g, grid, truth[:, axis - 1])):.1f}"
        # Smoothness: how suddenly the shown head changes its speed from one picture to the next, against the filmed head.
        g = np.arange(a + .2, b - .1, 1 / 30)
        live = (A[:, 0] >= a) & (A[:, 0] < b) & (A[:, 3] > 1.3)
        if len(g) > 8 and live.sum() > 8 and name != "duck out" and name != "away 5 s":
            jerk = lambda x: np.abs(np.diff(x, 2))
            real, ours = jerk(np.interp(g, grid, truth[:, 0])) + jerk(np.interp(g, grid, truth[:, 1])), jerk(A[live, 1]) + jerk(A[live, 2])
            line += f"   | jolts deg: shown p50 {np.median(ours):.2f} p95 {np.percentile(ours, 95):.2f} max {ours.max():.1f}, filmed p95 {np.percentile(real, 95):.2f}"
            wobble = np.linalg.norm(np.diff(A[live, 6:], axis=0).reshape(live.sum() - 1, -1, 3), axis=2).mean(1)
            line += f"   | face wobble mm p95 {np.percentile(wobble, 95):.2f}"
        print(line)
    np.savez(ROOT / "build/motion_shown.npz", shown=A, grid=grid, truth=truth)
    print("scans needed:", scans, "| live at the end:", names[-1])
    tr.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
