"""End-to-end test on real pixels without a camera.

Renders the synthetic performer once as 1280x720 JPEG frames (kept in build/, nobody's likeness), then
plays them at 30 per second into the normal tracker: face finder, landmark network, optical flow,
calibration, fit and bridge. Reports accuracy against the known pose, rates, and the behaviour with an
empty chair and with two people.

    python tools/pixel_test.py [--seconds 55]        run beside:  run.cmd --no-tracker --windowed
"""
import argparse
import os
import sys
import threading
import time
from collections import deque
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")          # as run.cmd does; must come before NumPy
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from meminfo import private_mb
from mirror import bridge, config
from mirror.fit import Camera
from mirror.gnm import Head, log_rotation
from mirror.session import State
from mirror.sources import Frame, Performer
from mirror.tracker import Tracker

VIDEO = ROOT / "build" / "pixel_video.npz"
SCAN_S, FPS = 6.6, 30
VERTEX = """#version 330
in vec3 p; in vec3 n; in vec3 c; uniform vec4 k; out vec3 vn; out vec3 vc;
void main(){ vn=n; vc=c; float d=-p.z; gl_Position=vec4(p.x*k.x, p.y*k.y, d*1.02-0.12, d); }"""
FRAGMENT = """#version 330
in vec3 vn; in vec3 vc; out vec4 o; uniform float seed;
float h(vec2 q){ return fract(sin(dot(q,vec2(12.9898,78.233))+seed)*43758.5453); }
void main(){ vec3 n=normalize(vn); float l=0.32+0.62*max(dot(n,normalize(vec3(-.35,.5,.8))),0.)+0.1*max(dot(n,normalize(vec3(.8,.1,.4))),0.);
 o=vec4(vc*l+(h(gl_FragCoord.xy)-.5)*0.025,1); }"""


def render(head: Head, camera: Camera) -> None:
    import moderngl
    from mirror.bust import Bust
    bust, performer = Bust(head), Performer(head, camera, seed=5)
    g, count = head.group, len(head.template)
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
    prog = ctx.program(vertex_shader=VERTEX, fragment_shader=FRAGMENT)
    prog["k"] = (2 * camera.focal / camera.width, 2 * camera.focal / camera.height, 0, 0)
    vbo = ctx.buffer(reserve=bust.num_vertices * 24, dynamic=True)
    vao = ctx.vertex_array(prog, [(vbo, "3f 3f", "p", "n"), (ctx.buffer(colour.tobytes()), "3f", "c")],
                           ctx.buffer(bust.occluder_triangles().astype("i4").tobytes()))
    fbo = ctx.simple_framebuffer((camera.width, camera.height), 3)
    y, x = np.mgrid[0:camera.height, 0:camera.width]
    back = np.stack([120 + 30 * np.sin(x / 190), 125 + 25 * np.cos(y / 130), 135 + 20 * np.sin((x + y) / 260)], -1).astype(np.uint8)
    ctx.enable(moderngl.DEPTH_TEST)

    scan = int(SCAN_S * FPS)
    fits = [performer.scanning(i / FPS) for i in range(scan)] + [performer.at(i / FPS) for i in range(int(Performer.LOOP * FPS))]
    jpegs, turn, mouth = [], [], []
    lips = [np.flatnonzero(g(n)) for n in ("upper_lip", "lower_lip")]
    for i, fit in enumerate(fits):
        v, n = bust.portrait(performer.neutral, performer.joints, fit)
        v = v + (fit.translation + fit.rotation @ performer.joints[1] - performer.joints[1]).astype(np.float32)
        vbo.write(np.hstack([v, n]).astype("f4").tobytes())
        fbo.use()
        fbo.clear(0, 0, 0)
        prog["seed"] = float(i % 97)
        vao.render()
        rgb = np.frombuffer(fbo.read(components=3), "u1").reshape(camera.height, camera.width, 3)[::-1]
        frame = np.where(rgb.any(-1, keepdims=True), rgb, back)[..., ::-1]
        jpegs.append(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].ravel())
        turn.append(fit.rotation)
        shape = head.express(head.template, fit.expression)
        mouth.append((shape[lips[0], 1].mean() - shape[lips[1], 1].mean()) * 1000)
    jpegs.append(cv2.imencode(".jpg", back[..., ::-1])[1].ravel())
    np.savez(VIDEO, data=np.concatenate(jpegs), ends=np.cumsum([len(j) for j in jpegs]), scan=scan, turn=turn, mouth=mouth)


class VideoSource:
    format, error = "rendered synthetic video 1280x720", ""

    def __init__(self) -> None:
        z = np.load(VIDEO)
        self.data, self.ends, self.scan = z["data"], z["ends"], int(z["scan"])
        self.turn, self.mouth = z["turn"], z["mouth"]
        self.count, self.mode, self.start = 0, "idle", 0.0
        self.shown: dict[int, int] = {}
        self.cond, self.frame, self.stop = threading.Condition(), None, False
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def set(self, mode: str) -> None:
        if mode != self.mode:
            self.mode, self.start = mode, time.perf_counter()

    def _loop(self) -> None:
        """Decodes on its own thread and keeps the newest frame, exactly like the webcam reader."""
        due = time.perf_counter()
        while not self.stop:
            due = max(due + 1 / FPS, time.perf_counter() - 1 / FPS)
            time.sleep(max(due - time.perf_counter(), 0))
            i, mode = int((time.perf_counter() - self.start) * FPS), self.mode
            empty = len(self.ends) - 1
            index = {"idle": 0, "two": 0, "empty": empty, "scan": i % self.scan}.get(mode, self.scan + i % (empty - self.scan))
            bgr = cv2.imdecode(self.data[self.ends[index - 1] if index else 0:self.ends[index]], cv2.IMREAD_COLOR)
            if mode == "two":                                           # the same performer, twice
                half = bgr[:, 320:960].copy()
                bgr = np.hstack([half, half[:, ::-1]])
            self.count += 1
            self.shown[self.count] = index
            self.shown.pop(self.count - 60, None)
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
    ap.add_argument("--seconds", type=float, default=55)
    ap.add_argument("--render-only", action="store_true")
    args = ap.parse_args()
    cv2.setNumThreads(2)
    sys.setswitchinterval(0.0005)                       # as in the real tracker
    cfg = config.load()
    c = cfg["camera"]
    if not VIDEO.exists():
        t = time.perf_counter()
        render(Head(), Camera.from_fov(c["width"], c["height"], c["fov_degrees"]))
        print(f"rendered the test video in {time.perf_counter() - t:.0f} s", flush=True)
    if args.render_only:
        return 0
    source = VideoSource()
    tracker = Tracker(cfg, writer=bridge.Writer(), source=source)
    s = tracker.session
    began = time.perf_counter()
    clock = lambda: time.perf_counter() - began
    started, checks, minute = False, {}, 0
    angle, mouth, work, rates = (deque(maxlen=n) for n in (4000, 1000, 4000, 4000))
    lips = [np.flatnonzero(tracker.head.group(n)) for n in ("upper_lip", "lower_lip")]
    t_empty, t_two, t_end = args.seconds - 17, args.seconds - 7, args.seconds
    while clock() < t_end:
        tracker.step()
        for line in tracker.log:
            print(line, flush=True)
        tracker.log.clear()
        if clock() > 60 * (minute + 1):
            minute += 1
            print(f"tracker minute {minute}: memory {private_mb():.0f} MB, {tracker.fit_rate.value():.1f} fits/s", flush=True)
        if clock() > t_two:
            if source.mode != "two":
                checks["empty chair returns to IDLE"] = s.state == State.IDLE
                checks["empty chair message"] = s.message
                source.set("two")
            elif clock() > t_two + 2 and "two" not in checks:
                checks["two"] = s.message
                s.start(time.perf_counter())
                tracker.forget()
        elif clock() > t_empty:
            source.set("empty")
        elif s.state in (State.CALIBRATE, State.FINALIZE):
            source.set("scan")
        elif s.state in (State.FORM, State.LIVE):
            source.set("perform")
        if not started and clock() > 3 and tracker.fit is not None:
            started = s.start(time.perf_counter())
            tracker.forget()
        index = source.shown.get(tracker.last_frame.id, 0) if tracker.last_frame else 0
        if s.state == State.LIVE and source.mode == "perform" and tracker.fit is not None and index < len(source.turn):
            truth = source.turn[index]
            angle.append((np.degrees(np.linalg.norm(log_rotation(tracker.fit.rotation @ truth.T))),
                          abs(np.degrees(np.arctan2(truth[0, 2], truth[2, 2])))))
            if len(angle) % 4 == 0:
                v = tracker.head.express(tracker.head.template, tracker.fit.expression)
                mouth.append(((v[lips[0], 1].mean() - v[lips[1], 1].mean()) * 1000, source.mouth[index]))
            work.append(tracker.work_ms[-1])
            rates.append((tracker.camera_rate.value(), tracker.network.rate(), tracker.fit_rate.value()))
    checks["two people: message"] = checks.pop("two", None)
    checks["two people: scan progress"] = s.progress
    if angle:
        a, m = np.array(angle), np.array(mouth)
        near = a[a[:, 1] < 40]
        p = lambda x: "median {:.1f}, p95 {:.1f}".format(*np.percentile(x, [50, 95]))
        print(f"live frames {len(a)}\nhead angle error in degrees, turned < 40: {p(near[:, 0])}; all poses: {p(a[:, 0])}")
        print("camera / network / fits per second:", np.round(np.median(rates, 0), 1).tolist(), " tracker work per frame ms:", p(work))
        print(f"mouth opening: correlation {np.corrcoef(m.T)[0, 1]:.2f}, range {np.ptp(m[:, 0]):.0f} mm measured, {np.ptp(m[:, 1]):.0f} mm true")
    else:
        print("never reached LIVE; state", s.state.name, s.message)
    for k, v in checks.items():
        print(f"{k}: {v}")
    tracker.close()
    return 0 if angle else 1


if __name__ == "__main__":
    sys.exit(main())
