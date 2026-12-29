"""The application: starts the tracker process, draws the particle portrait, owns the windows and keys.

    python -m mirror.app [--demo] [--auto] [--windowed] [--seconds N] [--report FILE]
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import glfw
import moderngl
import numpy as np

from . import box, bridge, config
from .bust import Bust
from .follow import Follower
from .gnm import Head
from .look import Store
from .paths import FROZEN, ROOT
from .relief import decode
from .scene import Scene, read
from .settings import HEIGHT, Settings

now = bridge.now
HELP = "SPACE scan   R reset   V camera size   M mirror   D diagnostics   F fullscreen   Q quit"


class TrackerProcess:
    """Keeps one tracker alive and restarts it if it dies or hangs."""

    def __init__(self, args: list[str]) -> None:
        self.args = args
        self.process: subprocess.Popen | None = None
        self.started = 0.0
        self.restarts = -1
        self.start()

    def start(self) -> None:
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", PYTHONUTF8="1")
        logs = ROOT / "logs"
        logs.mkdir(exist_ok=True)
        with open(logs / "tracker.log", "ab") as out:
            command = [sys.executable, "--tracker"] if FROZEN else [sys.executable, "-m", "mirror.tracker"]
            self.process = subprocess.Popen([*command, *self.args], cwd=ROOT, env=env,
                                            stdout=out, stderr=out, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.started = now()
        self.restarts += 1

    def supervise(self, alive: bool) -> None:
        t = now()
        if self.process.poll() is not None:
            if t - self.started > 2:
                self.start()
        elif not alive and t - self.started > 25:
            self.kill()                                 # our own child, no heartbeat for a long time
            self.started = t                            # it may hang in the webcam driver: never wait for it here, look again later

    def kill(self) -> None:
        try:
            self.process.kill()
        except OSError:                                 # already on its way out
            pass

    def stop(self) -> None:
        try:
            self.process.wait(6)
        except subprocess.TimeoutExpired:
            self.kill()


class Pane:
    """A window that shows textures. The second window shares them through its own GL context."""

    def __init__(self, title: str, size, monitor=None, share=None, position=None) -> None:
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.AUTO_ICONIFY, glfw.FALSE)
        self.window = glfw.create_window(*size, title, monitor, share)
        if not self.window:
            raise RuntimeError("could not create an OpenGL 3.3 window")
        if position:
            glfw.set_window_pos(self.window, *position)
        glfw.make_context_current(self.window)
        self.ctx = moderngl.create_context(require=330)
        self.blit = self.ctx.program(vertex_shader="#version 330\n" + read("quad.vert"),
                                     fragment_shader="#version 330\nin vec2 vUV; out vec4 fragColour;\n#define UV vUV\n" + read("blit.frag"))
        self.vao = self.ctx.vertex_array(self.blit, [])

    def show(self, texture, rect, aspect: float, fill: bool, turn: int = 0) -> None:
        """Draw a texture into rect (pixels, origin bottom left), cropping (fill) or letterboxing."""
        x, y, w, h = rect
        if w < 2 or h < 2:
            return
        crop = (0.0, 0.0, 1.0, 1.0)
        pane = w / h
        if fill:
            if pane < aspect:
                k = pane / aspect
                crop = ((1 - k) / 2, 0.0, k, 1.0)
            else:
                k = aspect / pane
                crop = (0.0, (1 - k) / 2, 1.0, k)
        elif pane > aspect:
            nw = round(h * aspect)
            x, w = x + (w - nw) // 2, nw
        else:
            nh = round(w / aspect)
            y, h = y + (h - nh) // 2, nh
        self.ctx.viewport = (x, y, w, h)
        texture.use(0)
        self.blit["uSource"] = 0
        self.blit["uCrop"], self.blit["uTurn"] = crop, turn
        self.vao.render(moderngl.TRIANGLES, 3)


class Overlay:
    """Lays the settings over the picture and tells them where the mouse is. All positions are in pixels of the picture as the
    viewer sees it, origin top left; `turn` is how many quarter turns the screen itself was mounted (as in blit.frag)."""

    def __init__(self, ctx, settings: Settings) -> None:
        self.ctx, self.settings, self.texture = ctx, settings, None
        self.program = ctx.program(vertex_shader="#version 330\n" + read("quad.vert"), fragment_shader="#version 330\nin vec2 vUV; out vec4 fragColour;\n#define UV vUV\n"
                                   + read("blit.frag").replace("fragColour = vec4(texture(uSource, p * uCrop.zw + uCrop.xy).rgb, 1.0);",
                                                               "fragColour = texture(uSource, p * uCrop.zw + uCrop.xy);"))
        self.vao = ctx.vertex_array(self.program, [])

    def place(self, w: int, h: int) -> tuple[int, int, int, int, float]:
        """x, y, width, height and scale: beside the head on a wide screen, below it on an upright one, the question in the middle."""
        (pw, ph), room = self.settings.size, 12
        tall = h > w
        scale = min((h * (0.40 if tall else 1) - 2 * room) / HEIGHT, (w - 2 * room) / pw, 2.6)
        scale = min(max(scale, min(0.8, (h - 2 * room) / HEIGHT)), 1.15 * max(h, 768) / 768)
        pw, ph = round(pw * scale), round(ph * scale)
        x = (w - pw) // 2 if tall or self.settings.mode == "ask" else w - pw - round(room * 1.5)
        y = h - ph - round(room * 1.5) if tall and self.settings.mode == "open" else (h - ph) // 2
        return x, y, pw, ph, scale

    @staticmethod
    def seen(w: int, h: int, turn: int) -> tuple[int, int]:
        return (h, w) if turn % 2 else (w, h)

    def to_panel(self, u: float, v: float, w: int, h: int, turn: int) -> tuple[float, float]:
        """From a place in the window (0..1, origin top left) to the units of the settings."""
        x, y = {0: (u, v), 1: (v, 1 - u), 2: (1 - u, 1 - v), 3: (1 - v, u)}[turn]
        sw, sh = self.seen(w, h, turn)
        px, py, _, _, scale = self.place(sw, sh)
        return (x * sw - px) / scale, (y * sh - py) / scale

    def draw(self, w: int, h: int, turn: int) -> None:
        sw, sh = self.seen(w, h, turn)
        x, y, pw, ph, scale = self.place(sw, sh)
        if self.settings.dirty or self.texture is None or self.texture.size != (pw, ph):
            image = self.settings.paint(scale)
            ph, pw = image.shape[:2]
            if self.texture is None or self.texture.size != (pw, ph):
                if self.texture:
                    self.texture.release()
                self.texture = self.ctx.texture((pw, ph), 4)
            self.texture.write(np.ascontiguousarray(image[::-1]).tobytes())
        below = sh - y - ph                                 # GL counts from the bottom
        self.ctx.viewport = {0: (x, below, pw, ph), 1: (below, sw - x - pw, ph, pw), 2: (sw - x - pw, y, pw, ph), 3: (y, x, ph, pw)}[turn]
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        self.texture.use(0)
        self.program["uSource"], self.program["uCrop"], self.program["uTurn"] = 0, (0.0, 0.0, 1.0, 1.0), turn
        self.vao.render(moderngl.TRIANGLES, 3)
        self.ctx.disable(moderngl.BLEND)


def picture_rate(wanted: int, threads: int | None = None) -> int:
    """Drawing 60 pictures per second takes so much from a small processor that tracking skips webcam pictures: the
    head then hangs and leaps in quick movement. 30 with an attentive tracker looks far smoother."""
    return wanted if wanted > 0 else 60 if (threads or os.cpu_count() or 1) > 8 else 30


class App:
    def __init__(self, args) -> None:
        self.args, self.cfg = args, config.load()
        r = self.cfg["render"]
        if not glfw.init():
            raise RuntimeError("no display available")
        self.monitors = glfw.get_monitors()
        self.box = bool(getattr(args, "box", False))
        self.turn = 0
        self.screen = self.monitors[0]                      # where the clean fullscreen picture goes
        area = glfw.get_monitor_workarea(self.monitors[0])
        w = min(int(1280 * r["operator_scale"]), area[2] - 20)
        h = min(int(w * 0.5), area[3] - 60)
        self.operator = Pane("GNM mirror   |   " + HELP, (w, h), position=(area[0] + (area[2] - w) // 2, area[1] + 40))
        glfw.swap_interval(1)
        head = Head()
        self.bust = Bust(head)
        del head
        if self.box:
            self.screen = self.box_screen(r["audience_monitor"])
            self.turn = int(self.cfg["box"]["rotate"]) // 90 % 4
            mode = glfw.get_video_mode(self.screen).size
            shape = (args.shape if getattr(args, "shape", None) else box.screen_shape(mode.width, mode.height, self.turn * 90))
            self.scene, r = box.best_scene(self.operator.ctx, self.bust, r, shape, Scene)
            self.cfg["render"] = r
            self.guide = box.Guide(self.operator.ctx, self.scene.size, self.cfg["tracker"]["language"])
        else:
            self.scene = Scene(self.operator.ctx, self.bust, r)
        self.aspect = self.scene.size[0] / self.scene.size[1]
        self.store = Store()
        self.scene.set_look(self.store.look)
        self.settings = Settings(self.store, self.scene.set_look, self.box)
        self.overlay = Overlay(self.operator.ctx, self.settings)
        self.panel = self.operator.ctx.texture((bridge.IMAGE_W, bridge.IMAGE_H), 3)
        self.have_panel = False
        self.audience = None
        self.fullscreen_clean = False
        self.big_camera = False
        self.mesh_view = False
        glfw.set_key_callback(self.operator.window, self.on_key)
        glfw.set_char_callback(self.operator.window, lambda _w, code: self.settings.char(code))
        glfw.set_mouse_button_callback(self.operator.window, self.on_button)
        glfw.set_cursor_pos_callback(self.operator.window, lambda _w, x, y: self.settings.drag and self.settings.move(*self.mouse(x, y)))
        if len(self.monitors) > 1 and not args.windowed and not self.box:
            i = r["audience_monitor"]
            self.open_audience(self.monitors[i if 0 <= i < len(self.monitors) else 1])

        extra = (["--demo"] if args.demo else []) + (["--auto"] if args.auto else [])
        if self.box:
            extra += ["--box", "--surface", str(r["surface_particles"])]
        self.follow = Follower(self.bust.topology)
        self.reader = self.follow.reader
        self.reader.control["renderer_beat"] = now()
        self.reader.control["mirror"] = int(self.cfg["camera"]["mirror"])
        self.tracker = None if args.no_tracker else TrackerProcess(extra)
        self.pressed: dict[int, float] = {}
        self.quit = self.settings_shown = False
        self.frame_times: deque[float] = deque(maxlen=6000)
        self.ages: deque[tuple[float, float]] = deque(maxlen=6000)
        self.gpu_ms: deque[float] = deque(maxlen=600)
        self.last_stats = 0.0
        self.busy = 0
        if self.box and not args.windowed:
            self.toggle_fullscreen(True)

    def box_screen(self, wanted: int):
        """An upright screen if there is one, else the chosen one, else the second, else the only one."""
        if 0 <= wanted < len(self.monitors):
            return self.monitors[wanted]
        for m in self.monitors:
            size = glfw.get_video_mode(m).size
            if size.height > size.width:
                return m
        return self.monitors[min(1, len(self.monitors) - 1)]

    # -- windows and keys ---------------------------------------------------
    def open_audience(self, monitor) -> None:
        mode = glfw.get_video_mode(monitor)
        self.audience = Pane("GNM mirror", (mode.size.width, mode.size.height), monitor, self.operator.window)
        glfw.swap_interval(0)                               # only the operator window paces the loop
        glfw.set_input_mode(self.audience.window, glfw.CURSOR, glfw.CURSOR_HIDDEN)
        glfw.set_key_callback(self.audience.window, self.on_key)
        self.audience_texture = self.audience.ctx.external_texture(self.scene.out.glo, self.scene.size, 4, 0, "f1")
        glfw.make_context_current(self.operator.window)

    def toggle_fullscreen(self, on: bool) -> None:
        if on == self.fullscreen_clean:
            return
        win = self.operator.window
        if on:
            self._windowed = (*glfw.get_window_pos(win), *glfw.get_window_size(win))
            mode = glfw.get_video_mode(self.screen)
            glfw.set_window_monitor(win, self.screen, 0, 0, mode.size.width, mode.size.height, mode.refresh_rate)
        else:
            glfw.set_window_monitor(win, None, *self._windowed, 0)
        self.fullscreen_clean = on
        self.cursor()

    def cursor(self) -> None:
        hidden = self.fullscreen_clean and not self.settings.visible
        glfw.set_input_mode(self.operator.window, glfw.CURSOR, glfw.CURSOR_HIDDEN if hidden else glfw.CURSOR_NORMAL)

    def mouse(self, x: float, y: float) -> tuple[float, float]:
        w, h = glfw.get_window_size(self.operator.window)
        return self.overlay.to_panel(x / max(w, 1), y / max(h, 1), *glfw.get_framebuffer_size(self.operator.window), self.turn if self.fullscreen_clean else 0)

    def on_button(self, window, button, action, _mods) -> None:
        if button != glfw.MOUSE_BUTTON_LEFT:
            return
        if action == glfw.PRESS:
            self.settings.press(*self.mouse(*glfw.get_cursor_pos(window)))
        else:
            self.settings.release()

    def on_key(self, window, key, _scan, action, mods) -> None:
        if key == glfw.KEY_V and mods & glfw.MOD_CONTROL and action == glfw.PRESS and self.settings.hex is not None:
            self.settings.paste((glfw.get_clipboard_string(window) or b"").decode("utf-8", "ignore"))
            return
        if self.settings.key(key, action, mods):
            return
        if action != glfw.PRESS or now() - self.pressed.get(key, -1) < 0.25:
            return
        self.pressed[key] = now()
        c = self.reader.control
        if key == glfw.KEY_SPACE:
            c["start"] += 1
        elif key == glfw.KEY_R:
            c["reset"] += 1
        elif key == glfw.KEY_D:
            c["diagnostics"] ^= 1
        elif key == glfw.KEY_M:
            c["mirror"] ^= 1
        elif key == glfw.KEY_V:
            self.big_camera = not self.big_camera
        elif key == glfw.KEY_G:
            self.mesh_view = not self.mesh_view
        elif key == glfw.KEY_F:
            self.toggle_fullscreen(not self.fullscreen_clean)
        elif key == glfw.KEY_ESCAPE:
            self.toggle_fullscreen(False)
        elif key == glfw.KEY_Q:
            self.quit = True

    # -- per frame ----------------------------------------------------------
    def geometry(self, t: float) -> bridge.Status:
        f = self.follow
        status = f.update(t)
        if f.relief_new:
            self.scene.set_likeness(None if f.relief is None else decode(f.relief))
            f.relief_new = False
        if f.positions is not None:
            self.scene.set_mesh(f.positions, f.normals, f.fresh)
            f.fresh = False
        elif self.scene.has_mesh:
            self.scene.clear_mesh()
        return status

    def run(self) -> None:
        if sys.platform == "win32":                         # screen stays on while this runs; Windows drops the request at exit
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x1 | 0x2)
        began = previous = now()
        self.cap, due = 1 / picture_rate(self.cfg["render"]["max_fps"]), now()
        self.automatic = not self.cfg["render"]["max_fps"]
        actions = list(self.args.press or [])
        while not self.quit and not glfw.window_should_close(self.operator.window):
            t = now()
            dt = float(np.clip(t - previous, 0.001, 0.05))
            previous = t
            glfw.poll_events()
            while actions and t - began >= actions[0][0]:   # scripted keys for automated runs
                _, key, mods = actions.pop(0)
                self.on_key(self.operator.window, key, 0, glfw.PRESS, mods)
            self.settings.tick(t)
            if self.settings.visible != self.settings_shown:
                self.settings_shown = self.settings.visible
                self.cursor()
            status = self.geometry(t)
            gather, release = self.follow.gather, self.follow.release
            mirror = bool(self.reader.control["mirror"][0])
            self.scene.step(t - began + 20, dt, gather, release, self.follow.soft, mirror)
            self.scene.draw(t - began + 20, gather, mirror, self.mesh_view, release)
            if self.box and self.cfg["box"]["messages"]:
                self.guide.draw(self.scene.out_fbo, t, status, status.hint)
            image = self.reader.image()
            if image is not None:
                self.panel.write(image[::-1].tobytes())          # GL rows start at the bottom
                self.have_panel = True
            self.present()
            self.gpu_ms.append((now() - t) * 1000)
            if self.audience:
                self.operator.ctx.finish()
                glfw.make_context_current(self.audience.window)
                self.audience.ctx.screen.use()
                self.audience.ctx.clear()
                size = glfw.get_framebuffer_size(self.audience.window)
                self.audience.show(self.audience_texture, (0, 0, *size), self.aspect, True)
                glfw.swap_buffers(self.audience.window)
                glfw.make_context_current(self.operator.window)
            glfw.swap_buffers(self.operator.window)
            done = now()
            self.frame_times.append(done)
            if gather >= 0 and self.follow.captured is not None:
                self.ages.append((done, (done - self.follow.captured) * 1000))
            self.stats(done)
            if self.tracker:
                self.tracker.supervise(status.alive)
            if self.args.seconds and done - began > self.args.seconds:
                break
            # Own steady clock: not every driver honours a swap interval of two refreshes in a window.
            due = self.pace(max(due + self.cap, now() - self.cap))

    def pace(self, due: float) -> float:
        """Until the next picture is due. An even beat matters more than showing a new head a few milliseconds sooner."""
        time.sleep(max(due - now(), 0))
        return due

    def present(self) -> None:
        ctx = self.operator.ctx
        ctx.screen.use()
        w, h = glfw.get_framebuffer_size(self.operator.window)
        ctx.viewport = (0, 0, w, h)
        ctx.clear(0.0, 0.0, 0.0)
        if self.fullscreen_clean:
            self.operator.show(self.scene.out, (0, 0, w, h), 1 / self.aspect if self.turn % 2 else self.aspect, True, self.turn)
        else:
            split = int(w * (0.30 if self.big_camera else 0.52))
            self.operator.show(self.scene.out, (0, 0, split - 2, h), self.aspect, not self.box)
            if self.have_panel:
                self.operator.show(self.panel, (split, 0, w - split, h), 16 / 9, False)
        if self.settings.visible and w > 40 and h > 40:
            self.overlay.draw(w, h, self.turn if self.fullscreen_clean else 0)

    def stats(self, t: float) -> None:
        if t - self.last_stats < 0.5:
            return
        self.last_stats = t
        c = self.reader.control
        recent = [a for a in self.frame_times if t - a < 2]
        ages = [a for s, a in self.ages if t - s < 30]
        c["renderer_beat"] = t
        self.ease(t, recent, ages)
        c["present_fps"] = (len(recent) - 1) / max(recent[-1] - recent[0], 1e-6) if len(recent) > 2 else 0
        c["age_median_ms"], c["age_p95_ms"] = np.percentile(ages, [50, 95]) if ages else (0, 0)

    def ease(self, t: float, recent: list[float], ages: list[float]) -> None:
        """An even 30 looks better than an uneven 60. Drops once, when this computer has too much else to do."""
        if not self.automatic or self.cap > 1 / 45 or t - self.frame_times[0] < 6 or len(recent) < 5:
            return
        late = float(np.mean(np.diff(recent) > 1.4 * self.cap))
        behind = len(ages) > 200 and float(np.median(ages[-200:])) > 150
        self.busy = self.busy + 1 if late > 0.2 or behind else 0
        if self.busy >= 4:                                  # for two seconds, not just a hiccup
            self.cap = 1 / 30
            print(f"30 pictures per second from now on: {late:.0%} came late" + (", tracking fell behind" if behind else ""), flush=True)

    def report(self) -> dict:
        t = np.diff(np.array(self.frame_times)) * 1000
        ages = [a for _, a in self.ages]
        pct = lambda x: [round(float(v), 1) for v in np.percentile(x, [50, 95])] if len(x) else None
        late = 1250 * self.cap
        return dict(presented_fps=round(1000 / float(np.mean(t)), 1) if len(t) else 0, missed_refresh_percent=round(100 * float(np.mean(t > late)), 1) if len(t) else 0, frame_interval_ms_p50_p95=pct(t),
                    frame_age_ms_p50_p95=pct(ages), cpu_submit_ms_p50_p95=pct(list(self.gpu_ms)),
                    tracker_restarts=self.tracker.restarts if self.tracker else 0, rejected=self.reader.rejected,
                    states=[(round(a - self.follow.states[0][0], 2), s) for a, s in self.follow.states])

    def close(self) -> None:
        self.settings.commit()
        self.reader.control["quit"] += 1
        if self.tracker:
            self.tracker.stop()
        self.follow.close()
        glfw.terminate()


def scripted_key(text: str) -> tuple[float, int, int]:
    when, name = text.split(":")
    *held, key = name.upper().split("+")
    return float(when), getattr(glfw, "KEY_" + key), sum(getattr(glfw, "MOD_" + m) for m in held)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="synthetic performer, no webcam")
    ap.add_argument("--auto", action="store_true", help="with --demo: scan without waiting for SPACE")
    ap.add_argument("--windowed", action="store_true", help="never open the external audience screen")
    ap.add_argument("--box", action="store_true", help="hologram box: one full screen, visitors are scanned by themselves")
    ap.add_argument("--shape", type=lambda v: tuple(map(int, v.split("x"))), help="with --box: pretend the screen has this size, e.g. 1080x1920")
    ap.add_argument("--seconds", type=float, default=0)
    ap.add_argument("--report", type=Path, help="write measured timings as JSON on exit")
    ap.add_argument("--no-tracker", action="store_true", help="attach to a tracker that is already running")
    ap.add_argument("--press", type=scripted_key, action="append", help="scripted key for tests, e.g. 5:SPACE or 6:SHIFT+P")
    args = ap.parse_args()
    app = App(args)
    try:
        app.run()
        if args.report:
            args.report.write_text(json.dumps(app.report(), indent=2), encoding="utf-8")
    finally:
        app.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
