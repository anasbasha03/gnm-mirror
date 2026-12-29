"""Hologram box: one full screen, no operator. Visitors are scanned by themselves and guided by a line of text."""
from __future__ import annotations

import time

import moderngl
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .preview import _font
from .session import HINTS, STEPS, TEXT, State

BUDGET_MS = 14.0             # drawing time that leaves enough of each 33 ms for tracking on a shared processor
SIXTY_MS = 7.0               # above this never 60 pictures per second
FINEST_MS = 5.0              # the densest picture only where it costs next to nothing: otherwise quick movement lags at times
LEVELS = ((1.0, 786432), (1.0, 393216), (0.75, 393216), (0.60, 262144))        # picture scale, surface particles
LONGEST = 1920               # pixels; beyond this only the scaling of the screen is asked for more
FADE_S, SETTLE_S = 0.14, 0.20
INK = (196, 236, 255)

WORDS = {
    "en": dict(warm="One moment", ready="Look at the screen", none="Step in front of the screen", poor="Look at the screen",
               close="Come a little closer", light="A little more light, please", bright="Too much light on your face",
               camera="Webcam not connected", fit="Let us try once more"),
    "fr": dict(warm="Un instant", ready="Regardez l'écran", none="Placez-vous devant l'écran", poor="Regardez l'écran",
               close="Approchez-vous un peu", light="Un peu plus de lumière", bright="Trop de lumière sur le visage",
               camera="Webcam non connectée", fit="Essayons encore une fois"),
}


def screen_shape(width: int, height: int, rotate: int) -> tuple[int, int]:
    """The shape of the picture as seen by a visitor."""
    return (height, width) if rotate % 180 else (width, height)


def picture_size(shape: tuple[int, int], scale: float) -> tuple[int, int]:
    k = min(LONGEST / max(shape), 1) * scale
    return tuple(max(int(round(v * k / 2)) * 2, 2) for v in shape)


def best_scene(ctx, bust, render: dict, shape: tuple[int, int], build, levels=LEVELS):
    """The finest picture this computer draws in time. Returns the scene and its render settings."""
    head = bust.head
    v = np.concatenate([head.template, bust.shoulders(head.template, head.template)]).astype(np.float32)
    n = bust.normals(v).astype(np.float32)
    for i, (scale, particles) in enumerate(levels):
        w, h = picture_size(shape, scale)
        cfg = render | dict(width=w, height=h, surface_particles=particles, box=True)
        scene = build(ctx, bust, cfg)
        scene.set_mesh(v, n, True)
        times = []
        for k in range(10):
            began = time.perf_counter()
            scene.step(k / 30, 1 / 30, 3 + k / 30, -1)
            scene.draw(k / 30, 3 + k / 30)
            ctx.finish()
            times.append((time.perf_counter() - began) * 1000)
        cost = float(np.median(times[3:]))
        print(f"box: {w} x {h}, {particles} particles: {cost:.1f} ms", flush=True)
        if cost <= (FINEST_MS if i == 0 and len(levels) > 1 else BUDGET_MS) or i == len(levels) - 1:
            scene.clear_mesh()
            scene.primed = scene.settled = False
            if cost > SIXTY_MS and not cfg["max_fps"]:
                cfg["max_fps"] = 30
            return scene, cfg
        scene.release()


class Guide:
    """What the visitor should do now: one short line and ten dots, drawn into the lower part of the picture."""

    def __init__(self, ctx, size: tuple[int, int], language: str) -> None:
        self.size = size
        self.words = TEXT[language] | WORDS[language]
        w, h = size
        self.strip = w, int(min(h * 0.12, w * 0.16)) // 2 * 2
        self.texture = ctx.texture(self.strip, 4)
        self.program = ctx.program(
            vertex_shader="#version 330\nuniform vec2 uSpan; out vec2 vUV;\nvoid main() { vUV = vec2(gl_VertexID & 1, gl_VertexID >> 1);"
                          " gl_Position = vec4(vUV.x * 2.0 - 1.0, mix(uSpan.x, uSpan.y, vUV.y) * 2.0 - 1.0, 0.0, 1.0); }",
            fragment_shader="#version 330\nuniform sampler2D uText; uniform float uShow; in vec2 vUV; out vec4 c;\n"
                            "void main() { c = texture(uText, vUV) * uShow; }")
        self.vao = ctx.vertex_array(self.program, [])
        self.ctx = ctx
        self.shown = self.wanted = ("", 0)
        self.since, self.level, self.t = 0.0, 0.0, 0.0
        self.fonts: dict[int, ImageFont.FreeTypeFont] = {}

    def line(self, state: State, progress: int, hint: int) -> tuple[str, int]:
        if state not in (State.WARMUP, State.IDLE, State.CALIBRATE, State.LOST) or not 0 < hint <= len(HINTS):
            return "", 0
        return self.words[HINTS[hint - 1]], (progress + 1 if state == State.CALIBRATE else 0)

    def paint(self, text: str, dots: int) -> np.ndarray:
        w, h = self.strip
        image = Image.new("L", (w, h))
        draw = ImageDraw.Draw(image)
        size = int(h * 0.44)
        while text:
            font = self.fonts.setdefault(size, _font(size, False))
            x0, _, x1, _ = font.getbbox(text)
            if x1 - x0 <= w * 0.80 or size < 12:
                draw.text((w / 2, h * 0.34), text, fill=255, font=font, anchor="mm")
                break
            size = int(size * 0.92)
        if dots:                                            # dots - 1 of ten steps are done
            r, gap = h * 0.035, h * 0.20
            for i in range(STEPS):
                x, y = w / 2 + (i - (STEPS - 1) / 2) * gap, h * 0.82
                draw.ellipse((x - r, y - r, x + r, y + r), fill=255 if i < dots - 1 else 60)
        a = np.asarray(image, np.float32)[..., None] / 255
        return np.concatenate([a * np.float32(INK), a * 255], 2).astype(np.uint8)[::-1]

    def draw(self, target, t: float, status, hint: int) -> None:
        dt, self.t = min(t - self.t, 0.1), t
        new = self.line(State(status.state), status.progress, hint) if status.alive else (self.words["warm"], 0)
        if new[0] != self.wanted[0]:
            self.since = t
        self.wanted = new
        change = self.wanted[0] != self.shown[0]
        # Leave a line up for a moment: hints that flicker cannot be read.
        go = change and (t - self.since >= SETTLE_S or not self.wanted[0])
        self.level = float(np.clip(self.level + (-dt if go or not self.shown[0] else dt) / FADE_S, 0, 1))
        if (go and self.level <= 0) or (not change and self.wanted != self.shown):
            self.shown = self.wanted
            self.texture.write(np.ascontiguousarray(self.paint(*self.shown)).tobytes())
        if self.level <= 0 or not self.shown[0]:
            return
        target.use()
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
        self.texture.use(0)
        low = 0.055
        self.program["uText"], self.program["uShow"] = 0, self.level * self.level * (3 - 2 * self.level)
        self.program["uSpan"] = low, low + self.strip[1] / self.size[1]
        self.vao.render(moderngl.TRIANGLE_STRIP, 4)
        self.ctx.disable(moderngl.BLEND)
