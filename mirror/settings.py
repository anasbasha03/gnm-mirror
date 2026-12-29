"""The settings: a panel over the live picture, behind a password. Shift+P opens and closes it.

It knows nothing about windows: mirror/app.py hands over keys and mouse positions and shows the picture that `paint` returns.
Every change shows at once and is saved by itself.
"""
from __future__ import annotations

import colorsys
import hashlib
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import glfw
import numpy as np
from PIL import Image, ImageDraw

from .look import COLOURS, PAGES, SETTINGS, SLOTS, THEMES, Look, Store, as_hex, rgb, theme
from .preview import _font

# Keeps visitors and testers out of the panel. Not a safe: whoever can edit the program's files can also edit look.json.
# From source the password is 1234. For your own, put  PASSWORD = "<scrambled>"  into mirror/private.py, which git ignores:
#     python -c "from mirror.settings import scramble; print(scramble('your four digits'))"
try:
    from .private import PASSWORD
except ImportError:
    PASSWORD = "57071b21672b579567ac92d55eb3e944"
DIGITS = 4
TRIES, WAIT_S = 5, 30.0       # wrong passwords in a row, then a pause
ASK_S, IDLE_S = 20.0, 600.0   # closes by itself after so long without a key or click: the question, the open panel
SAVE_S = 0.6                  # after the last change

WIDTH, HEIGHT, ASK_HEIGHT = 372, 632, 196
TABS = ("Looks", *PAGES)
MARGIN = 20
TOP = 108                     # where the content of a page begins
GLASS, EDGE = (10, 12, 22, 240), (52, 62, 92, 255)
FIELD, RAIL = (24, 29, 46, 255), (44, 52, 78, 255)
INK, DIM, ACCENT, ALARM = (234, 241, 255, 255), (146, 158, 188, 255), (110, 212, 255, 255), (255, 138, 128, 255)
TONES = ("Hue", "Strength", "Brightness")


def scramble(password: str) -> str:
    return hashlib.sha256(b"gnm mirror settings " + password.encode()).hexdigest()[:32]


@dataclass(frozen=True)
class Item:
    """Something that can be clicked or reached with the arrow keys."""
    kind: str
    key: str | int
    x: float
    y: float
    w: float
    h: float

    def holds(self, x: float, y: float) -> bool:
        return self.x <= x < self.x + self.w and self.y <= y < self.y + self.h


@lru_cache(256)
def _mask(w: int, h: int, r: int) -> Image.Image:
    big = Image.new("L", (w * 4, h * 4))
    ImageDraw.Draw(big).rounded_rectangle((0, 0, w * 4 - 1, h * 4 - 1), r * 4, fill=255)
    return big.resize((w, h), Image.BOX)


class Settings:
    def __init__(self, store: Store, apply: Callable[[Look], None], box: bool = False) -> None:
        self.store, self.apply, self.box = store, apply, box
        self.mode = "closed"                                # closed | ask | open
        self.page = TABS[0]
        self.wrong, self.pause = 0, 0.0
        self.t = self.touched = 0.0
        self.scale, self.pane = 1.0, None
        self.trouble = ""
        self.save_at: float | None = None
        self._start()

    def _start(self) -> None:
        self.typed, self.note = "", ""
        self.before: list[Look] = []                        # for "Undo"
        self.focus: Item | None = None
        self.by_keys = False                                # the frame around the focus only shows for somebody who uses the keyboard
        self.drag: Item | None = None
        self.hex: str | None = None                         # colour code being typed
        self.turn_to(self.page)

    # -- state --------------------------------------------------------------
    @property
    def visible(self) -> bool:
        return self.mode != "closed"

    @property
    def size(self) -> tuple[int, int]:
        return WIDTH, HEIGHT if self.mode == "open" else ASK_HEIGHT

    def close(self) -> None:
        self.commit()
        self.mode, self.drag, self.hex, self.typed = "closed", None, None, ""
        self.dirty = True

    def commit(self) -> None:
        if self.save_at is not None:
            self.save_at = None
            self.trouble = self.store.save()
            self.dirty = True

    def tick(self, t: float) -> None:
        self.t = t
        if self.save_at is not None and t >= self.save_at and self.drag is None:
            self.commit()
        if self.mode == "ask" and self.pause and t >= self.pause:
            self.pause, self.wrong, self.note, self.dirty = 0.0, 0, "", True
        if self.visible and t - self.touched > (ASK_S if self.mode == "ask" else IDLE_S):
            self.close()

    def turn_to(self, page: str) -> None:
        self.page = page
        self.colour = next((s.key for s in PAGES.get(page, ()) if s.is_colour), None)      # the one whose tones are open
        self.hex, self.focus, self.dirty = None, None, True
        self._tones()

    def _tones(self) -> None:
        """Hue, strength, brightness of the open colour. Kept apart from it: a grey has no hue, but the slider should stay where it was."""
        self.tones = list(colorsys.rgb_to_hsv(*(c / 255 for c in rgb(self.store.look[self.colour])))) if self.colour else [0.0, 0.0, 0.0]

    def set(self, look: Look, step: bool = True) -> None:
        """`step`: something of its own to undo; False while a slider is being dragged."""
        if look == self.store.look:
            return
        if step:
            self.before = self.before[-99:] + [self.store.look]
        self.store.look = look
        self.apply(look)
        self.save_at, self.dirty = self.t + SAVE_S, True

    def undo(self) -> None:
        if self.before:
            self.set(self.before.pop(), step=False)
            self._tones()

    # -- what is where --------------------------------------------------------
    def items(self) -> list[Item]:
        inner = WIDTH - 2 * MARGIN
        out = [Item("close", "", WIDTH - 52, 8, 44, 44)]
        x = MARGIN - 8.0
        for name in TABS:
            w = _face(14, True).getlength(name) + 16
            out.append(Item("tab", name, x, 56, w, 36))
            x += w
        y = float(TOP)
        if self.page == "Looks":
            half = (inner - 10) / 2
            for i, name in enumerate(THEMES):
                out.append(Item("theme", name, MARGIN + (half + 10) * (i % 2), y + 24 + 54 * (i // 2), half, 46))
            y += 24 + 54 * -(-len(THEMES) // 2) + 14
            third = (inner - 10 * (SLOTS - 1)) / SLOTS
            for i in range(SLOTS):
                if self.store.kept[i]:
                    out.append(Item("drop", i, MARGIN + (third + 10) * i + third - 26, y + 24, 26, 26))
                out.append(Item("slot", i, MARGIN + (third + 10) * i, y + 24, third, 72))
        else:
            for s in PAGES[self.page]:
                if s.is_colour:
                    if s.key == self.colour:
                        out.append(Item("hex", s.key, WIDTH - MARGIN - 136, y + 5, 80, 28))
                    out.append(Item("colour", s.key, MARGIN, y, inner, 38))
                    y += 40
                    if s.key == self.colour:
                        for i in range(3):
                            out.append(Item("tone", i, MARGIN + 82, y + 33 * i, inner - 82, 32))
                        y += 33 * 3 + 6
                else:
                    out.append(Item("slider", s.key, MARGIN, y + 16, inner, 30))
                    y += 47
        out.append(Item("undo", "", MARGIN, HEIGHT - 50, 70, 32))
        out.append(Item("original", "", MARGIN + 80, HEIGHT - 50, 112, 32))
        return out

    def at(self, x: float, y: float) -> Item | None:
        return next((i for i in self.items() if i.holds(x, y)), None) if self.mode == "open" else None

    # -- mouse, in the units of `size` -----------------------------------------
    def press(self, x: float, y: float) -> bool:
        """True when the click belongs to the panel."""
        if not self.visible or not (0 <= x < self.size[0] and 0 <= y < self.size[1]):
            return False
        self.touched, self.by_keys = self.t, False
        item = self.at(x, y)
        if self.hex is not None and (item is None or item.kind != "hex"):
            self._take_hex()
        self.dirty = True
        if item is None:
            return True
        self.focus = item
        if item.kind in ("slider", "tone"):
            self.before = self.before[-99:] + [self.store.look]
            self.drag = item
            self.move(x, y)
        else:
            self.do(item)
        return True

    def move(self, x: float, _y: float) -> None:
        if self.drag is None:
            return
        self.touched = self.t
        i = self.drag
        f = float(np.clip((x - i.x - 9) / (i.w - 18), 0, 1))
        if i.kind == "tone":
            self.tone(i.key, f, step=False)
            return
        s = SETTINGS[i.key]
        value = s.low + f * (s.high - s.low)
        if abs(value - s.default) < 0.015 * (s.high - s.low):       # the usual value is easy to find again
            value = s.default
        self.set(self.store.look.change(**{s.key: round(value, 2)}), step=False)

    def release(self) -> None:
        if self.drag is not None:
            self.drag = None
            if self.before and self.before[-1] == self.store.look:
                self.before.pop()

    def tone(self, which: int, f: float, step: bool = True) -> None:
        self.tones[which] = f
        h, s, v = self.tones
        self.set(self.store.look.change(**{self.colour: "#%02x%02x%02x" % tuple(round(c * 255) for c in colorsys.hsv_to_rgb(min(h, 0.9999), s, v))}), step)
        self.dirty = True

    def do(self, item: Item) -> None:
        kind, key, look = item.kind, item.key, self.store.look
        if kind == "close":
            self.close()
        elif kind == "tab":
            self.turn_to(key)
        elif kind == "theme":
            self.set(look.change(**theme(key)))
        elif kind == "slot":
            if self.store.kept[key]:
                self.set(self.store.kept[key])
            else:
                self.store.kept[key], self.save_at = look, self.t
        elif kind == "drop":
            self.store.kept[key], self.save_at = None, self.t
        elif kind == "colour":
            self.colour = key
            self._tones()
        elif kind == "hex":
            self.hex = ""
        elif kind == "undo":
            self.undo()
        elif kind == "original":
            self.set(Look())
            self._tones()
        self.dirty = True

    # -- keys -------------------------------------------------------------------
    def key(self, key: int, action: int, mods: int = 0) -> bool:
        """True when the key was meant for the settings and must not reach the program."""
        if key == glfw.KEY_P and mods & glfw.MOD_SHIFT:
            if action == glfw.PRESS:
                self.touched = self.t
                if self.visible:
                    self.close()
                else:
                    self._start()
                    self.mode = "ask"
                    self.note = "Too many tries. Please wait." if self.pause else ""
            return True
        if not self.visible:
            return False
        if action == glfw.RELEASE:
            return False
        self.touched = self.t
        if self.mode == "ask":
            self._ask(key, action)
            return True
        if self.hex is not None:
            if key in (glfw.KEY_ENTER, glfw.KEY_KP_ENTER, glfw.KEY_TAB):
                self._take_hex()
            elif key == glfw.KEY_ESCAPE:
                self.hex = None
            elif key == glfw.KEY_BACKSPACE:
                self.hex = self.hex[:-1]
            self.dirty = True
            return True
        if key == glfw.KEY_ESCAPE:
            self.close()
        elif key == glfw.KEY_TAB:
            self.turn_to(TABS[(TABS.index(self.page) + (-1 if mods & glfw.MOD_SHIFT else 1)) % len(TABS)])
        elif key == glfw.KEY_Z and mods & glfw.MOD_CONTROL:
            self.undo()
        elif key in (glfw.KEY_UP, glfw.KEY_DOWN):
            self._walk(1 if key == glfw.KEY_DOWN else -1)
        elif key in (glfw.KEY_LEFT, glfw.KEY_RIGHT):
            self._nudge((1 if key == glfw.KEY_RIGHT else -1) * (5 if mods & glfw.MOD_SHIFT else 1), action)
        elif key in (glfw.KEY_ENTER, glfw.KEY_KP_ENTER):
            if self.focus and self.focus.kind not in ("slider", "tone"):
                self.do(self.focus)
        elif key == glfw.KEY_DELETE and self.focus and self.focus.kind == "slot" and self.store.kept[self.focus.key]:
            self.do(Item("drop", self.focus.key, 0, 0, 0, 0))
        else:
            return False                                    # scan, mirror, fullscreen and so on still work beside the open panel
        self.dirty = True
        return True

    def char(self, code: int) -> None:
        if self.hex is None or self.mode != "open":
            return
        c = chr(code).lower()
        if c in "#0123456789abcdef" and len(self.hex) < 7:
            self.hex += c
            self.touched, self.dirty = self.t, True
            if as_hex(self.hex) and len(self.hex.lstrip("#")) == 6:
                self._take_hex()

    def paste(self, text: str) -> None:
        if self.hex is not None and as_hex(text):
            self.hex = as_hex(text)
            self._take_hex()

    def _take_hex(self) -> None:
        colour, self.hex = as_hex(self.hex), None
        if colour:
            self.set(self.store.look.change(**{self.colour: colour}))
            self._tones()
        self.dirty = True

    def _ask(self, key: int, action: int) -> None:
        self.dirty = True
        if key == glfw.KEY_ESCAPE:
            self.close()
        elif self.pause or action != glfw.PRESS:
            return
        elif key == glfw.KEY_BACKSPACE:
            self.typed = self.typed[:-1]
        else:
            digit = key - glfw.KEY_0 if glfw.KEY_0 <= key <= glfw.KEY_9 else key - glfw.KEY_KP_0 if glfw.KEY_KP_0 <= key <= glfw.KEY_KP_9 else None
            if digit is None:
                return
            self.typed, self.note = self.typed + str(digit), ""
            if len(self.typed) < DIGITS:
                return
            if scramble(self.typed) == PASSWORD:
                self.mode, self.typed, self.wrong = "open", "", 0
                return
            self.typed, self.wrong = "", self.wrong + 1
            self.note = "Wrong password"
            if self.wrong >= TRIES:
                self.pause, self.note = self.t + WAIT_S, "Too many tries. Please wait."

    def _walk(self, by: int) -> None:
        reach = [i for i in self.items() if i.kind not in ("close", "tab", "drop", "hex")]
        was = next((n for n, i in enumerate(reach) if self.focus and (i.kind, i.key) == (self.focus.kind, self.focus.key)), None)
        self.focus = reach[(0 if by > 0 else -1) if was is None else (was + by) % len(reach)]
        self.by_keys = True

    def _nudge(self, by: int, action: int) -> None:
        i = self.focus
        if i is None or i.kind not in ("slider", "tone"):
            self._walk(1 if by > 0 else -1)
            return
        self.by_keys = True
        first = action == glfw.PRESS                        # holding the key down is one step to undo
        if i.kind == "tone":
            f = self.tones[i.key] + by / 100
            self.tone(i.key, f % 1.0 if i.key == 0 else float(np.clip(f, 0, 1)), first)
        else:
            s = SETTINGS[i.key]
            self.set(self.store.look.change(**{s.key: round(self.store.look[s.key] + by * (0.01 if s.high - s.low < 1.2 else 0.05), 2)}), first)

    # -- picture ------------------------------------------------------------------
    def paint(self, scale: float) -> np.ndarray:
        """RGBA, top row first."""
        self.scale, self.dirty = scale, False
        w, h = self.size
        if self.pane is None or self.pane[0] != (w, h, scale):      # the empty panel; everything else is drawn anew
            self.image = Image.new("RGBA", (round(w * scale), round(h * scale)), (0, 0, 0, 0))
            self.plate(0, 0, w, h, 16, EDGE)
            self.plate(1, 1, w - 2, h - 2, 15, GLASS)
            self.pane = (w, h, scale), self.image
        self.image = self.pane[1].copy()
        self.pen = ImageDraw.Draw(self.image)
        (self._paint_open if self.mode == "open" else self._paint_ask)()
        return np.asarray(self.image)

    def plate(self, x, y, w, h, r, fill) -> None:
        k = self.scale
        x0, y0, x1, y1 = round(x * k), round(y * k), round((x + w) * k), round((y + h) * k)
        if x1 > x0 and y1 > y0:
            r = min(round(r * k), (x1 - x0) // 2, (y1 - y0) // 2)
            self.image.paste(fill if not isinstance(fill, Image.Image) else fill.resize((x1 - x0, y1 - y0), Image.BILINEAR),
                             (x0, y0, x1, y1), _mask(x1 - x0, y1 - y0, r))

    def words(self, x, y, text, colour=INK, size=14, bold=False, anchor="lm") -> None:
        if text:
            mask, (dx, dy) = _text(text, max(round(size * self.scale), 8), bold, anchor)
            self.image.paste(colour, (round(x * self.scale) + dx, round(y * self.scale) + dy), mask)

    def _paint_ask(self) -> None:
        self.words(WIDTH / 2, 34, "Settings", size=20, bold=True, anchor="mm")
        self.words(WIDTH / 2, 64, "Enter the password", DIM, anchor="mm")
        for i in range(DIGITS):
            x = WIDTH / 2 + (i - (DIGITS - 1) / 2) * 50
            self.plate(x - 20, 86, 40, 44, 9, ACCENT if i == len(self.typed) and not self.pause else EDGE)
            self.plate(x - 18.5, 87.5, 37, 41, 8, FIELD)
            if i < len(self.typed):
                self.plate(x - 5, 103, 10, 10, 5, INK)
        self.words(WIDTH / 2, 158, self.note or "Esc closes this", ALARM if self.note else DIM, 13, anchor="mm")

    def _paint_open(self) -> None:
        self.words(MARGIN, 32, "Settings", size=20, bold=True)
        self.words(MARGIN + 92, 34, "Customization", DIM)
        for i in self.items():
            getattr(self, "_" + i.kind, lambda _: None)(i)
            if self.by_keys and self.focus and (i.kind, i.key) == (self.focus.kind, self.focus.key) and i.kind != "drop":
                k = self.scale
                self.pen.rounded_rectangle([round(v * k) for v in (i.x - 5, i.y - 1, i.x + i.w + 5, i.y + i.h + 1)], round(9 * k), outline=ACCENT, width=max(round(1.5 * k), 1))
        self.plate(MARGIN, 92, WIDTH - 2 * MARGIN, 1, 0, EDGE)
        if self.page == "Looks":
            self.words(MARGIN, TOP + 8, "Color themes", DIM, 13)
            self.words(MARGIN, TOP + 262, "Your own looks", DIM, 13)
            self.words(MARGIN, TOP + 376, "A theme changes only the colors.", DIM, 13)
            self.words(MARGIN, TOP + 396, "Your own looks remember everything you set.", DIM, 13)
        if self.page == "Background" and self.box:
            for n, line in enumerate(("In a hologram box, black is invisible: the head floats.", "Any other background lights up the whole screen.")):
                self.words(MARGIN, HEIGHT - 116 + 20 * n, line, DIM, 13)
        self.plate(MARGIN, HEIGHT - 64, WIDTH - 2 * MARGIN, 1, 0, EDGE)
        text = "Not saved" if self.trouble else "Saving" if self.save_at is not None else "Saved"
        self.words(WIDTH - MARGIN, HEIGHT - 34, text, ALARM if self.trouble else DIM, 13, anchor="rm")
        if self.trouble:
            self.words(WIDTH - MARGIN, HEIGHT - 76, f"look.json: {self.trouble}"[:52], ALARM, 12, anchor="rm")

    def _close(self, i: Item) -> None:
        k, (x, y) = self.scale, (i.x + i.w / 2, i.y + i.h / 2)
        for s in (-1, 1):
            self.pen.line([(x - 6) * k, (y - 6 * s) * k, (x + 6) * k, (y + 6 * s) * k], fill=DIM, width=max(round(1.8 * k), 1))

    def _tab(self, i: Item) -> None:
        here = i.key == self.page
        self.words(i.x + i.w / 2, i.y + 16, i.key, INK if here else DIM, 14, True, "mm")
        if here:
            self.plate(i.x + 8, i.y + 34, i.w - 16, 3, 1.5, ACCENT)

    def _dots(self, look: Look, x: float, y: float, size: float = 14) -> None:
        for n, key in enumerate(("cool", "warm", "highlight")):
            self.plate(x + n * (size - 4), y - size / 2, size, size, size / 2, (*rgb(look[key]), 255))

    def _theme(self, i: Item) -> None:
        full = Look(theme(i.key))
        here = all(self.store.look[c] == full[c] for c in COLOURS)
        self.plate(i.x, i.y, i.w, i.h, 10, ACCENT if here else EDGE)
        self.plate(i.x + 1.5, i.y + 1.5, i.w - 3, i.h - 3, 9, FIELD)
        self._dots(full, i.x + 13, i.y + i.h / 2)
        self.words(i.x + 60, i.y + i.h / 2, i.key)

    def _slot(self, i: Item) -> None:
        kept = self.store.kept[i.key]
        here = kept is not None and kept == self.store.look
        self.plate(i.x, i.y, i.w, i.h, 10, ACCENT if here else EDGE)
        self.plate(i.x + 1.5, i.y + 1.5, i.w - 3, i.h - 3, 9, FIELD if kept else GLASS)
        if kept:
            self._dots(kept, i.x + 12, i.y + 24)
            self.words(i.x + 12, i.y + 52, f"Look {i.key + 1}")
            k, x, y = self.scale, i.x + i.w - 13, i.y + 13
            for s in (-1, 1):
                self.pen.line([(x - 3.5) * k, (y - 3.5 * s) * k, (x + 3.5) * k, (y + 3.5 * s) * k], fill=DIM, width=max(round(1.4 * k), 1))
        else:
            self.words(i.x + i.w / 2, i.y + 27, "+", DIM, 22, anchor="mm")
            self.words(i.x + i.w / 2, i.y + 51, "Keep this", DIM, 13, anchor="mm")

    def _track(self, i: Item, f: float, fill=None, knob=INK, tick: float | None = None) -> None:
        y, x0, w = i.y + i.h / 2, i.x + 9, i.w - 18
        if fill is None:
            self.plate(x0 - 3, y - 2.5, w + 6, 5, 2.5, RAIL)
            if tick is not None:
                self.plate(x0 + tick * w - 1, y - 6, 2, 12, 1, RAIL)
            self.plate(x0 - 3, y - 2.5, f * w + 6, 5, 2.5, ACCENT)
        else:
            self.plate(x0 - 5, y - 6, w + 10, 12, 6, EDGE)
            self.plate(x0 - 4, y - 5, w + 8, 10, 5, fill)
        self.plate(x0 + f * w - 9.5, y - 9.5, 19, 19, 9.5, GLASS[:3] + (255,))
        self.plate(x0 + f * w - 8, y - 8, 16, 16, 8, INK)
        if fill is not None:
            self.plate(x0 + f * w - 5.5, y - 5.5, 11, 11, 5.5, knob)

    def _slider(self, i: Item) -> None:
        s, value = SETTINGS[i.key], self.store.look[i.key]
        at = lambda v: (v - s.low) / (s.high - s.low)
        self.words(i.x, i.y - 7, s.label)
        self.words(i.x + i.w, i.y - 7, f"{value * 100:{'+' if s.unit == '+%' and value else ''}.0f} %", INK if value != s.default else DIM, anchor="rm")
        self._track(i, at(value), tick=at(s.default))

    def _colour(self, i: Item) -> None:
        here, value = i.key == self.colour, self.store.look[i.key]
        self.words(i.x, i.y + 19, SETTINGS[i.key].label)
        if not here:
            self.words(WIDTH - MARGIN - 60, i.y + 19, value, DIM, 13, anchor="rm")
        self.plate(WIDTH - MARGIN - 46, i.y + 5, 46, 28, 8, ACCENT if here else EDGE)
        self.plate(WIDTH - MARGIN - 44.5, i.y + 6.5, 43, 25, 7, (*rgb(value), 255))

    def _hex(self, i: Item) -> None:
        typing = self.hex is not None
        self.plate(i.x, i.y, i.w, i.h, 7, ACCENT if typing else EDGE)
        self.plate(i.x + 1, i.y + 1, i.w - 2, i.h - 2, 6, FIELD)
        text = (self.hex + "|") if typing else self.store.look[i.key]
        self.words(i.x + i.w / 2, i.y + i.h / 2, text, INK, 13, anchor="mm")

    def _tone(self, i: Item) -> None:
        h, s, v = self.tones
        x = np.linspace(0, 1, 64)
        hsv = {0: [(a, 1, 1) for a in x], 1: [(h, a, max(v, 0.25)) for a in x], 2: [(h, s, a) for a in x]}[i.key]
        row = np.array([[*(round(c * 255) for c in colorsys.hsv_to_rgb(*c3)), 255] for c3 in hsv], np.uint8)[None]
        self.words(MARGIN, i.y + 16, TONES[i.key], DIM, 13)
        now = colorsys.hsv_to_rgb(h, 1, 1) if i.key == 0 else colorsys.hsv_to_rgb(h, s, v)
        self._track(i, self.tones[i.key], Image.fromarray(row, "RGBA"), (*(round(c * 255) for c in now), 255))

    def _button(self, i: Item, text: str, on: bool = True) -> None:
        self.plate(i.x, i.y, i.w, i.h, 8, EDGE)
        self.plate(i.x + 1, i.y + 1, i.w - 2, i.h - 2, 7, FIELD)
        self.words(i.x + i.w / 2, i.y + i.h / 2, text, INK if on else DIM, 13, anchor="mm")

    def _undo(self, i: Item) -> None:
        self._button(i, "Undo", bool(self.before))

    def _original(self, i: Item) -> None:
        self._button(i, "Original look", self.store.look != Look())


@lru_cache(64)
def _face(size: int, bold: bool):
    return _font(size, bold)


@lru_cache(512)
def _text(text: str, size: int, bold: bool, anchor: str) -> tuple[Image.Image, tuple[int, int]]:
    """The letters as a mask, and where its corner lies seen from the anchor."""
    font = _face(size, bold)
    x0, y0, x1, y1 = (int(v) for v in font.getbbox(text, anchor=anchor))
    mask = Image.new("L", (x1 - x0 + 4, y1 - y0 + 4))
    ImageDraw.Draw(mask).text((2 - x0, 2 - y0), text, fill=255, font=font, anchor=anchor)
    return mask, (x0 - 2, y0 - 2)
