"""Operator camera panel: webcam image, green contours, yellow guidance, white channel values."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .bridge import IMAGE_H, IMAGE_W

LIME = (0, 255, 60)
YELLOW = (255, 236, 0)
WHITE = (240, 240, 240)


def _font(size: int, bold: bool):
    for name in (("segoeuib.ttf", "arialbd.ttf") if bold else ("segoeui.ttf", "arial.ttf")):
        path = Path("C:/Windows/Fonts") / name
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size)


class Preview:
    def __init__(self, links: np.ndarray) -> None:
        self.links = links
        self._fonts = {"big": _font(26, True), "small": _font(17, False)}
        self._cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}

    def text(self, image: np.ndarray, xy: tuple[int, int], text: str, colour, font: str = "small") -> None:
        mask = self._cache.get((font, text, colour))
        if mask is None:
            f = self._fonts[font]
            x0, y0, x1, y1 = f.getbbox(text, stroke_width=2)
            pad = Image.new("LA", (int(x1 - x0) + 4, int(y1) + 6))
            draw = ImageDraw.Draw(pad)
            draw.text((2 - x0, 0), text, fill=(0, 255), font=f, stroke_width=2, stroke_fill=(0, 200))
            draw.text((2 - x0, 0), text, fill=(255, 255), font=f)
            la = np.asarray(pad).astype(np.uint16)
            ink = la[..., :1] * la[..., 1:] // 255                       # premultiplied
            mask = (ink * np.asarray(colour, np.uint16) // 255, 255 - la[..., 1:])
            if len(self._cache) > 400:
                self._cache.clear()
            self._cache[(font, text, colour)] = mask
        x, y = xy
        ink, keep = mask
        h, w = min(ink.shape[0], image.shape[0] - y), min(ink.shape[1], image.shape[1] - x)
        if h <= 0 or w <= 0:
            return
        area = image[y:y + h, x:x + w]
        area[:] = ink[:h, :w] + area * keep[:h, :w] // 255

    def draw(self, frame_bgr: np.ndarray | None, mirror: bool, contour: np.ndarray | None, visible: np.ndarray | None,
             title: str, lines: list[str], footer: list[str], label: str = "") -> np.ndarray:
        """RGB panel. The mirror is applied before any text is drawn, so text stays readable."""
        if frame_bgr is None:
            image = np.full((IMAGE_H, IMAGE_W, 3), 14, np.uint8)
            source_w, source_h = 1280, 720
        else:
            source_h, source_w = frame_bgr.shape[:2]
            image = np.zeros((IMAGE_H, IMAGE_W, 3), np.uint8)
        k = min(IMAGE_W / source_w, IMAGE_H / source_h)
        w, h = round(source_w * k), round(source_h * k)
        x0, y0 = (IMAGE_W - w) // 2, (IMAGE_H - h) // 2
        if frame_bgr is not None:
            small = cv2.resize(frame_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
            if mirror:
                small = cv2.flip(small, 1)
            image[y0:y0 + h, x0:x0 + w] = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        if contour is not None:
            p = contour * k
            if mirror:
                p = np.stack([w - 1 - p[:, 0], p[:, 1]], 1)
            p = p + (x0, y0)
            keep = visible[self.links].all(1) & np.isfinite(p[self.links]).all((1, 2))
            segments = np.round(np.clip(p, -2000, 4000)[self.links[keep]] * 16).astype(np.int32)
            cv2.polylines(image, list(segments), False, LIME, 1, cv2.LINE_AA, 4)
        y = 8
        if title:
            self.text(image, (12, y), title, YELLOW, "big")
        y += 38
        for line in lines:
            self.text(image, (12, y), line, WHITE)
            y += 23
        y = IMAGE_H - 8 - 23 * len(footer)
        for line in footer:
            self.text(image, (12, y), line, WHITE)
            y += 23
        if label:
            self.text(image, (IMAGE_W - 12 - 9 * len(label), 12), label, YELLOW)
        return image
