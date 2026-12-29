"""Measured OpenXR channel strengths for the operator text (Google's PCA-to-OpenXR mapper)."""
from __future__ import annotations

import json

import numpy as np

from .assets import network, path_of


class ExpressionNames:
    # Same limits as gnm.shape.conversion.openxr EyeLookConverter (Apache-2.0).
    UP, DOWN, IN, OUT = (np.radians(a) for a in (15.0, 30.0, 30.0, 35.0))

    def __init__(self) -> None:
        self._net = network("openxr_mapper.tflite", 1)
        self._net.allocate_tensors()
        self._in = self._net.get_input_details()[0]["index"]
        self._out = self._net.get_output_details()[0]["index"]
        self.names = json.loads(path_of("openxr_mapper.json").read_text(encoding="utf-8"))["output_expression_names"]
        self._at = {n: i for i, n in enumerate(self.names)}

    def __call__(self, expression383: np.ndarray, gaze: np.ndarray) -> np.ndarray:
        self._net.set_tensor(self._in, expression383[None].astype(np.float32))
        self._net.invoke()
        v = self._net.get_tensor(self._out)[0].copy()
        for side, (x, y), out, inn in (("l", gaze[:2], "left", "right"), ("r", gaze[2:], "right", "left")):
            closed = self._at[f"eyes_closed_{side}"]
            damp = max(1 - max(v[closed] - 0.5, 0) / 0.5, 0)
            sign = 1 if side == "l" else -1
            v[self._at[f"eyes_look_down_{side}"]] = np.clip(x / self.DOWN * damp, 0, 1)
            v[self._at[f"eyes_look_up_{side}"]] = np.clip(-x / self.UP * damp, 0, 1)
            v[self._at[f"eyes_look_{out}_{side}"]] = np.clip(sign * y / self.OUT * damp, 0, 1)
            v[self._at[f"eyes_look_{inn}_{side}"]] = np.clip(-sign * y / self.IN * damp, 0, 1)
            v[closed] = max(v[closed] - 0.5 * v[self._at[f"eyes_look_down_{side}"]], 0)
        return v

    def top(self, values: np.ndarray, count: int = 8, floor: float = 0.12) -> list[tuple[str, float]]:
        order = np.argsort(-values)[:count]
        return [(self.names[i], float(values[i])) for i in order if values[i] >= floor]
