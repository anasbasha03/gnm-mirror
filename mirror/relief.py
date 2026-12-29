"""Byte format of the skin relief in shared memory. NumPy only, so TouchDesigner can import it."""
from __future__ import annotations

import numpy as np

STEPS = 40                  # byte values per stop in the shared memory
EMPTY = 0                   # byte value of "nothing known"
MIDDLE = 128


def decode(data: np.ndarray) -> np.ndarray:
    """Bytes to the value the shader reads: 4 + stops, or 0 for nothing."""
    d = data.astype(np.float32)
    return np.where(data == EMPTY, 0, 4 + (d - MIDDLE) / STEPS)
