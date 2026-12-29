"""Optical flow has to bring late network answers up to the present picture."""
import cv2
import numpy as np

from mirror.vision import FlowTracker, Points

STEP, LATE = 6.0, 5          # pixels per picture, pictures a network answer is behind


def picture(x: float) -> np.ndarray:
    rng = np.random.default_rng(0)
    texture = cv2.GaussianBlur(rng.integers(0, 255, (300, 300), np.uint8), (0, 0), 2)
    texture = cv2.normalize(texture, None, 0, 255, cv2.NORM_MINMAX)
    shift = np.float32([[1, 0, 200 + x], [0, 1, 200]])
    return cv2.cvtColor(cv2.warpAffine(texture, shift, (1280, 720), borderValue=90), cv2.COLOR_GRAY2BGR)


def test_late_answers_do_not_hold_the_track_back():
    """The next picture is always handed over before the previous answer is applied, as in the live thread."""
    grid = np.stack(np.meshgrid(np.linspace(230, 470, 27), np.linspace(230, 470, 27)), -1).reshape(-1, 2).astype(np.float32)
    truth = lambda i: grid + np.float32([STEP * i, 0])
    flow, job, errors = FlowTracker(), 0, []
    for i in range(60):
        flow.advance(i, *flow.gray(picture(STEP * i)), i / 30)
        if i - job >= LATE:
            flow.correct(job, Points(truth(job), np.full(len(grid), 1.0, np.float32)))
            job = i - 1
        if i > 25:
            errors.append(np.median(np.linalg.norm(flow.xy - truth(i), axis=1)))
    assert max(errors) < 2.0            # one network delay would be 30 pixels
