# GNM Mirror

Sit in front of a webcam and a glowing head made of about 425,000 particles copies you live: head turns, blinks, gaze,
expressions, even clenched teeth. It runs on an ordinary Windows laptop, with no dedicated graphics card and no internet.

![A glowing particle head turns, smiles and speaks](docs/media/hologram.webp)

*A made-up face, not a real person. This clip was rendered offline with more particles than the live picture has.*

![Three expressions](docs/media/expressions.jpg)

## What it does

- **Scans your face in about six seconds** and builds a 3D head with your proportions.
- **Follows you live**: pose, eyelids, gaze, lips, brows, cheeks and teeth.
- **Stays still when you do.** Measurement noise is filtered out without making real movement lag.
- **Has a hologram box mode**: a second program for a transparent display box that scans visitors without a key press.
- **Has a settings panel** (Shift+P) with eight color themes and sliders for face, eyes, particles and background.
- **Keeps your face private.** Camera pictures and the scanned head stay in memory and are erased afterwards. Nothing is saved or uploaded.

## How it works

```mermaid
flowchart LR
    A[Webcam] --> B[Face landmark networks]
    B --> C[Fit a 3D head to the landmarks]
    C --> D[Smooth the movement]
    D -->|shared memory| E[Particle renderer]
    E --> F[Screen or hologram box]
```

A precise neural network locates 729 points on the face, but it only manages about four answers a second on a laptop processor. A
faster network fills in every camera picture between them. A solver fits Google's GNM head model to those points, and
the result goes through shared memory to a second process that draws the particles. Keeping tracking and drawing apart means a slow
camera picture never freezes the hologram.

**Built with** Python, OpenGL shaders (ModernGL), NumPy, OpenCV, LiteRT, Google's GNM Head model and MediaPipe Face Mesh.

## Measured results

On a Ryzen 3 7320U laptop with 8 GB of memory and built-in graphics:

| | |
|---|---|
| Hologram pictures per second | 30 |
| Scan time | 5.7 seconds |
| Typical head angle error | 1 degree |
| Full blinks caught | 12 of 13 |
| Head jitter while sitting still | under 0.2 pixels |

The first four come from a synthetic performer, the last from Google's sample clips of real people. How they were measured, and what has
**not** been tested yet, is in the [full guide](docs/GUIDE.md#check-and-test).

## Try it

**The app:** download `GNM-Mirror-Windows.zip` from Releases, extract it and open `GNM Mirror.exe`. It needs
64-bit Windows 10 or 11 and a webcam. The program is not signed, so Windows may ask first: choose *More info*, then *Run anyway*.

**From source:**

```bat
.\setup.cmd           once: local Python, pinned packages and the model files
.\run.cmd             with your webcam
.\run.cmd --demo      without one: a synthetic performer
```

Press **Space** to scan, **R** to reset, **F** for fullscreen, **Q** to quit.

**Tests:** `.venv\Scripts\python -m pytest -q` runs 120 automated tests.

## Known limits

- The head is always bald; hair is not modelled.
- Fast movement in a dim room blurs the camera picture, and the head can then be a few degrees off.
- The hologram box mode has been tested on screens, not yet in a real box.

## Credits

Models: GNM Head and MediaPipe Face Mesh by Google (Apache 2.0), YuNet face detector from OpenCV Zoo (MIT).
