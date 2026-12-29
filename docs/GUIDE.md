# GNM Mirror: full guide

For everyday use, development and measurements. The short introduction is the [README](../README.md).

One webcam, one person, one luminous head made of about 425,000 particles that follows them live.
Everything runs on this computer. After setup the network is not used.

## Run it

Double-click **`GNM Mirror.exe`** (built with `packaging/build_exe.py`, or from the zip). Nothing has to be installed. Windows may say "unknown publisher" the
first time, because the program is not signed: choose *More info*, then *Run anyway*.

The .exe needs its neighbours in this folder: `runtime`, `models`, `shaders`, `config.toml` and
`assets.lock.json`. To take it to another computer or folder, copy those five along with it.

First launch:

1. Plug in the webcam, close other programs that use it, start `GNM Mirror.exe`.
2. Wait for "Press SPACE to scan". The violet cloud is the idle state.
3. Sit so the face fills at least a sixth of the picture height, look at the screen, press Space.
   Good light and a relaxed face give the best likeness. Keep hair off the face if you can.
4. Turn slowly to one side, through the centre to the other side, and back to the centre.
   Either side may come first. The counter moves only on real observations.

| Key | Action |
|---|---|
| Space | scan, or scan again |
| R | forget the participant, back to idle |
| V | larger camera view |
| M | mirror both sides |
| D | diagnostics |
| G | plain mesh instead of particles |
| F / Esc | clean fullscreen picture on / off |
| Q | quit |

With a second screen, the clean picture opens there and the operator window stays on the first.
Settings are in `config.toml`: camera, resolution, particle count, screen, `language = "fr"`.

## Settings (for the developer)

**Shift+P** asks for the password and opens the settings over the live picture; Shift+P or Esc closes them. Every change shows at once
and is saved by itself in `look.json` beside the program.

| Page | What can be changed |
|---|---|
| Looks | eight color themes; three places for looks of your own |
| Particles | two colors, highlights, size, number, glow, floating dust, speed of the color movement |
| Face | brightness, outline, brows and skin marks, teeth, neck and shoulders, size and height of the avatar |
| Eyes | iris color, pupil color, brightness of iris and white, size of the pupil |
| Background | color, light behind the head, brightness of the whole picture |

Mouse or keyboard: Tab changes the page, up/down the row, left/right the value (with Shift in larger steps), Ctrl+Z undoes. A click on
the color code lets you type or paste one. "Original look" goes back to the first design. The settings close after ten minutes without
a key or click; five wrong passwords in a row cost half a minute.

`make_zip.py --my-look` packs `look.json` as well, so others see the look you chose; without it they get the original one. To give a look to
an installed copy, put the file beside its .exe. The password keeps visitors and testers out of the panel; it is not a safe, because `look.json` can be edited by whoever has the
folder. From source the password is `1234`; to set your own, see the note above `PASSWORD` in `mirror/settings.py`, then build the .exe again.

Code: `mirror/look.py` (values, themes, file), `mirror/settings.py` (panel), uniforms under `#ifdef LOOK` in `shaders/`. The TouchDesigner
network keeps the original look.

## How it works

`mirror/tracker.py` is a separate process and the only one that opens the camera. Google's GLR-small
network finds 729 points of the GNM Head v4 mesh on the CPU, about four times a second; between its answers optical
flow carries them while you are quiet, and in quick movement `mirror/carry.py` does: each answer pins the 478 points of
a fast second network onto the fitted head, which then place the landmarks afresh in every picture. A small solver fits the pose to them. The scan
solves one identity from ten views and locks it. Posed vertices go to the renderer through a
versioned shared-memory buffer (`mirror/bridge.py`). `mirror/app.py` draws them with ModernGL.

Three things make the head yours. The scan solves the proportions of your head together with the view
angle of your webcam. `mirror/likeness.py` reads the scan pictures back through the fitted head, removes
the room light and keeps only the light and dark of your skin, so brows, lip lines, creases and a soft trace of
a beard show in the particles (no colours; `likeness = 0` in `config.toml` turns it off). Hair and broad
shadows are left out on purpose: as dark patches they made the head look like a skull. `mirror/eyes.py` runs a small
second network on every picture and sets eyelids and gaze from it, because a blink is over before the
precise network has answered. The gaze is read from where the iris lies between the corners of the eye, so an uncertain
head angle does not make the eyes tremble.

Expressions (`mirror/expression.py`): the fast network shows in every picture how the skin has moved since the last precise
answer, and the head model tells which expression moves the skin like that. How strongly the fast network reacts differs from
face to face; the program learns it for yours within the first minute or so and forgets it with the scan.

Teeth (`mirror/teeth.py`): two millimetres of jaw decide between a closed row and a black slit, and no landmark is that exact.
So the picture itself is asked: teeth, no dark slit, no red tongue or lip below them means the rows are drawn closed.

Every shown movement passes a calm zone (`Smoother` in `mirror/fit.py`, the same idea in `mirror/eyes.py`): changes smaller than
the grain of the measurement are not followed, larger ones are followed at once, without a hop. The program measures the grain in
your quiet moments and widens the zone in a dim room, but not for somebody who keeps moving. Light, colour and dust keep drifting slowly; that is part of the look.

The picture runs about one webcam picture behind the newest head and glides from one to the next (`_glide` in `mirror/follow.py`).
Showing each head as it arrives, or guessing ahead, is quicker but jerky: 17 to 30 heads per second come unevenly, and in a
blurred picture each is a few degrees off. When a head comes late, the picture catches up within a quarter of a second instead of
leaping (`_soften`). Lips, cheeks, brows and lids change slowly while the head moves fast, because a blurred picture says little
about them (`BLUR_...` in `mirror/fit.py`).

`max_fps = 0` in `config.toml` draws 60 pictures per second on a computer with more than 8 processor threads and 30 on a smaller
one, where drawing 60 makes tracking skip webcam pictures: the head then hangs and leaps. A fast computer that is too busy
drops to 30 by itself.

Whoever leaves the picture is remembered for eight seconds (`CLEAR_S` in `mirror/session.py`) and need not be scanned
again. Whoever comes back within that time is first compared with the scanned proportions; somebody else is not given the
old face, it is erased and the scan starts over.

Camera images, fitted geometry and that skin relief stay in memory and are erased with R, a new scan, or eight seconds after
the participant left.
Logs hold state names, timings and the reason of a dropout. Every ten seconds of a live hologram add one line of figures
("quiet moments"): grain, calm zone, how far the jaw is open, whether closed teeth are seen, camera rate. No pictures, no geometry.

| Folder | Content |
|---|---|
| `mirror/` | application |
| `shaders/` | particle maths, used by both renderers |
| `touchdesigner/` | network builder for TouchDesigner |
| `tests/`, `tools/` | automated tests, measurements, test runs on synthetic input |
| `assets.lock.json` | model addresses, revisions and SHA-256 |

## TouchDesigner (builder not yet run in TouchDesigner)

`touchdesigner/build_network.py` builds the same picture as `/project1/particleMirror`, ending in
`OUT_CLEAN`. Its shaders compile and its Python runs against stand-ins for the TouchDesigner
functions. It has never been executed in TouchDesigner, so there is no `.toe` file here. To try it:

1. Run `run_touchdesigner.cmd`. It prepares the static data, prints one line and starts the tracker.
2. In a blank project open Dialogs > Textport and DATs and paste that line.
3. Read the report it prints: parameters this build does not know, and errors by node.

Non-Commercial TouchDesigner is limited to 1280 x 1280: set `width = 1280`, `height = 720` first.

## Run or change the source

```bat
.\setup.cmd               once: local Python, pinned packages, checksummed models, offline check
.\run.cmd                 webcam, from source
.\run.cmd --demo          no webcam: a synthetic performer, labelled DEMO in the operator view
.venv\Scripts\python packaging\build_exe.py       builds GNM Mirror.exe again
```

`"GNM Mirror.exe" --demo` and `"GNM Mirror.exe" --check` work as well. If this folder is moved, the .exe
keeps working; for `run.cmd`, run `setup.cmd` once more.

## Check and test

```bat
.venv\Scripts\python -m mirror.check --camera      offline check; --camera also opens the webcam
.venv\Scripts\python -m pytest -q                  automated tests
.venv\Scripts\python tools\recovery_test.py        interruptions, tracker crash, keys, clean quit
.venv\Scripts\python tools\motion_test.py --load     a restless visitor: lag, lost faces, unwanted scans
```

### Hologram box

`GNM Mirror - Hologram Box.exe` is the same program under another name (`--box`; `mirror/box.py`). One full screen, upright or
wide, true black and faded edges, guidance text, and scanning without a key: a face that looks at the screen for
`wait_seconds` is scanned, leaving returns to the cloud, onlookers behind a live hologram are ignored. At the start it
measures the graphics chip and picks picture size and particle count. Settings: `[box]` in `config.toml`.
Try a shape without the box: `.venv\Scripts\python -m mirror.app --box --demo --windowed --shape 1080x1920`.
Tested with synthetic video and pretend screens only, not on a real box.

### Sharing it

```bat
.venv\Scripts\python packaging\build_exe.py          rebuild the .exe after a change (close the program first)
.venv\Scripts\python packaging\make_zip.py           GNM Mirror.zip: program, models, licences and START HERE.txt
```

The zip holds no logs, reference pictures or build files.

### Measured on this computer

Ryzen 3 7320U, 8 GB, integrated Radeon, 1366 x 768 at 60 Hz, 25 December 2026. No NVIDIA card, so
GNM-Live (CUDA) was ruled out and the official Google models run on the CPU.

Input: a rendered synthetic person as 1280 x 720 JPEG video at 30 per second, through the complete
tracker and renderer (`tools/pixel_test.py`). Not a real face.

| | |
|---|---|
| Camera pictures / fresh fits per second | 29 / 29 |
| Precise network answers per second | 4 (the fast one answers for every picture) |
| Pictures shown per second | 31, with 3 % of the gaps longer than 42 ms |
| Frame age, median / 95th percentile | 78-96 / 162-165 ms (two runs) |
| Calibration, start of reveal, reveal | 5.7 s, 6.4 s after Space, 1.2 s |
| Head angle error, median / 95th percentile | 1.0 / 4.1 degrees (0.9 / 2.7 facing the camera) |
| Mouth opening against the known value | correlation 0.99 |
| Face lost while performing | 0 times in two runs of 23 and 27 s |

Eyes and teeth, on a second synthetic clip with 13 blinks, a wink and fast glances, before and after the
eye module (offline, with the network delay simulated):

| | Before | Now |
|---|---|---|
| Blinks that close fully | 0 of 13 | 12 of 13 |
| Left-right eye movement followed | 25 % | 97 % |
| Left-right gaze error | 14.3 degrees | 5.2 degrees |
| Up-down eye movement followed | 35 % | 54 % (up to 75 % before the eyes were calmed) |

A fit reads clenched teeth as up to 3 mm open. The rows now close even when it is 5 mm off, if the picture shows closed teeth. That was
recognised in all six labelled stretches of closed teeth in the clips, and in none of the eight with an open mouth or the tongue in view. The scan recovers the webcam's
view angle within a few degrees from exact landmarks and about 10 degrees low (50 for 60) from the network's own.

Four real people from Google's sample clips, made to look like a dim webcam at 20 pictures per second. "Before" is the version of
27 December, 22:04. The reference is the precise network on the clear, undelayed picture; it is not a measured truth.

| | Before | Now |
|---|---|---|
| Strength of the expression at the lips / brows / cheeks / chin (average) | 83 / 65 / 83 / 83 % | 97 / 81 / 94 / 92 % |
| Shown behind the camera picture, lips | 50-250 ms | 50 ms |
| Sitting still: head, from one picture to the next (95 %, 768-line screen) | 0.32-0.88 pixels | 0.05-0.18 pixels |
| Sitting still: lips, brows, cheeks | 0.86-2.68 pixels | 0.10-0.14 pixels |
| Sitting still: eyes (three people) | 1.8-6.5 degrees | 0.2-1.4 degrees |

A restless visitor in a dim room (`tools/motion_test.py --load`): blurred pictures at 17 per second, head shaking at 1.25 per
second, swaying, nodding, ducking out, looking over the shoulder, leaving for five seconds. Hologram drawn at the same time:

| | Before | Now |
|---|---|---|
| Hologram kept while shaking / swaying / looking away | 20 % / 0 % / 0 % | 100 % / 100 % / 100 % |
| Scans needed during the visit | 3 | 1 |
| Shown head behind the filmed one, shaking / nodding | 205 ms / lost | 185-220 / 160-205 ms depending on what else runs, about 100 ms with a webcam at 30 per second |
| Sudden changes of speed (95 %), shaking / nodding / swaying | 28 / 14 / 29 degrees when each head was shown at once and extrapolated | 4.2-4.5 / 1.8-2.6 / 2.3-2.9 degrees; the filmed head has 2.4 / 1.6 / 0 |
| Largest single one | - | 7-10 degrees while shaking, 20 when the face turns back quickly from over the shoulder |
| Same person back after 1.2 s / 5 s | new scan | hologram again after 0.1 s / 0.4 s |
| Somebody else after 3 s | - | noticed after 0.7-0.9 s, old face erased |

*Frame age* runs from the moment the decoded picture reaches the tracker to the return of the
buffer swap that shows the newest mesh. Camera exposure, USB transfer and the screen's own delay are
not included, so it is not motion-to-photon latency.

The connected webcam gives 1280 x 720 at 29 pictures per second through Windows Media Foundation and only
17 through DirectShow, so `backend = "auto"` tries Media Foundation first.

### Not verified

- Stillness, teeth and expressions of this version on a real person at the webcam. They were measured on Google's sample
  clips, likeness on its sample portraits, blinks on those and on synthetic clips.
- Glasses, long beards, hair over the forehead, and for the closed teeth: braces, lipstick, very dim light.
- Ten minutes without a break in this version (the previous one ran ten minutes without memory growth).
- Unplugging and reconnecting a real webcam, a second screen, and TouchDesigner entirely.

Known limits: the head is always bald; hair is not shown. Quick movement in a dim room is blurred in the camera itself; the
head then follows, but up to about 5 degrees off. More light helps most.

## If something is wrong

| Message | Do this |
|---|---|
| camera 0 not available | plug the webcam in; allow desktop apps under Windows Settings > Privacy > Camera; or change `device` |
| One person at a time | the scan waits until one face is in view |
| Face the camera / Move closer / More light | the scan waits; follow the hint |
| D shows a camera rate well below 30 | add light: many webcams lower their rate in a dim room; or try the other `backend` |
| Not enough like you | scan again in even light from the front, face relaxed, hair back |
| "GNM Mirror is already open" | close the other window first |
| Slow or uneven picture | lower `free_particles`, then `bloom = 0`, then `height`/`width`, then `surface_particles` |

Models: GNM Head and its predictors and the MediaPipe face mesh by Google (Apache 2.0), YuNet face detector from OpenCV Zoo (MIT).
