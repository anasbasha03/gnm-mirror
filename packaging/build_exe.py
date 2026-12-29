"""Builds "GNM Mirror.exe" in the project folder.      python packaging/build_exe.py

The .exe needs the `runtime` folder it is built with, and `models`, `shaders`, `config.toml` and
`assets.lock.json` beside it. No Python installation is needed to run it.
"""
import io
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "build" / "exe"
NAME = "GNM Mirror"


def icon(path: Path) -> None:
    """The synthetic performer drawn by the application itself."""
    sys.path.insert(0, str(ROOT))
    import moderngl
    from PIL import Image
    from mirror import config
    from mirror.bust import Bust
    from mirror.fit import Camera
    from mirror.gnm import Head
    from mirror.scene import Scene
    from mirror.sources import Performer
    head = Head()
    bust = Bust(head)
    scene = Scene(moderngl.create_standalone_context(require=330), bust, config.load()["render"] | dict(width=1280, height=720, bloom=0.9, exposure=1.5))
    who = Performer(head, Camera.from_fov(1280, 720, 60), seed=3)
    who.neutral, who.joints = head.neutral(who.identity * 0.4)
    scene.set_mesh(*bust.portrait(who.neutral, who.joints, who.pose_fit(yaw=-24)), True)
    for i in range(6):
        scene.step(11 + i / 30, 1 / 30, 5 + i / 30, -1)
    scene.draw(11.2, 5.2)
    picture = Image.fromarray(scene.image()[40:600, 360:920])
    entries, blobs = [], []
    for size in (256, 128, 64, 48, 32, 16):
        b = io.BytesIO()
        picture.resize((size, size), Image.LANCZOS).save(b, "PNG")
        blobs.append(b.getvalue())
    at = 6 + 16 * len(blobs)
    for size, b in zip((256, 128, 64, 48, 32, 16), blobs):
        entries.append(struct.pack("<BBBBHHII", size % 256, size % 256, 0, 0, 1, 32, len(b), at))
        at += len(b)
    path.write_bytes(struct.pack("<HHH", 0, 1, len(blobs)) + b"".join(entries) + b"".join(blobs))


def borrowed(folder: Path) -> set[str]:
    """Microsoft C++ files the program needs but does not bring along. They are on this computer, not on every other one."""
    import pefile
    have = {f.name.lower() for f in folder.rglob("*")}
    need = set()
    for f in folder.rglob("*"):
        if f.suffix.lower() in (".dll", ".pyd", ".exe"):
            pe = pefile.PE(str(f), fast_load=True)
            pe.parse_data_directories([pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_IMPORT"]])
            need |= {e.dll.decode().lower() for e in getattr(pe, "DIRECTORY_ENTRY_IMPORT", [])}
            pe.close()
    return {n for n in need - have if n.startswith(("vcruntime", "msvcp", "vcomp", "concrt", "vccorlib"))}


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    picture = ROOT / "packaging" / "icon.ico"
    if not picture.exists():
        icon(picture)
    subprocess.run([
        sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--windowed", "--onedir",
        "--name", NAME, "--icon", str(picture), "--contents-directory", "runtime",
        "--distpath", str(WORK / "dist"), "--workpath", str(WORK / "work"), "--specpath", str(WORK),
        "--paths", str(ROOT), "--collect-submodules", "mirror",
        "--add-binary", f"{Path(os.environ['SystemRoot'], 'System32', 'vcruntime140_threads.dll')}{os.pathsep}ai_edge_litert",      # LiteRT needs it and does not ship it
        "--collect-all", "ai_edge_litert", "--collect-binaries", "glfw", "--hidden-import", "glcontext",
        *(x for m in ("tkinter", "matplotlib", "pytest", "IPython", "pygments") for x in ("--exclude-module", m)),
        str(ROOT / "packaging" / "launch.py")], check=True, cwd=WORK, env=dict(os.environ, PYTHONUTF8="1"))
    made = WORK / "dist" / NAME
    if missing := borrowed(made):
        sys.exit(f"would not start on every computer, not packed: {', '.join(sorted(missing))}")
    fresh, old = ROOT / "runtime", ROOT / "build" / "runtime.old"
    if old.exists():
        shutil.rmtree(old)
    target = ROOT / f"{NAME}.exe"
    for attempt in range(1800):                             # Windows locks the .exe, but not its folder, while the program runs
        try:
            for program in (target, ROOT / f"{NAME} - Hologram Box.exe"):
                if program.exists():
                    program.open("r+b").close()
            break
        except PermissionError:
            if attempt == 0:
                print(f"built; close {NAME} to let the new version in", flush=True)
            time.sleep(2)
    else:
        sys.exit(f"{NAME} stayed open; nothing was replaced. Close it and build again.")
    if fresh.exists():
        os.replace(fresh, old)
    shutil.move(str(made / "runtime"), str(fresh))
    os.replace(made / f"{NAME}.exe", target)
    shutil.copy2(target, ROOT / f"{NAME} - Hologram Box.exe")                  # same program; the name selects the mode
    shutil.rmtree(old, ignore_errors=True)
    size = sum(f.stat().st_size for f in fresh.rglob("*") if f.is_file()) / 1e6
    print(f"{ROOT / (NAME + '.exe')}   (runtime {size:.0f} MB)")


if __name__ == "__main__":
    main()
