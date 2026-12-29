"""Packs what a tester needs into one zip.      python packaging/make_zip.py [--my-look] [folder for the zip]

With --my-look the look chosen in the settings (look.json) goes along, into a zip of its own; otherwise the original one.

Logs, reference pictures, tests and build files stay out.
"""
import importlib.metadata as meta
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOP = "GNM Mirror"
PARTS = ("GNM Mirror.exe", "GNM Mirror - Hologram Box.exe", "runtime", "models", "shaders", "config.toml", "assets.lock.json")
LIBRARIES = ("numpy", "opencv-python", "ai-edge-litert", "moderngl", "glcontext", "glfw", "pillow", "ml-dtypes", "tqdm", "protobuf")


def main() -> None:
    mine = "--my-look" in sys.argv
    places = [a for a in sys.argv[1:] if a != "--my-look"]
    target = (Path(places[0]) if places else ROOT) / f"{TOP}{' - my look' if mine else ''}.zip"
    part = target.with_suffix(".part")
    with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.writestr(f"{TOP}/START HERE.txt", (ROOT / "packaging" / "START_HERE.txt").read_text(encoding="utf-8").replace("\n", "\r\n"))
        for name in PARTS + (("look.json",) if mine else ()):
            path = ROOT / name
            for f in sorted(path.rglob("*")) if path.is_dir() else [path]:
                if f.is_file() and "__pycache__" not in f.parts:
                    z.write(f, f"{TOP}/{f.relative_to(ROOT).as_posix()}")
        for name in LIBRARIES:
            texts = {f.locate().read_bytes(): f for f in meta.files(name) or () if "LICEN" in f.name.upper() and f.locate().is_file()}
            for i, (text, f) in enumerate(texts.items()):   # numbered: some packages have several with the same name
                z.writestr(f"{TOP}/licenses/{name}/{i + 1} {Path(f.name).stem}.txt", text)
        base = Path(sys.base_prefix) / "LICENSE.txt"
        if base.exists():
            z.write(base, f"{TOP}/licenses/python/LICENSE.txt")
        z.writestr(f"{TOP}/licenses/MODELS.txt", "GNM Head, landmark network, expression mapper and MediaPipe face mesh: Google, Apache License 2.0\r\n"
                   "(https://www.apache.org/licenses/LICENSE-2.0).\r\nYuNet face detector: OpenCV Zoo, MIT License.\r\nSources and versions: assets.lock.json\r\n")
    part.replace(target)
    print(f"{target}   {target.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
