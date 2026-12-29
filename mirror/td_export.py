"""Static data for the TouchDesigner network (GNM topology and particle bindings; nothing about a participant)."""
from __future__ import annotations

import numpy as np

from . import config, scene
from .bust import Bust
from .gnm import Head

ROOT = config.ROOT


def main() -> None:
    cfg = config.load()["render"]
    bust = Bust(Head())
    b = scene.bindings(bust, cfg["surface_particles"], cfg["free_particles"])
    distance = scene.VIEW_HEIGHT / 2 / np.tan(np.radians(scene.CAMERA_FOV) / 2)
    view = np.eye(4, dtype=np.float32)
    view[:3, 3] = [0, -scene.CENTRE_Y, -distance]
    out = ROOT / "build" / "td_static.npz"
    out.parent.mkdir(exist_ok=True)
    h = cfg["height"]
    np.savez(out, bind_a=b["a"], bind_b=b["b"], bind_c=b["c"], triangles=bust.occluder_triangles(),
             vertices=bust.num_vertices, topology=bust.topology, mesh_rows=-(-bust.num_vertices // scene.MESH_W),
             surface=cfg["surface_particles"], total=cfg["surface_particles"] + cfg["free_particles"],
             size=(cfg["width"], h), view=view, proj=scene.perspective(scene.CAMERA_FOV, cfg["width"] / h),
             eye=(0.0, scene.CENTRE_Y, distance), fov=scene.CAMERA_FOV, exposure=cfg["exposure"], bloom=cfg["bloom"],
             brightness=0.62 * (262144 / cfg["surface_particles"] * (h / 720) ** 2) ** 0.85)
    builder = ROOT / "touchdesigner" / "build_network.py"
    print("In TouchDesigner open Dialogs > Textport and DATs, then paste this one line:\n")
    print(f"exec(compile(open(r\"{builder}\", encoding='utf-8').read(), 'build_network.py', 'exec'), "
          f"dict(globals(), PROJECT=r\"{ROOT}\"))\n")


if __name__ == "__main__":
    main()
