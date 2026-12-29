"""The program must run from any folder: friends unpack it below their own user name."""
import shutil

import numpy as np

from mirror import assets


def test_models_open_from_a_folder_with_foreign_letters(tmp_path, monkeypatch):
    from mirror.eyes import FaceMesh
    from mirror.vision import FaceFinder
    here = tmp_path / "José நண்பன் 李" / "models"
    here.mkdir(parents=True)
    for name in ("face_mesh.tflite", "yunet.onnx"):
        shutil.copy2(assets.path_of(name), here / name)
    monkeypatch.setattr(assets, "MODEL_DIR", here)
    assert assets.path_of("yunet.onnx").parent == here
    assert FaceFinder()(np.full((360, 640, 3), 90, np.uint8)) == []
    grey = np.full((360, 640, 3), 90, np.uint8)
    moved = FaceMesh(1)
    moved(grey, (320, 180, 200))
    monkeypatch.undo()
    usual = FaceMesh(1)
    usual(grey, (320, 180, 200))
    assert np.array_equal(moved._net.get_tensor(moved._points), usual._net.get_tensor(usual._points))
