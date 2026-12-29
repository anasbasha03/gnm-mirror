import os
import subprocess
import sys

import numpy as np
import pytest

from mirror import bridge

V = 1000


@pytest.fixture
def pair(request):
    name = f"{bridge.NAME}_test_{os.getpid()}_{request.node.name[:24]}"
    w = bridge.Writer(name)
    r = bridge.Reader(42, name)
    w.test_name = name
    w.status(5, 10, 7, 0.0)
    yield w, r
    r.close(); w.close()


def shape(k=1.0):
    p = np.random.default_rng(1).random((V, 3), np.float32) * np.float32(k)
    return p, p[::-1].copy()


def test_round_trip_and_no_repeat(pair):
    w, r = pair
    p, n = shape()
    w.mesh(p, n, 7, 12.5, 42)
    m = r.mesh()
    assert np.array_equal(m.positions, p) and np.array_equal(m.normals, n)
    assert m.session == 7 and m.captured == 12.5
    assert r.mesh() is None                      # same frame again
    for i in range(7):
        w.mesh(p * i, n, 7, i, 42)
    assert r.mesh().captured == 6                # newest only, no backlog


def test_partial_write_is_rejected(pair):
    w, r = pair
    w.mesh(*shape(), 7, 1, 42)
    h = w._slots[int(w.info["mesh_latest"][0])][0]
    h["begin"] += 1
    assert r.mesh() is None and r.rejected["partial"] == 1
    h["end"] = h["begin"]
    h["header_crc"] ^= 1
    assert r.mesh() is None and r.rejected["header"] == 1


def test_corrupt_length_topology_session_nan(pair):
    w, r = pair
    p, n = shape()
    w.mesh(p, n, 7, 1, 42)
    h = w._slots[int(w.info["mesh_latest"][0])][0]
    h["payload"] = 1 << 40
    h["header_crc"] = bridge._header_crc(h[0])
    assert r.mesh() is None and r.rejected["size"] == 1
    w.mesh(p, n, 7, 1, 43)
    assert r.mesh() is None and r.rejected["topology"] == 1
    w.mesh(p, n, 6, 1, 42)                       # a participant from an earlier session
    assert r.mesh() is None and r.rejected["session"] == 1
    p[3, 1] = np.nan
    w.mesh(p, n, 7, 1, 42)
    assert r.mesh() is None and r.rejected["nonfinite"] == 1


@pytest.mark.parametrize("field,value", [("magic", 1), ("schema", 99), ("total_size", 5), ("max_vertices", 3)])
def test_foreign_layout_is_refused(pair, field, value):
    w, r = pair
    w.mesh(*shape(), 7, 1, 42)
    w.info[field] = value
    assert r.mesh() is None and not r.status().alive


def test_heartbeat_and_restart(pair):
    w, r = pair
    assert r.status().alive and r.status().state == 5
    w.mesh(*shape(), 7, 1, 42)
    assert r.mesh()
    w.info["heartbeat"] = bridge.now() - 5
    assert not r.status().alive
    again = bridge.Writer(w.test_name)           # a new tracker attaches to the surviving memory
    again.info["tracker_pid"] = 1
    again.status(5, 0, 8, 0)
    assert r.status().alive
    again.mesh(*shape(2), 8, 3, 42)
    assert r.mesh().session == 8                 # sequence restarted at 1 and is still accepted
    again.close()


def test_image(pair):
    w, r = pair
    rgb = np.random.default_rng(0).integers(0, 255, (bridge.IMAGE_H, bridge.IMAGE_W, 3), np.uint8)
    w.image(rgb, 7, 1)
    assert np.array_equal(r.image(), rgb) and r.image() is None


def test_other_process_never_reads_a_torn_frame():
    """A separate process publishes constant-valued frames as fast as it can."""
    name = f"{bridge.NAME}_torn_{os.getpid()}"
    w = bridge.Writer(name)
    code = (f"import sys;sys.path.insert(0,{str(bridge.__file__.rsplit('mirror', 1)[0])!r})\n"
            "import numpy as np,time\nfrom mirror import bridge\n"
            f"w=bridge.Writer({name!r}); w.status(5,0,1,0); t=time.time(); i=0; print('go',flush=True)\n"
            f"while time.time()-t<2.5:\n i+=1; a=np.full((18000,3),i,np.float32); w.mesh(a,a,1,i,42)\n")
    child = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    r = bridge.Reader(42, name)
    assert child.stdout.readline().strip() == "go"
    good = 0
    while child.poll() is None:
        m = r.mesh()
        if m is not None:
            good += 1
            assert m.positions.min() == m.positions.max() == m.normals.min() == m.captured
    assert child.returncode == 0 and good > 20
    r.close(); w.close()
