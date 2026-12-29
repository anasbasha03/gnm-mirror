"""Pinned model assets: download once during setup, verify offline afterwards.

    python -m mirror.assets            download anything missing, then verify
    python -m mirror.assets --check    verify only, never touches the network
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

from .paths import ROOT

MODEL_DIR = ROOT / "models"
LOCK = ROOT / "assets.lock.json"


def load_lock() -> list[dict]:
    return json.loads(LOCK.read_text(encoding="utf-8"))["assets"]


def path_of(name: str) -> Path:
    return MODEL_DIR / name


def network(name: str, threads: int):
    """A LiteRT model. It cannot open a path with letters like é or த, as in the user name of many a Windows folder: then it gets the content."""
    from ai_edge_litert.interpreter import Interpreter
    path = path_of(name)
    source = dict(model_path=str(path)) if str(path).isascii() else dict(model_content=path.read_bytes())
    return Interpreter(**source, num_threads=threads)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def problem(asset: dict) -> str | None:
    p = path_of(asset["file"])
    if not p.exists():
        return "missing"
    if p.stat().st_size != asset["size"]:
        return f"size {p.stat().st_size}, expected {asset['size']}"
    if sha256(p) != asset["sha256"]:
        return "checksum mismatch"
    return None


def _fetch(url: str, part: Path) -> None:
    """One attempt, resuming a partial file when the server allows it."""
    have = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": "python-urllib"}
    if have:
        headers["Range"] = f"bytes={have}-"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=12) as r:
        with part.open("ab" if have and r.status == 206 else "wb") as out:
            while chunk := r.read(1 << 18):
                out.write(chunk)


def download(asset: dict) -> None:
    dest = path_of(asset["file"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    url = asset.get("url") or f"https://huggingface.co/{asset['repo']}/resolve/{asset['revision']}/{asset['path']}"
    # A model may sit inside a larger archive; both the archive and the extracted file are pinned.
    size, digest = asset.get("archive_size", asset["size"]), asset.get("archive_sha256", asset["sha256"])
    curl = shutil.which("curl")
    error = "no attempt made"
    for attempt in range(6):
        if part.exists() and part.stat().st_size > size:
            part.unlink()
        try:
            # Windows ships curl. On some networks Python's TLS handshake stalls where curl connects.
            if curl and attempt % 2 == 0:
                subprocess.run([curl, "-fsSL", "--connect-timeout", "12", "--speed-limit", "1000",
                                "--speed-time", "20", "-C", "-", "-o", str(part), url], check=True)
            elif not (part.exists() and part.stat().st_size == size):
                _fetch(url, part)
        except (OSError, subprocess.CalledProcessError) as exc:
            error = str(exc)
            time.sleep(1 + attempt)
            continue
        if sha256(part) == digest:
            if "member" in asset:
                with zipfile.ZipFile(part) as z:
                    inner = z.read(asset["member"])
                part.write_bytes(inner)
            os.replace(part, dest)
            return
        error = "checksum mismatch after download"
        if part.stat().st_size >= size:
            part.unlink()
    raise RuntimeError(f"{asset['file']}: {error}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="verify only; never use the network")
    args = ap.parse_args()
    lock = load_lock()
    bad = [a for a in lock if problem(a)]
    if bad and not args.check:
        print("Downloading", ", ".join(a["file"] for a in bad), flush=True)
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            for future in [pool.submit(download, a) for a in bad]:
                future.result()
    failed = False
    for a in lock:
        why = problem(a)
        failed |= why is not None
        print(f"{'OK  ' if why is None else 'FAIL'} {a['file']}" + (f"  ({why})" if why else ""))
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
