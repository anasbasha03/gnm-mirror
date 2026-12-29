"""Entry point of "GNM Mirror.exe". The same file starts the window, the tracker process and the self-check."""
import ctypes
import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")          # must be set before NumPy loads
os.environ.setdefault("PYTHONUTF8", "1")


def message(text: str, icon: int = 0x40) -> None:
    ctypes.windll.user32.MessageBoxW(None, text, "GNM Mirror", icon)


def redirect(name: str) -> None:
    """A windowed program has no console: what would be printed goes to logs/ (words and numbers only)."""
    from mirror.paths import ROOT
    (ROOT / "logs").mkdir(exist_ok=True)
    path = ROOT / "logs" / name
    if path.exists() and path.stat().st_size > 2_000_000:
        path.unlink()
    sys.stdout = sys.stderr = open(path, "a", encoding="utf-8", buffering=1)


def run() -> int:
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    if part == "--tracker":
        del sys.argv[1]
        redirect("tracker.log")
        from mirror.tracker import main
        main()
        return 0
    if part == "--check":
        quiet = "--quiet" in sys.argv
        sys.argv = [a for a in sys.argv if a not in ("--check", "--quiet")]
        redirect("check.log")
        from mirror.check import main
        failed = main()
        if not quiet:
            message("Self-check found a problem. See logs\\check.log." if failed else "Everything is fine.", 0x10 if failed else 0x40)
        return failed
    if "box" in os.path.basename(sys.executable).lower() and "--box" not in sys.argv:
        sys.argv.append("--box")                            # "GNM Mirror - Hologram Box.exe" is the same program under another name
    redirect("app.log")
    # One mirror at a time: a second one would fight over the webcam.
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    guard = kernel.CreateMutexW(None, False, "Local\\gnm_mirror_running")
    if ctypes.get_last_error() == 183:
        message("GNM Mirror is already open.")
        return 0
    from mirror.app import main
    try:
        return main()
    finally:
        kernel.CloseHandle(guard)


if __name__ == "__main__":
    try:
        code = run()
    except SystemExit:
        raise
    except BaseException as exc:
        import traceback
        traceback.print_exc()
        if "--tracker" not in sys.argv:
            message(f"GNM Mirror could not start:\n\n{exc}\n\nDetails are in the logs folder beside the program.", 0x10)
        code = 1
    sys.exit(code)
