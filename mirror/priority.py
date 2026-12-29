"""Lets the slow landmark network run on whatever the per-picture work leaves over."""
from __future__ import annotations

import sys
from collections.abc import Callable


def thread_ids() -> set[int]:
    """Threads of this process (Windows only; empty elsewhere)."""
    if sys.platform != "win32":
        return set()
    import ctypes
    from ctypes import wintypes

    class Entry(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("usage", wintypes.DWORD), ("thread", wintypes.DWORD), ("process", wintypes.DWORD),
                    ("base", wintypes.LONG), ("delta", wintypes.LONG), ("flags", wintypes.DWORD)]

    k = ctypes.WinDLL("kernel32")
    k.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    snapshot = wintypes.HANDLE(k.CreateToolhelp32Snapshot(4, 0))
    entry, found, me = Entry(size=ctypes.sizeof(Entry)), set(), k.GetCurrentProcessId()
    more = k.Thread32First(snapshot, ctypes.byref(entry))
    while more:
        if entry.process == me:
            found.add(int(entry.thread))
        more = k.Thread32Next(snapshot, ctypes.byref(entry))
    k.CloseHandle(snapshot)
    return found


def lower(ids: set[int]) -> int:
    """One step below normal. Returns how many threads were changed."""
    if sys.platform != "win32":
        return 0
    import ctypes
    from ctypes import wintypes
    k = ctypes.WinDLL("kernel32")
    k.OpenThread.restype = wintypes.HANDLE
    done = 0
    for i in ids:
        h = k.OpenThread(0x20, False, i)
        if h:
            h = wintypes.HANDLE(h)
            done += bool(k.SetThreadPriority(h, -1))
            k.CloseHandle(h)
    return done


def in_background(create: Callable):
    """Run `create()` and lower every thread it started."""
    before = thread_ids()
    made = create()
    lower(thread_ids() - before)
    return made


def lower_this_thread() -> None:
    import threading
    lower({threading.get_native_id()})
