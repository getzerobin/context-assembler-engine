"""Cheap system-memory readings for long local LLM runs (Windows only; ``None`` elsewhere).

Both readings are shown by ``eval.progress``. The F1 stalls happened at about 0.3-0.4 GB
available: Ollama's llama-server (~4.5 GB with the model and a 10k context on the iGPU) plus
resident apps (IDE, browser) on a 15.5 GB laptop. Inference then crawls instead of failing.
The nonpaged pool is a cheap check that kernel/driver memory is NOT the cause (1.2 GB seen).
"""

from __future__ import annotations

import ctypes
import sys

GB = 2**30


def free_ram_gb() -> float | None:
    """Available physical memory (free + standby), in GB."""
    if sys.platform != "win32":
        return None

    class MemStatus(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    m = MemStatus()
    m.dwLength = ctypes.sizeof(MemStatus)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))  # type: ignore[attr-defined]
    return m.ullAvailPhys / GB


def nonpaged_pool_gb() -> float | None:
    """Kernel nonpaged pool, in GB (``GetPerformanceInfo``; microseconds to call)."""
    if sys.platform != "win32":
        return None
    size_t = ctypes.c_size_t

    class PerfInfo(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("CommitTotal", size_t),
            ("CommitLimit", size_t),
            ("CommitPeak", size_t),
            ("PhysicalTotal", size_t),
            ("PhysicalAvailable", size_t),
            ("SystemCache", size_t),
            ("KernelTotal", size_t),
            ("KernelPaged", size_t),
            ("KernelNonpaged", size_t),
            ("PageSize", size_t),
            ("HandleCount", ctypes.c_ulong),
            ("ProcessCount", ctypes.c_ulong),
            ("ThreadCount", ctypes.c_ulong),
        ]

    p = PerfInfo()
    p.cb = ctypes.sizeof(PerfInfo)
    if not ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(p), p.cb):  # type: ignore[attr-defined]
        return None
    return p.KernelNonpaged * p.PageSize / GB
