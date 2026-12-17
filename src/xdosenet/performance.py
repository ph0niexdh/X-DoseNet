"""Windows: opt pipeline processes out of EcoQoS power throttling.

Windows 11 runs background processes at reduced speed on hybrid CPUs ("Efficiency mode"). A process may opt itself
(or another process of the same user) out with SetProcessInformation(ProcessPowerThrottling); no administrator
rights are needed and no system setting is changed. Elsewhere this is a no-op.
"""
from __future__ import annotations

import ctypes
import os
import sys

_PROCESS_POWER_THROTTLING = 4
_EXECUTION_SPEED = 0x1
_PROCESS_SET_INFORMATION = 0x0200


class _State(ctypes.Structure):
    _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong), ("StateMask", ctypes.c_ulong)]


def disable_power_throttling(pid: int | None = None) -> bool:
    """Ask Windows to run `pid` (default: this process) at full speed. Returns True on success."""
    if sys.platform != "win32":
        return False
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        own = pid is None or pid == os.getpid()
        h = k32.GetCurrentProcess() if own else k32.OpenProcess(_PROCESS_SET_INFORMATION, False, int(pid))
        if not h:
            return False
        st = _State(1, _EXECUTION_SPEED, 0)   # control execution speed, state 0 = not throttled
        ok = bool(k32.SetProcessInformation(h, _PROCESS_POWER_THROTTLING, ctypes.byref(st), ctypes.sizeof(st)))
        if not own:
            k32.CloseHandle(h)
        return ok
    except (OSError, AttributeError):
        return False
