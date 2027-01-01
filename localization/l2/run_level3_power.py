"""Battery state on Windows: (on_battery, percent)."""
import ctypes


class Power(ctypes.Structure):
    _fields_ = [("ac", ctypes.c_byte), ("flag", ctypes.c_byte), ("percent", ctypes.c_ubyte), ("x", ctypes.c_byte),
                ("left", ctypes.c_ulong), ("full", ctypes.c_ulong)]


def status():
    p = Power()
    ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(p))
    return p.ac == 0, p.percent
