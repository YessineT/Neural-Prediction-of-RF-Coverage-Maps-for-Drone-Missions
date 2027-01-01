"""
Level 3 step 1 on three maps: train on two, test on the third, in turn. Resumable: run it again after an interruption.
Waits between two models while the laptop is on battery below 40 %.
"""
import ctypes
import subprocess
import sys
import time
from pathlib import Path

MAPS = ["canyon_0000", "grid_0000", "downtown_0000"]
QUEUE = [("aug", 0), ("plain", 0), ("aug", 1), ("aug", 2)]


class Power(ctypes.Structure):
    _fields_ = [("ac", ctypes.c_byte), ("flag", ctypes.c_byte), ("percent", ctypes.c_ubyte), ("x", ctypes.c_byte),
                ("left", ctypes.c_ulong), ("full", ctypes.c_ulong)]


def low():
    p = Power()
    ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(p))
    return p.ac == 0 and p.percent < 40


ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)      # no automatic sleep while this runs
for config, seed in QUEUE:
    for t in MAPS:
        while low():
            print("on battery below 40 %: waiting for the charger", flush=True)
            time.sleep(120)
        print(f"=== {config} seed {seed}, unseen map {t}", flush=True)
        r = subprocess.run([sys.executable, "train_multi.py", "--train", *[m for m in MAPS if m != t], "--test", t,
                            "--config", config, "--seeds", str(seed)], cwd=Path(__file__).parent)
        if r.returncode:
            sys.exit(f"FAILED: {config} seed {seed} {t}")
print("ALL DONE", flush=True)
