"""
Simulates the 20 new maps of Level 3 (maps_level3.py), 5 drone positions each. Every position is saved when finished:
run it again after an interruption and it continues. Pauses only on battery at 15 % or less, to avoid a dead battery.
"""
import ctypes
import subprocess
import sys
import time
from pathlib import Path

from maps_level3 import maps
from run_level3_power import status

HERE = Path(__file__).resolve().parent
DRONES = 5


def low():
    on_battery, percent = status()
    return on_battery and percent <= 15


def left(name):
    return [i for i in range(DRONES) if not (HERE / "data" / name / f"drone_{i:02d}.npz").exists()]


def trace(name, seed):
    while low():
        print("battery at 15 % or less: waiting for the charger", flush=True)
        time.sleep(60)
    p = subprocess.Popen([sys.executable, "-u", "make_dataset.py", name, "--num-drones", str(DRONES), "--base-drones",
                          str(DRONES), "--test-drones", "0", "--val-drones", "0", "--seed", str(seed)], cwd=HERE)
    while p.poll() is None:
        time.sleep(15)
        if low():
            print("battery at 15 % or less: stopping, the current position will be redone", flush=True)
            p.kill(); p.wait()
            return trace(name, seed)
    return p.returncode


if __name__ == "__main__":
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)      # no automatic sleep while this runs
    for attempt in (1, 2):
        for name, use, seed in maps():
            if left(name):
                print(f"=== {time.strftime('%d %b %H:%M')} {name} ({use}), battery/charger {status()}", flush=True)
                if trace(name, seed):
                    print(f"PROBLEM on {name}, attempt {attempt}", flush=True)
    bad = {n: left(n) for n, _, _ in maps() if left(n)}
    print(f"{time.strftime('%d %b %H:%M')} " + (f"MISSING {bad}" if bad else "ALL 20 MAPS DONE"), flush=True)
    sys.exit(bool(bad))
