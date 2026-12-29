"""Tells what a GPU did during each fit of a program.

    pip install nvidia-ml-py
    python watch.py PROGRAM [ARGUMENT ...]

runs the program, which prints a line for each model with the times at which its
fits started and ended last, as `libraries.py` and `examples/against_mimir.rs` do,
and prints each line with these numbers in place of the times: the joules that the
GPU took for a fit beyond those it takes when idle, the share of the time that it was
busy, and the most memory in use, in MiB, beyond what was in use before.
"""

import subprocess
import sys
import threading
import time

import pynvml

EVERY = 0.01


def watch(gpu, seen, stop):
    """Writes down the time, the joules so far, the use and the memory."""
    while not stop.is_set():
        seen.append((
            time.time(),
            pynvml.nvmlDeviceGetTotalEnergyConsumption(gpu) / 1000,
            pynvml.nvmlDeviceGetUtilizationRates(gpu).gpu,
            pynvml.nvmlDeviceGetMemoryInfo(gpu).used / 2**20,
        ))
        time.sleep(EVERY)


def main():
    pynvml.nvmlInit()
    gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
    seen, stop = [], threading.Event()
    thread = threading.Thread(target=watch, args=(gpu, seen, stop), daemon=True)
    thread.start()
    # What it takes when nothing runs.
    time.sleep(3)
    idle = (seen[-1][1] - seen[0][1]) / (seen[-1][0] - seen[0][0])
    before = seen[-1][3]
    program = subprocess.Popen(sys.argv[1:], stdout=subprocess.PIPE, text=True)
    for line in program.stdout:
        *line, when = line.rstrip("\n").split("\t")
        try:
            fits = [tuple(map(float, w.split("-"))) for w in when.split(",")]
        except ValueError:
            print("\t".join([*line, when]), flush=True)
            continue
        # The counters lag behind a little.
        time.sleep(0.2)
        now = list(seen)
        joules, busy, most = 0.0, [], 0.0
        for a, b in fits:
            at = [s for s in now if a <= s[0] <= b]
            if len(at) > 1:
                joules += (at[-1][1] - at[0][1]) * (b - a) / (at[-1][0] - at[0][0]) - idle * (b - a)
            busy += [s[2] for s in at]
            most = max([most, *(s[3] for s in at)])
        share = sum(busy) / max(len(busy), 1)
        print("\t".join([*line, f"{joules / len(fits):.1f}", f"{share:.0f}%", f"{most - before:.0f}"]), flush=True)
    stop.set()
    sys.exit(program.wait())


if __name__ == "__main__":
    main()
