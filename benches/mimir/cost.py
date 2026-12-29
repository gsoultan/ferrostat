"""What a fit costs in each library: seconds, processor time, memory and heap
allocations, with the error (squared, or the share wrong for support vector
machines), on the tables of examples/against_mimir.rs.

    cc -O2 -shared -fPIC -o /tmp/count.so heap/count.c
    LD_PRELOAD=/tmp/count.so python cost.py TABLE.bin LIBRARY MODEL

Each run trains one model in a process of its own and prints what
examples/cost.rs prints. Memory is what the process rose by above the library
and the table; the allocations are those of the C heap, so Python's own small
objects aren't among them. TensorFlow compiles its step
within the fit.
"""

import ctypes
import os
import sys
import time

import numpy as np

import libraries

TREES = ("xgboost", "lightgbm", "lightgbm_linear", "catboost", "catboost_own", "ydf")


def memory(what):
    with open("/proc/self/status") as f:
        return next(int(line.split()[1]) for line in f if line.startswith(what)) / 1024


def main():
    path, library, model = sys.argv[1:4]
    if library in TREES or model == "neural_net":
        kind, x, test, y, truth = libraries.read(path)
        fit = lambda: getattr(libraries, library)(kind, x, y)
        # Imports aren't part of the fit.
        own = {"pytorch_muon": "torch", "pytorch": "torch", "lightgbm_linear": "lightgbm", "catboost_own": "catboost"}
        __import__(own.get(library, library))
    else:
        import classify

        kind, x, test, y, truth = libraries.read(path)
        rows, make = next((r, m) for lib, name, r, m in classify.MODELS if (lib, name) == (library, model))
        rows = min(rows or len(x), len(x))
        x, y = x[:rows].copy(), y[:rows].astype(np.int64)
        if model in ("neighbors", "svm"):
            test, truth = test[:10_000], truth[: 10_000 * kind]

        def fit():
            m = make().fit(x, y)
            if hasattr(m, "predict_proba"):
                return m.predict_proba
            return lambda t: np.eye(kind)[m.predict(t)]

    try:
        heap = ctypes.CDLL(None).allocations
        heap.restype = ctypes.c_ulong
    except AttributeError:
        heap = lambda: 0
    with open("/proc/self/clear_refs", "w") as f:
        f.write("5")
    held, used, made, start = memory("VmRSS"), time.process_time(), heap(), time.perf_counter()
    predict = fit()
    secs, made = time.perf_counter() - start, heap() - made
    used, rose = time.process_time() - used, memory("VmHWM") - held

    p = np.asarray(predict(test), np.float64)
    before, start = heap(), time.process_time()
    for _ in range(10):
        predict(test)
    answering, answers = (time.process_time() - start) / 10, (heap() - before) // 10
    if kind >= 2 and p.ndim == 1:
        p = np.stack([1 - p, p], 1)
    error = np.mean((p.ravel() - truth) ** 2)
    if model in ("linear_svm", "svm"):  # which answer with a class
        error = np.mean(p.argmax(1) != truth.reshape(-1, kind).argmax(1))
    table = os.path.splitext(os.path.basename(path))[0]
    print(f"{library}\t{table}\t{model}\t{secs:.3f}\t{used:.2f}\t{rose:.0f}\t{made}\t{error:.7f}\t{answering:.3f}\t{answers}")


if __name__ == "__main__":
    main()
