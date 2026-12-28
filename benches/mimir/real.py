"""Boosted trees on 59 real tables: those of OpenML's tabular benchmark
(Grinsztajn et al., 2022; suites 334 to 337).

    pip install numpy xgboost lightgbm catboost
    python real.py make DIR                      # downloads about 1 GB
    python real.py run DIR LIBRARY ... > a.txt   # xgboost, lightgbm, catboost
    cargo run --release --example real_tables -- DIR > b.txt
    python real.py compare a.txt b.txt ...

The rows are shuffled once: 60% to train (50,000 at most), 20% to tell when to
stop (20,000 at most) and up to 50,000 of the rest to measure. Every library
learns up to 2,000 trees of depth 6 at a rate of 0.1 and stops when 50 more
don't help; all else is as each library has it. A line is the table, amounts or
classes, the library, the error (root mean squared, or log loss), the seconds
and the processor seconds of the fit and its answers, and the trees kept.
`ROUNDS`, `RATE` and `PATIENCE` in the environment change the settings.
"""

import csv
import json
import math
import os
import re
import sys
import time
import urllib.request

import numpy as np

SUITES = {334: 1, 335: 0, 336: 0, 337: 1}  # 1: two classes, 0: amounts
API = "https://www.openml.org/api/v1/json"
ROUNDS = int(os.environ.get("ROUNDS", 2000))
RATE = float(os.environ.get("RATE", 0.1))
PATIENCE = int(os.environ.get("PATIENCE", 50))


def get(url):
    with urllib.request.urlopen(url, timeout=600) as r:
        return r.read().decode("utf8", "replace")


def arff(text, target):
    """The columns but `target`, which of them are categories, and `target`."""
    names, kinds, lines = [], [], iter(text.splitlines())
    quoted = {"quotechar": "'", "skipinitialspace": True}
    for line in lines:
        m = re.match(r"@attribute\s+('(?:[^'\\]|\\.)*'|\"[^\"]*\"|\S+)\s+(.*)$", line.strip(), re.I)
        if m:
            kind = m[2].strip()
            names.append(m[1].strip("'\""))
            values = next(csv.reader([kind[1:-1]], **quoted)) if kind.startswith("{") else None
            kinds.append(values and {v.strip().strip("'\""): i for i, v in enumerate(values)})
        elif line.lower().startswith("@data"):
            break
    rows = csv.reader((v for v in lines if v.strip() and v[0] != "%"), **quoted)
    columns = []
    for column, kind in zip(zip(*rows), kinds):
        code = (lambda v: kind.get(v.strip("'\""), np.nan)) if kind else float
        columns.append(np.array([np.nan if v == "?" else code(v) for v in column], float))
    t = names.index(target)
    rest = [i for i in range(len(names)) if i != t]
    return np.stack([columns[i] for i in rest], 1), np.array([bool(kinds[i]) for i in rest]), columns[t]


def make(folder):
    os.makedirs(folder, exist_ok=True)
    for suite, two in SUITES.items():
        for table in json.loads(get(f"{API}/study/{suite}"))["study"]["data"]["data_id"]:
            path = f"{folder}/{table}.bin"
            if os.path.exists(path):
                continue
            about = json.loads(get(f"{API}/data/{table}"))["data_set_description"]
            x, categories, y = arff(get(about["url"]), about["default_target_attribute"])
            if two:
                y = np.unique(y, return_inverse=True)[1].astype(float)
            n = len(x)
            order = np.random.default_rng(0).permutation(n)
            a = min(int(0.6 * n), 50_000)
            b = a + min(int(0.2 * n), 20_000)
            order = order[: min(n, b + 50_000)]
            with open(path, "wb") as f:
                np.array([len(order), x.shape[1], a, b, two, *categories], np.int64).tofile(f)
                x[order].tofile(f)
                y[order].tofile(f)
            print(table, about["name"], n, x.shape[1], flush=True)


def read(path):
    n, d, a, b, two = (int(v) for v in np.fromfile(path, np.int64, 5))
    categories = np.fromfile(path, np.int64, d, offset=40) == 1
    v = np.fromfile(path, float, offset=40 + 8 * d)
    return v[: n * d].reshape(n, d), v[n * d :], categories, a, b, two == 1


def xgboost(x, y, categories, a, b, two):
    import xgboost as xgb

    more = {}
    if categories.any():
        more = {"feature_types": ["c" if c else "q" for c in categories], "enable_categorical": True}
    train, stop, test = (xgb.DMatrix(x[i:j], y[i:j], **more) for i, j in ((0, a), (a, b), (b, len(x))))
    p = {"objective": "binary:logistic" if two else "reg:squarederror", "eta": RATE, "seed": 1}
    m = xgb.train(p, train, ROUNDS, evals=[(stop, "stop")], early_stopping_rounds=PATIENCE, verbose_eval=False)
    return m.predict(test, iteration_range=(0, m.best_iteration + 1)), m.best_iteration + 1


def lightgbm(x, y, categories, a, b, two):
    import lightgbm as lgb

    columns = np.flatnonzero(categories).tolist() or "auto"
    train = lgb.Dataset(x[:a], y[:a], categorical_feature=columns, params={"verbose": -1})
    stop = lgb.Dataset(x[a:b], y[a:b], reference=train)
    p = {"objective": "binary" if two else "l2", "learning_rate": RATE, "verbose": -1, "seed": 1}
    calls = [lgb.early_stopping(PATIENCE, verbose=False)]
    m = lgb.train(p, train, ROUNDS, valid_sets=[stop], callbacks=calls)
    return m.predict(x[b:]), m.best_iteration


def catboost(x, y, categories, a, b, two):
    import catboost as cb

    columns = np.flatnonzero(categories).tolist()
    if columns:
        codes = np.nan_to_num(x[:, columns], nan=-1).astype(int)
        x = x.astype(object)
        x[:, columns] = codes
    kind = cb.CatBoostClassifier if two else cb.CatBoostRegressor
    m = kind(iterations=ROUNDS, learning_rate=RATE, random_seed=1, verbose=False,
             early_stopping_rounds=PATIENCE, allow_writing_files=False)
    m.fit(cb.Pool(x[:a], y[:a], columns), eval_set=cb.Pool(x[a:b], y[a:b], columns))
    test = cb.Pool(x[b:], cat_features=columns)
    return m.predict_proba(test)[:, 1] if two else m.predict(test), m.tree_count_


def run(folder, libraries):
    for name in sorted(f for f in os.listdir(folder) if f.endswith(".bin")):
        x, y, categories, a, b, two = read(f"{folder}/{name}")
        for library in libraries:
            t, c = time.time(), time.process_time()
            p, trees = globals()[library](x, y, categories, a, b, two)
            t, c = time.time() - t, time.process_time() - c
            if two:
                p = np.clip(p.astype(float), 1e-15, 1 - 1e-15)
                error = -np.mean(np.where(y[b:] > 0.5, np.log(p), np.log(1 - p)))
            else:
                error = np.sqrt(np.mean((y[b:] - p) ** 2))
            kind = "classes" if two else "amounts"
            print(f"{name[:-4]}\t{kind}\t{library}\t{error:.6g}\t{t:.2f}\t{c:.2f}\t{trees}", flush=True)


def compare(files):
    """Each library's errors as a share of the first's: their geometric means."""
    runs = {}
    for path in files:
        with open(path) as f:
            for line in f:
                table, kind, library, error, _, cpu, _ = line.split("\t")
                runs.setdefault(library, {})[table, kind] = float(error), float(cpu)
    first = next(iter(runs.values()))
    tables = [t for t in first if all(t in r for r in runs.values())]
    print(f"{len(tables)} tables")
    for library, r in runs.items():
        shares = [
            math.exp(np.mean([math.log(r[t][0] / first[t][0]) for t in tables if t[1] == kind]))
            for kind in ("amounts", "classes")
        ]
        best = sum(r[t][0] == min(o[t][0] for o in runs.values()) for t in tables)
        cpu = sum(r[t][1] for t in tables)
        print(f"{library:10} amounts {shares[0]:.3f}  classes {shares[1]:.3f}  best on {best}  {cpu:.0f} s of processor time")


if __name__ == "__main__":
    what, rest = sys.argv[1], sys.argv[2:]
    if what == "make":
        make(*rest)
    elif what == "run":
        run(rest[0], rest[1:])
    else:
        compare(rest)
