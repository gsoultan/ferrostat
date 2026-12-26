"""Trains other libraries on the tables of `examples/against_mimir.rs`.

    pip install numpy xgboost lightgbm ydf torch
    python libraries.py DIR [REPEATS] [LIBRARY ...]

The boosted trees have the settings of the other programs: 100 rounds, depth
6, learning rate 0.1, an L2 penalty of 1, 256 bins. YDF is the library behind
TensorFlow's decision forests. PyTorch has no boosted trees; a neural network
stands for it. Every line is the library, the table, the model, the fastest
fit's seconds, the error, and that fit's seconds of processor time over all
cores. The error is the mean squared distance from the truth, on rows no
library has seen.
"""

import os
import sys
import time

import numpy as np

TABLES = [
    "friedman", "additive", "interaction", "steps", "heavy_noise",
    "counts", "two_classes", "rare_class", "three_classes",
]
ROUNDS, DEPTH, RATE = 100, 6, 0.1


def read(path):
    head = np.fromfile(path, np.uint32, 4)
    rows, test, d, kind = (int(v) for v in head)
    v = np.fromfile(path, np.float32, offset=16)
    n = (rows + test) * d
    x, y, truth = v[:n].reshape(-1, d), v[n : n + rows + test], v[n + rows + test :]
    return kind, x[:rows], x[rows:], y[:rows], truth


def xgboost(kind, x, y):
    import xgboost as xgb

    p = {"max_depth": DEPTH, "eta": RATE, "tree_method": "hist", "max_bin": 256, "lambda": 1}
    p["objective"] = {0: "reg:squarederror", 1: "count:poisson", 2: "binary:logistic"}.get(kind, "multi:softprob")
    if kind > 2:
        p["num_class"] = kind
    m = xgb.train(p, xgb.QuantileDMatrix(x, y, max_bin=256), ROUNDS)
    return lambda t: m.predict(xgb.DMatrix(t))


def lightgbm(kind, x, y):
    import lightgbm as lgb

    p = {
        "max_depth": DEPTH, "num_leaves": 2**DEPTH, "learning_rate": RATE, "max_bin": 255,
        "lambda_l2": 1, "min_sum_hessian_in_leaf": 1, "min_data_in_leaf": 1, "verbose": -1,
    }
    p["objective"] = {0: "regression", 1: "poisson", 2: "binary"}.get(kind, "multiclass")
    if kind > 2:
        p["num_class"] = kind
    m = lgb.train(p, lgb.Dataset(x, y), ROUNDS)
    return m.predict


def ydf(kind, x, y):
    import ydf

    ydf.verbose(0)
    task = ydf.Task.REGRESSION if kind < 2 else ydf.Task.CLASSIFICATION
    more = {"loss": "POISSON"} if kind == 1 else {}
    m = ydf.GradientBoostedTreesLearner(
        label="y", task=task, num_trees=ROUNDS, max_depth=DEPTH + 1, shrinkage=RATE,
        l2_regularization=1.0, validation_ratio=0.0, early_stopping="NONE",
        discretize_numerical_columns=True, num_discretized_numerical_bins=255,
        num_threads=os.cpu_count(), **more,
    ).train({"x": x, "y": y if kind < 2 else y.astype(np.int64)})
    return lambda t: m.predict({"x": t})


def pytorch(kind, x, y):
    """Three hidden layers of 256, ten passes with Adam on a one-cycle rate."""
    import torch
    from torch import nn

    torch.manual_seed(1)
    x, t = torch.from_numpy(x.copy()), torch.from_numpy(y.copy())
    mean, std = (t.mean(), t.std()) if kind == 0 else (0.0, 1.0)
    t = (t - mean) / std if kind < 2 else t.float() if kind == 2 else t.long()
    layers, width = [], x.shape[1]
    for _ in range(3):
        layers += [nn.Linear(width, 256), nn.SiLU()]
        width = 256
    net = nn.Sequential(*layers, nn.Linear(width, kind if kind > 2 else 1))
    loss = {0: nn.MSELoss(), 1: nn.PoissonNLLLoss(), 2: nn.BCEWithLogitsLoss()}.get(kind, nn.CrossEntropyLoss())
    batch, passes = 2048, 10
    steps = passes * -(-len(x) // batch)
    opt = torch.optim.AdamW(net.parameters(), weight_decay=1e-4)
    rate = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=steps)
    for _ in range(passes):
        for i in torch.randperm(len(x)).split(batch):
            out = net(x[i])
            opt.zero_grad()
            loss(out if kind > 2 else out[:, 0], t[i]).backward()
            opt.step()
            rate.step()

    def predict(rows):
        with torch.no_grad():
            out = net(torch.from_numpy(rows.copy()))
            if kind > 2:
                return out.softmax(1).numpy()
            out = out[:, 0]
            return (out * std + mean if kind == 0 else out.exp() if kind == 1 else out.sigmoid()).numpy()

    return predict


def main():
    folder, repeats = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3
    every = {f.__name__: f for f in (xgboost, lightgbm, ydf, pytorch)}
    for table in TABLES:
        kind, x, test, y, truth = read(f"{folder}/{table}.bin")
        for name in sys.argv[3:] or every:
            best, cpu = float("inf"), 0.0
            for _ in range(repeats if name != "pytorch" else 1):
                start, used = time.perf_counter(), time.process_time()
                predict = every[name](kind, x, y)
                secs = time.perf_counter() - start
                if secs < best:
                    best, cpu = secs, time.process_time() - used
            p = np.asarray(predict(test), np.float64)
            if kind == 2 and p.ndim == 1:
                p = np.stack([1 - p, p], 1)
            error = np.mean((p.ravel() - truth) ** 2)
            model = "neural_net" if name == "pytorch" else "boosted_trees"
            print(f"{name}\t{table}\t{model}\t{best:.3f}\t{error:.6f}\t{cpu:.2f}", flush=True)


main()
