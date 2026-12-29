"""Trains other libraries on the tables of `examples/against_mimir.rs`.

    pip install numpy xgboost lightgbm catboost ydf torch tensorflow-cpu
    python libraries.py DIR [REPEATS] [LIBRARY ...]

The boosted trees have the settings of the other programs: 100 rounds, depth
6, learning rate 0.1, an L2 penalty of 1, 256 bins. `catboost_own` has CatBoost's
own settings instead, 1,000 rounds above all. YDF is the library behind
TensorFlow's decision forests. PyTorch and TensorFlow train a neural network.

With `DEVICE=cuda`, or `mps` for PyTorch, those that can train on a GPU do, after
a fit that isn't counted, for the first of a process takes longer. Every line is
the library, the table, the model, the fastest fit's seconds, the error, a fit's
seconds of processor time over all cores, and when each fit started and ended, for
`watch.py`. The error is the mean squared distance from the truth, on rows no library
has seen.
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
NETWORKS = ("pytorch", "pytorch_muon", "tensorflow")
DEVICE = os.environ.get("DEVICE", "cpu")
CUDA = DEVICE == "cuda"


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
    if CUDA:
        p["device"] = "cuda"
    m = xgb.train(p, xgb.QuantileDMatrix(x, y, max_bin=256), ROUNDS)
    return lambda t: m.predict(xgb.DMatrix(t))


def lightgbm(kind, x, y, **more):
    import lightgbm as lgb

    p = {
        "max_depth": DEPTH, "num_leaves": 2**DEPTH, "learning_rate": RATE, "max_bin": 255,
        "lambda_l2": 1, "min_sum_hessian_in_leaf": 1, "min_data_in_leaf": 1, "verbose": -1,
    }
    p["objective"] = {0: "regression", 1: "poisson", 2: "binary"}.get(kind, "multiclass")
    if kind > 2:
        p["num_class"] = kind
    p.update(more)
    m = lgb.train(p, lgb.Dataset(x, y, params=more), ROUNDS)
    return m.predict


def lightgbm_linear(kind, x, y):
    return lightgbm(kind, x, y, linear_tree=True)


def catboost(kind, x, y, **own):
    import catboost as cb

    p = own or {"iterations": ROUNDS, "depth": DEPTH, "learning_rate": RATE, "l2_leaf_reg": 1, "border_count": 254}
    p["loss_function"] = {0: "RMSE", 1: "Poisson", 2: "Logloss"}.get(kind, "MultiClass")
    if CUDA:
        p |= {"task_type": "GPU", "devices": "0"}
    p |= {"verbose": False, "allow_writing_files": False, "random_seed": 1}
    if kind > 1:
        return cb.CatBoostClassifier(**p).fit(x, y.astype(np.int64)).predict_proba
    m = cb.CatBoostRegressor(**p).fit(x, y)
    return lambda t: m.predict(t, prediction_type="Exponent" if kind == 1 else "RawFormulaVal")


def catboost_own(kind, x, y):
    return catboost(kind, x, y, iterations=1000)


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


def pytorch(kind, x, y, muon=False):
    """Three hidden layers of 256: ten passes with AdamW on a one-cycle rate,
    the usual recipe, or five with Muon for the hidden weights."""
    import torch
    from torch import nn

    torch.manual_seed(1)
    device = DEVICE
    if CUDA:
        # What PyTorch's own advice for speed on such a GPU says.
        torch.set_float32_matmul_precision("high")
    x, t = torch.from_numpy(x.copy()).to(device), torch.from_numpy(y.copy()).to(device)
    mean, std = (t.mean(), t.std()) if kind == 0 else (0.0, 1.0)
    t = (t - mean) / std if kind < 2 else t.float() if kind == 2 else t.long()
    layers, width = [], x.shape[1]
    for _ in range(3):
        layers += [nn.Linear(width, 256), nn.SiLU()]
        width = 256
    net = nn.Sequential(*layers, nn.Linear(width, kind if kind > 2 else 1)).to(device)
    loss = {0: nn.MSELoss(), 1: nn.PoissonNLLLoss(), 2: nn.BCEWithLogitsLoss()}.get(kind, nn.CrossEntropyLoss())
    batch, passes = 2048, 5 if muon else 10
    steps = passes * -(-len(x) // batch)
    hidden = [m.weight for m in net if isinstance(m, nn.Linear)][:-1] if muon else []
    rest = [p for p in net.parameters() if all(p is not h for h in hidden)]
    opts = [torch.optim.AdamW(rest, weight_decay=1e-4, fused=True if CUDA else None)]
    rates = [torch.optim.lr_scheduler.OneCycleLR(opts[0], 8e-3 if muon else 4e-3, total_steps=steps)]
    if muon:
        opts.append(torch.optim.Muon(hidden, lr=0.01, weight_decay=1e-4))
        rates.append(torch.optim.lr_scheduler.OneCycleLR(opts[1], 0.01, total_steps=steps, cycle_momentum=False))
    for _ in range(passes):
        for i in torch.randperm(len(x), device=device).split(batch):
            out = net(x[i])
            net.zero_grad()
            loss(out if kind > 2 else out[:, 0], t[i]).backward()
            for o in opts + rates:
                o.step()
    # What a GPU has yet to do.
    next(net.parameters()).sum().item()

    def predict(rows):
        with torch.no_grad():
            out = net(torch.from_numpy(rows.copy()).to(device))
            if kind > 2:
                return out.softmax(1).cpu().numpy()
            out = out[:, 0]
            return (out * std + mean if kind == 0 else out.exp() if kind == 1 else out.sigmoid()).cpu().numpy()

    return predict


def pytorch_muon(kind, x, y):
    return pytorch(kind, x, y, muon=True)


def tensorflow(kind, x, y):
    """PyTorch's network and usual recipe in Keras, its step compiled by XLA."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import tensorflow as tf
    from tensorflow import keras

    keras.utils.set_random_seed(1)
    mean, std = (y.mean(), y.std()) if kind == 0 else (0.0, 1.0)
    x, t = tf.constant(x), tf.constant((y - mean) / std if kind <= 2 else y.astype(np.int32))
    net = keras.Sequential(
        [keras.Input((x.shape[1],))]
        + [keras.layers.Dense(256, activation="silu") for _ in range(3)]
        + [keras.layers.Dense(kind if kind > 2 else 1)]
    )
    batch, passes = 2048, 10
    whole = len(y) // batch
    steps, up = passes * whole, 3 * passes * whole // 10
    rate = keras.optimizers.schedules.CosineDecay(1.6e-4, steps - up, alpha=1e-5, warmup_target=4e-3, warmup_steps=up)
    opt = keras.optimizers.AdamW(rate, weight_decay=1e-4)
    opt.build(net.trainable_variables)

    @tf.function(jit_compile=True)
    def step(a, b):
        with tf.GradientTape() as tape:
            out = net(a, training=True)
            if kind > 2:
                loss = tf.nn.sparse_softmax_cross_entropy_with_logits(b, out)
            elif kind == 2:
                loss = tf.nn.sigmoid_cross_entropy_with_logits(b, out[:, 0])
            elif kind == 1:
                loss = tf.exp(out[:, 0]) - b * out[:, 0]
            else:
                loss = tf.square(out[:, 0] - b)
            loss = tf.reduce_mean(loss)
        opt.apply_gradients(zip(tape.gradient(loss, net.trainable_variables), net.trainable_variables))

    @tf.function
    def one_pass():
        order = tf.random.shuffle(tf.range(len(y)))
        for i in tf.range(whole):
            rows = tf.ensure_shape(order[i * batch : (i + 1) * batch], (batch,))
            step(tf.gather(x, rows), tf.gather(t, rows))

    for _ in range(passes):
        one_pass()

    def predict(rows):
        out = net(tf.constant(rows))
        if kind > 2:
            return tf.nn.softmax(out).numpy()
        out = out[:, 0].numpy().astype(np.float64)
        return out * std + mean if kind == 0 else np.exp(out) if kind == 1 else 1 / (1 + np.exp(-out))

    return predict


def main():
    folder, repeats = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3
    every = (xgboost, lightgbm, lightgbm_linear, catboost, catboost_own, ydf, pytorch, pytorch_muon, tensorflow)
    every = {f.__name__: f for f in every}
    warm = set()
    for table in TABLES:
        kind, x, test, y, truth = read(f"{folder}/{table}.bin")
        for name in sys.argv[3:] or every:
            if DEVICE != "cpu" and name not in warm:
                every[name](kind, x, y)
                warm.add(name)
            fits = 1 if name in NETWORKS and DEVICE == "cpu" else repeats
            best, used, when = float("inf"), time.process_time(), []
            for _ in range(fits):
                began, start = time.time(), time.perf_counter()
                predict = every[name](kind, x, y)
                best = min(best, time.perf_counter() - start)
                when.append(f"{began:.3f}-{time.time():.3f}")
            cpu, when = (time.process_time() - used) / fits, ",".join(when)
            p = np.asarray(predict(test), np.float64)
            if kind == 2 and p.ndim == 1:
                p = np.stack([1 - p, p], 1)
            error = np.mean((p.ravel() - truth) ** 2)
            model = "neural_net" if name in NETWORKS else "boosted_trees"
            print(f"{name}\t{table}\t{model}\t{best:.3f}\t{error:.6f}\t{cpu:.2f}\t{when}", flush=True)


if __name__ == "__main__":
    main()
