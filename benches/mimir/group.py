"""Trains other libraries across processes, each with its share of the rows.

    pip install numpy xgboost lightgbm torch tensorflow-cpu
    python group.py DIR MEMBERS LIBRARY [TABLE ...]

LIBRARY is xgboost, lightgbm, lightgbm_linear, pytorch, pytorch_muon or
tensorflow. The members run on this machine and share its cores out evenly, as
those of `examples/group.rs`. Settings are those of `libraries.py`: the networks
see batches of 2,048 rows, a part from each member, whose gradients
DistributedDataParallel or MultiWorkerMirroredStrategy adds up. Every line is
the library, the table, the model, the seconds from when all members have their
rows to when the last has the model, and the error.
"""

import json
import os
import socket
import subprocess
import sys
import time

import numpy as np

from libraries import DEPTH, NETWORKS, RATE, ROUNDS, TABLES, read


def share(v, rank, size):
    return v[len(v) * rank // size : len(v) * (rank + 1) // size].copy()


def ports(n):
    held = [socket.create_server(("127.0.0.1", 0)) for _ in range(n)]
    out = [s.getsockname()[1] for s in held]
    for s in held:
        s.close()
    return out


def xgboost(rank, size, at, threads):
    import xgboost as xgb
    from xgboost import collective as c

    c.init(dmlc_communicator="rabit", dmlc_tracker_uri="127.0.0.1", dmlc_tracker_port=at[-1], dmlc_task_id=str(rank))

    def fit(kind, x, y):
        p = {"max_depth": DEPTH, "eta": RATE, "tree_method": "hist", "max_bin": 256, "lambda": 1, "nthread": threads}
        p["objective"] = {0: "reg:squarederror", 1: "count:poisson", 2: "binary:logistic"}.get(kind, "multi:softprob")
        if kind > 2:
            p["num_class"] = kind
        m = xgb.train(p, xgb.QuantileDMatrix(x, y, max_bin=256, nthread=threads), ROUNDS)
        return lambda t: m.inplace_predict(t)

    return fit, lambda: c.allreduce(np.zeros(1), c.Op.SUM)


def lightgbm(rank, size, at, threads, **more):
    import lightgbm as lgb

    def fit(kind, x, y):
        p = {
            "max_depth": DEPTH, "num_leaves": 2**DEPTH, "learning_rate": RATE, "max_bin": 255,
            "lambda_l2": 1, "min_sum_hessian_in_leaf": 1, "min_data_in_leaf": 1, "verbose": -1,
            "num_threads": threads, "tree_learner": "data", "num_machines": size, "local_listen_port": at[rank],
            "machines": ",".join(f"127.0.0.1:{p}" for p in at[:size]), "pre_partition": True, **more,
        }
        p["objective"] = {0: "regression", 1: "poisson", 2: "binary"}.get(kind, "multiclass")
        if kind > 2:
            p["num_class"] = kind
        m = lgb.train(p, lgb.Dataset(x, y, params=p), ROUNDS)
        return m.predict

    return fit, None


def lightgbm_linear(*a):
    return lightgbm(*a, linear_tree=True)


def pytorch(rank, size, at, threads, muon=False):
    import torch
    import torch.distributed as dist
    from torch import nn

    torch.set_num_threads(threads)
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(at[-1]))
    dist.init_process_group("gloo", rank=rank, world_size=size)

    def fit(kind, x, y):
        torch.manual_seed(1)
        x, t = torch.from_numpy(x), torch.from_numpy(y)
        sums = torch.tensor([t.double().sum(), (t.double() ** 2).sum(), float(len(t))], dtype=torch.float64)
        dist.all_reduce(sums)
        mean = float(sums[0] / sums[2]) if kind == 0 else 0.0
        std = float((sums[1] / sums[2] - mean**2) ** 0.5) if kind == 0 else 1.0
        t = (t - mean) / std if kind < 2 else t.float() if kind == 2 else t.long()
        layers, width = [], x.shape[1]
        for _ in range(3):
            layers += [nn.Linear(width, 256), nn.SiLU()]
            width = 256
        net = nn.Sequential(*layers, nn.Linear(width, kind if kind > 2 else 1))
        ddp = nn.parallel.DistributedDataParallel(net, gradient_as_bucket_view=True)
        loss = {0: nn.MSELoss(), 1: nn.PoissonNLLLoss(), 2: nn.BCEWithLogitsLoss()}.get(kind, nn.CrossEntropyLoss())
        batch, passes = 2048 // size, 5 if muon else 10
        steps = passes * -(-len(x) // batch)
        hidden = [m.weight for m in net if isinstance(m, nn.Linear)][:-1] if muon else []
        rest = [p for p in net.parameters() if all(p is not h for h in hidden)]
        opts = [torch.optim.AdamW(rest, weight_decay=1e-4)]
        rates = [torch.optim.lr_scheduler.OneCycleLR(opts[0], 8e-3 if muon else 4e-3, total_steps=steps)]
        if muon:
            opts.append(torch.optim.Muon(hidden, lr=0.01, weight_decay=1e-4))
            rates.append(torch.optim.lr_scheduler.OneCycleLR(opts[1], 0.01, total_steps=steps, cycle_momentum=False))
        torch.manual_seed(100 + rank)
        for _ in range(passes):
            for i in torch.randperm(len(x)).split(batch):
                out = ddp(x[i])
                ddp.zero_grad()
                loss(out if kind > 2 else out[:, 0], t[i]).backward()
                for o in opts + rates:
                    o.step()

        def predict(rows):
            with torch.no_grad():
                out = net(torch.from_numpy(rows.copy()))
                if kind > 2:
                    return out.softmax(1).numpy()
                out = out[:, 0]
                return (out * std + mean if kind == 0 else out.exp() if kind == 1 else out.sigmoid()).numpy()

        return predict

    return fit, dist.barrier


def pytorch_muon(*a):
    return pytorch(*a, muon=True)


def tensorflow(rank, size, at, threads):
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    os.environ["TF_CONFIG"] = json.dumps(
        {"cluster": {"worker": [f"127.0.0.1:{p}" for p in at[:size]]}, "task": {"type": "worker", "index": rank}}
    )
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(threads)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    strategy = tf.distribute.MultiWorkerMirroredStrategy()
    keras = tf.keras

    def fit(kind, x, y):
        keras.utils.set_random_seed(1)
        ctx = tf.distribute.get_replica_context
        add = tf.function(lambda v: strategy.run(lambda u: ctx().all_reduce("sum", u), args=(v,)))
        s = add(tf.constant([y.sum(dtype=np.float64), (y.astype(np.float64) ** 2).sum(), len(y)])).numpy()
        mean = s[0] / s[2] if kind == 0 else 0.0
        std = (s[1] / s[2] - mean**2) ** 0.5 if kind == 0 else 1.0
        x, t = tf.constant(x), tf.constant(((y - mean) / std).astype(np.float32) if kind <= 2 else y.astype(np.int32))
        batch, passes = 2048 // size, 10
        whole = len(y) // batch
        steps, up = passes * whole, 3 * passes * whole // 10
        with strategy.scope():
            net = keras.Sequential(
                [keras.Input((x.shape[1],))]
                + [keras.layers.Dense(256, activation="silu") for _ in range(3)]
                + [keras.layers.Dense(kind if kind > 2 else 1)]
            )
            rate = keras.optimizers.schedules.CosineDecay(
                1.6e-4, steps - up, alpha=1e-5, warmup_target=4e-3, warmup_steps=up
            )
            opt = keras.optimizers.AdamW(rate, weight_decay=1e-4)
            opt.build(net.trainable_variables)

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
                loss = tf.reduce_mean(loss) / size
            opt.apply_gradients(zip(tape.gradient(loss, net.trainable_variables), net.trainable_variables))

        @tf.function
        def one_pass():
            order = tf.random.shuffle(tf.range(len(y)), seed=rank)
            for i in tf.range(whole):
                rows = tf.ensure_shape(order[i * batch : (i + 1) * batch], (batch,))
                strategy.run(step, args=(tf.gather(x, rows), tf.gather(t, rows)))

        for _ in range(passes):
            one_pass()

        def predict(rows):
            out = net(tf.constant(rows))
            if kind > 2:
                return tf.nn.softmax(out).numpy()
            out = out[:, 0].numpy().astype(np.float64)
            return out * std + mean if kind == 0 else np.exp(out) if kind == 1 else 1 / (1 + np.exp(-out))

        return predict

    one = tf.function(lambda: strategy.run(lambda: tf.distribute.get_replica_context().all_reduce("sum", 1.0)))
    return fit, lambda: one().numpy()


def member(folder, table, library, rank, size, threads, at):
    fit, wait = globals()[library](rank, size, at, threads)
    kind, x, test, y, truth = read(f"{folder}/{table}.bin")
    x, y = share(x, rank, size), share(y, rank, size)
    if wait:
        wait()
    start = time.perf_counter()
    predict = fit(kind, x, y)
    if wait:
        wait()
    secs = time.perf_counter() - start
    if rank:
        return
    p = np.asarray(predict(test), np.float64)
    if kind == 2 and p.ndim == 1:
        p = np.stack([1 - p, p], 1)
    model = "neural_net" if library in NETWORKS else "boosted_trees"
    print(f"{library}\t{table}\t{model}\t{secs:.3f}\t{np.mean((p.ravel() - truth) ** 2):.6f}", flush=True)


def main():
    if sys.argv[1] == "member":
        folder, table, library, rank, size, threads = sys.argv[2:8]
        member(folder, table, library, int(rank), int(size), int(threads), [int(p) for p in sys.argv[8:]])
        os._exit(0)
    folder, size, library = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    threads = max(os.cpu_count() // size, 1)
    for table in sys.argv[4:] or TABLES:
        at, tracker = ports(size + 1), None
        if library == "xgboost":
            from xgboost.tracker import RabitTracker

            tracker = RabitTracker(host_ip="127.0.0.1", n_workers=size, port=at[-1])
            tracker.start()
        env = {**os.environ, "OMP_NUM_THREADS": str(threads)}
        args = [sys.executable, __file__, "member", folder, table, library]
        all_ = [
            subprocess.Popen([*args, str(r), str(size), str(threads), *map(str, at)], env=env) for r in range(size)
        ]
        if any([m.wait() for m in all_]):
            sys.exit(f"{library} failed on {table}")


if __name__ == "__main__":
    main()
