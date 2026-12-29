"""Trains PyTorch or TensorFlow on pictures, with the network and the settings
of `ConvClassifier`, to compare with `examples/pictures.rs`.

    pip install numpy torch            # or tensorflow-cpu
    python pictures.py DIR cifar|fashion|mnist pytorch|tensorflow [option=value]...

DIR holds `cifar-10-batches-bin/`, `fashion/` and `mnist/` as they are
downloaded. The options are `epochs`, `batch`, `widths` (such as 32,64,128),
`rate`, `flips`, `seed`, `type` (bfloat16, float16 or float32), `device` (cpu, or
with PyTorch mps or cuda, which then move the pictures about too), `inner`
(whether PyTorch keeps colours innermost, which is faster on a processor and with
CUDA, and so the default there) and `warm` (whether to train once more before the
training that is measured, for the first on a GPU takes longer). The network is airbench94
(https://github.com/KellerJordan/cifar10-airbench), but for a limit on how far a
step moves the biases and the last weights, without which it doesn't learn
MNIST. The line written is the accuracy, the seconds and processor seconds of the
training, the seconds of 10,000 answers, and the peak memory.
"""

import gzip
import math
import resource
import sys
import time

import numpy as np

PULL = 2e-6  # of each picture on the weights, towards 0
BIAS, HEAD = (0.053, 0.1), (0.67, 0.5)  # rates, and the most that a step moves one


def load(folder, data):
    """Pictures `[n, colours, rows, columns]` and classes, to train and test."""
    if data == "cifar":
        def part(names):
            b = [np.fromfile(f"{folder}/cifar-10-batches-bin/{n}.bin", np.uint8) for n in names]
            b = np.concatenate(b).reshape(-1, 3073)
            return b[:, 1:].reshape(-1, 3, 32, 32), b[:, 0].astype(np.int64)

        return *part([f"data_batch_{i}" for i in range(1, 6)]), *part(["test_batch"])

    def read(name, skip):
        with gzip.open(f"{folder}/{data}/{name}-ubyte.gz") as f:
            return np.frombuffer(f.read(), np.uint8, offset=skip)

    out = []
    for part in ("train", "t10k"):
        out.append(read(f"{part}-images-idx3", 16).reshape(-1, 1, 28, 28))
        out.append(read(f"{part}-labels-idx1", 8).astype(np.int64))
    return out


def batches(x, y, o, rng, moved):
    """Batches as they are trained on: every picture moved by up to 2 pixels, and
    mirrored in every other epoch. With each comes how much training is left, of
    all of it and of the first three epochs. `moved` makes pictures of which to
    take, the row and column to start from, and whether to mirror them."""
    n = len(x)
    own, steps = rng.random(n) < 0.5, n // o.batch
    total, early = math.ceil(o.epochs * steps), math.ceil(min(o.epochs, 3) * steps)
    for step in range(total):
        epoch, at = divmod(step, steps)
        if at == 0:
            order = rng.permutation(n)
        rows = order[at * o.batch : (at + 1) * o.batch]
        mirrored = own[rows] ^ bool(epoch % 2) if o.flips else np.zeros(len(rows), bool)
        at = divmod(rng.integers(0, 25, len(rows)), 5)
        yield moved(rows, *at, mirrored), y[rows], 1 - step / total, max(0, 1 - step / early)


def by_hand(x):
    """The `moved` of `batches` on the processor."""
    h, w = x.shape[2:]

    def moved(rows, down, right, mirrored):
        p = np.pad(x[rows], ((0, 0), (0, 0), (2, 2), (2, 2)), "reflect")
        kind = 5 * down + right + 25 * mirrored
        out = np.empty((len(rows), *x.shape[1:]), np.uint8)
        for k in np.unique(kind):
            of, (a, b) = np.flatnonzero(kind == k), divmod(k % 25, 5)
            v = p[of, :, a : a + h, b : b + w]
            out[of] = v[..., ::-1] if k >= 25 else v
        return out

    return moved


def filters(x):
    """The first filters, which make neighbours' colours independent."""
    c = x.shape[1]
    p = np.lib.stride_tricks.sliding_window_view(x[:5000], (2, 2), (2, 3))
    p = p.transpose(0, 2, 3, 1, 4, 5).reshape(-1, c * 4).astype(np.float64)
    size, across = np.linalg.eigh(p.T @ p / len(p))
    f = (across / np.sqrt(size + 5e-4)).T.reshape(-1, c, 2, 2)
    return np.concatenate([f, -f]).astype(np.float32)


def first(shape, rng):
    """Weights of 3 x 3: each channel starts as one of those before it."""
    out, into = shape
    w = rng.uniform(-1, 1, (out, into, 3, 3)) / math.sqrt(9 * into)
    for i in range(min(out, into)):
        w[i], w[i, i, 1, 1] = 0, 1
    return w.astype(np.float32)


def weights(x, o, rng):
    """All that is learned: the first offsets, the last weights, and for every
    layer its 3 x 3 weights and biases."""
    mix = filters(x)
    wide, layers = len(mix), []
    for w in o.widths:
        layers += [(first((w, wide), rng), np.zeros(w, np.float32))]
        layers += [(first((w, w), rng), np.zeros(w, np.float32))]
        wide = w
    head = rng.uniform(-1, 1, (10, wide)).astype(np.float32)
    return mix, np.zeros(len(mix), np.float32), head / head.std(), layers


def pytorch(x, y, o, rng):
    import torch
    import torch.nn.functional as F

    device, cpu, cuda = torch.device(o.device), o.device == "cpu", o.device == "cuda"
    # It tries which of its ways to convolve is the fastest.
    torch.backends.cudnn.benchmark = cuda
    there = lambda v: torch.as_tensor(v).to(device)
    scale = [there(v).view(1, -1, 1, 1) for v in scales(x)]
    mix, offset, head, layers = weights(x_scaled(x[:5000], *scales(x)), o, rng)
    learn = lambda v: torch.tensor(v, device=device, requires_grad=True)
    mix, offset, head = there(mix), learn(offset), learn(head)
    layers = [(learn(w), learn(b), there(0 * b), there(0 * b + 1)) for w, b in layers]
    # NVIDIA's library doesn't normalize without a scale.
    ones = [torch.ones_like(b) if cuda else None for _, b, _, _ in layers]
    kind = getattr(torch, o.type)

    def answer(p, training):
        p = (torch.as_tensor(p).float() - scale[0]) * scale[1]
        if o.inner is True or o.inner is None and (cpu or cuda):
            p = p.contiguous(memory_format=torch.channels_last)
        with torch.autocast(device.type, kind, enabled=kind != torch.float32):
            v = F.gelu(F.conv2d(p, mix, offset))
            for i, (w, b, mean, var) in enumerate(layers):
                v = F.conv2d(v, w, padding=1)
                if i % 2 == 0:
                    v = F.max_pool2d(v, 2)
                # `momentum` is the share of the new.
                v = F.gelu(F.batch_norm(v, mean, var, ones[i], b, training, 0.6, 1e-5))
        return v.amax((2, 3)).float() @ head.T / head.shape[1]

    def turned(g):
        """`g` with all its singular values near 1."""
        m = g.flatten(1)
        wide = len(m) <= m.shape[1]
        m = m if wide else m.T
        m = m / (m.norm() + 1e-7)
        for _ in range(3):
            a = m @ m.T
            b = a @ m
            m = 3.4445 * m - 4.7750 * b + 2.0315 * a @ b
        return (m if wide else m.T).view_as(g)

    if cpu:
        moved = by_hand(x)
    else:
        big = there(np.pad(x, ((0, 0), (0, 0), (2, 2), (2, 2)), "reflect"))
        ups, asides = map(np.arange, x.shape[2:])
        colours = there(np.arange(x.shape[1])).view(1, -1, 1, 1)

        def moved(rows, down, right, mirrored):
            across = right[:, None] + np.where(mirrored[:, None], asides[::-1], asides)
            down = down[:, None] + ups
            rows, down, across = map(there, (rows, down, across))
            return big[rows.view(-1, 1, 1, 1), colours, down[:, None, :, None], across[:, None, None]]

    plain = [(offset, BIAS, True), (head, HEAD, False)]
    plain += [(b, BIAS, False) for _, b, _, _ in layers]
    speed = [torch.zeros_like(p) for p, _, _ in plain]
    turning = [torch.zeros_like(w) for w, *_ in layers]
    for p, c, left, early in batches(x, y, o, rng, moved):
        out = answer(p, True)
        loss = F.cross_entropy(out, there(c), label_smoothing=0.2, reduction="sum")
        loss.backward()
        with torch.no_grad():
            for (w, (first_rate, most), soon), v in zip(plain, speed):
                rate = first_rate * (early if soon else left)
                top = rate * w.grad.abs().max()
                g = w.grad * (most / (top + 1e-30)).clamp(max=1) + PULL * o.batch / first_rate * w
                v.mul_(0.85).add_(g)
                w.sub_(g + 0.85 * v, alpha=rate)
                w.grad = None
            for (w, *_), v in zip(layers, turning):
                v.mul_(0.6).add_(w.grad)
                w.mul_(len(w) ** 0.5 / w.norm())
                w.sub_(turned(w.grad + 0.6 * v), alpha=o.rate * left)
                w.grad = None

    if not cpu:
        head.sum().item()  # waits for the last step

    @torch.no_grad()
    def test(p):
        p = there(p.copy())
        return torch.cat([answer(v, False) for v in p.split(1000)]).cpu().numpy()

    return test


def tensorflow(x, y, o, rng):
    import tensorflow as tf

    (mean, by), kind = scales(x), tf.dtypes.as_dtype(o.type)
    mix, offset, head, layers = weights(x_scaled(x[:5000], mean, by), o, rng)
    inner = lambda w: tf.constant(w.transpose(2, 3, 1, 0))
    mix, offset, head = inner(mix), tf.Variable(offset), tf.Variable(head)
    layers = [
        (tf.Variable(inner(w)), tf.Variable(b), tf.Variable(0 * b), tf.Variable(0 * b + 1))
        for w, b in layers
    ]

    def answer(p, training):
        v = tf.cast((tf.cast(p, tf.float32) - mean) * by, kind)
        v = tf.nn.conv2d(v, tf.cast(mix, kind), 1, "VALID")
        v = tf.nn.gelu(v + tf.cast(offset, kind))
        for i, (w, b, middle, var) in enumerate(layers):
            v = tf.nn.conv2d(v, tf.cast(w, kind), 1, "SAME")
            if i % 2 == 0:
                v = tf.nn.max_pool2d(v, 2, 2, "VALID")
            one = tf.ones_like(b)
            if training:
                v, m, s, *_ = tf.raw_ops.FusedBatchNormV3(
                    x=v, scale=one, offset=b, mean=[], variance=[], epsilon=1e-5, is_training=True)
                middle.assign(0.4 * middle + 0.6 * m)
                var.assign(0.4 * var + 0.6 * s)
            else:
                v = tf.raw_ops.FusedBatchNormV3(
                    x=v, scale=one, offset=b, mean=middle, variance=var, epsilon=1e-5, is_training=False)[0]
            v = tf.nn.gelu(v)
        v = tf.cast(tf.reduce_max(v, (1, 2)), tf.float32)
        return tf.linalg.matmul(v, head, transpose_b=True) / head.shape[1]

    def turned(g):
        m = tf.transpose(tf.reshape(g, (-1, g.shape[-1])))
        wide = m.shape[0] <= m.shape[1]
        m = m if wide else tf.transpose(m)
        m = m / (tf.norm(m) + 1e-7)
        for _ in range(3):
            a = tf.linalg.matmul(m, m, transpose_b=True)
            b = a @ m
            m = 3.4445 * m - 4.7750 * b + 2.0315 * a @ b
        return tf.reshape(tf.transpose(m) if wide else m, g.shape)

    plain = [(offset, BIAS, True), (head, HEAD, False)]
    plain += [(b, BIAS, False) for _, b, _, _ in layers]
    turning = [w for w, *_ in layers]
    speed = [tf.Variable(tf.zeros_like(w)) for w in [p for p, _, _ in plain] + turning]

    @tf.function
    def step(p, c, left, early):
        with tf.GradientTape() as tape:
            c = 0.8 * tf.one_hot(c, 10) + 0.02
            loss = tf.reduce_sum(tf.nn.softmax_cross_entropy_with_logits(c, answer(p, True)))
        grads = tape.gradient(loss, [p for p, _, _ in plain] + turning)
        for (w, (first_rate, most), soon), v, g in zip(plain, speed, grads):
            rate = first_rate * (early if soon else left)
            top = rate * tf.reduce_max(tf.abs(g))
            g = g * tf.minimum(1.0, most / tf.maximum(top, 1e-30)) + PULL * o.batch / first_rate * w
            v.assign(0.85 * v + g)
            w.assign_sub(rate * (g + 0.85 * v))
        for w, v, g in zip(turning, speed[len(plain) :], grads[len(plain) :]):
            v.assign(0.6 * v + g)
            size = tf.sqrt(float(w.shape[-1])) / tf.norm(w)
            w.assign(w * size - o.rate * left * turned(g + 0.6 * v))

    for p, c, left, early in batches(x, y, o, rng, by_hand(x)):
        step(p.transpose(0, 2, 3, 1), c, tf.constant(left, tf.float32), tf.constant(early, tf.float32))
    ask = tf.function(lambda p: answer(p, False))
    parts = lambda p: [p[i : i + 1000] for i in range(0, len(p), 1000)]
    return lambda p: np.concatenate([ask(v).numpy() for v in parts(p.transpose(0, 2, 3, 1))])


def scales(x):
    """The mean of each colour, and what to multiply it by."""
    v = [x[:, i].astype(np.float32) for i in range(x.shape[1])]
    return np.array([c.mean(dtype=float) for c in v], np.float32), np.array([1 / c.std(dtype=float) for c in v], np.float32)


def x_scaled(x, mean, by):
    return (x.astype(np.float32) - mean.reshape(1, -1, 1, 1)) * by.reshape(1, -1, 1, 1)


class Options:
    def __init__(self, data, given):
        self.epochs, self.batch, self.widths, self.rate = 8.0, 1024, [64, 256, 256], 0.17
        self.flips, self.seed, self.type = data != "mnist", 1, "bfloat16"
        self.device, self.inner, self.warm = "cpu", None, False
        for option in given:
            key, value = option.split("=")
            yes = lambda v: v == "1"
            of = {"epochs": float, "rate": float, "type": str, "device": str, "flips": yes, "inner": yes, "warm": yes}
            of = of.get(key, int)
            setattr(self, key, [int(v) for v in value.split(",")] if key == "widths" else of(value))


def main():
    folder, data, library, *given = sys.argv[1:]
    x, y, tx, ty = load(folder, data)
    o = Options(data, given)
    # The library's start isn't timed.
    __import__({"pytorch": "torch"}.get(library, library))
    fit = lambda: globals()[library](x, y, o, np.random.default_rng(o.seed))
    if o.warm:
        fit()
    t, c = time.time(), time.process_time()
    test = fit()
    t, c = time.time() - t, time.process_time() - c
    start = time.time()
    # As it is and moved to either side, and all of that in a mirror.
    moved = np.pad(tx, ((0, 0), (0, 0), (1, 1), (1, 1)), "reflect")
    h, w = tx.shape[2:]
    out = 0
    for at, share in ((1, 0.5), (0, 0.25), (2, 0.25)):
        v = moved[:, :, at : at + h, at : at + w]
        for v in (v, v[..., ::-1]) if o.flips else (v,):
            out = out + share * test(v)
    took = time.time() - start
    # A Mac counts bytes, and not all that its GPU has.
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak /= 1024**2 if sys.platform == "darwin" else 1024
    print(f"{data} {library} {given}: accuracy {100 * np.mean(out.argmax(1) == ty):.2f} | "
          f"train {t:.1f}s cpu {c:.1f}s | test {took:.2f}s | {peak:.0f} MB")


if __name__ == "__main__":
    main()
