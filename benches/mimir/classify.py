"""Classic classifiers in scikit-learn and PyTorch, on the tables of
examples/against_mimir.rs. The columns are those of examples/classify.rs.

    pip install numpy scikit-learn torch
    python classify.py DIR [MODEL ...]
"""

import sys
import time

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC, LinearSVC

TEST = 10_000


class TorchLogistic:
    """Softmax regression by L-BFGS over all rows, for scikit-learn's penalty."""

    def fit(self, x, y):
        x, y = torch.from_numpy(x), torch.from_numpy(y)
        self.w = torch.zeros(x.shape[1], int(y.max()) + 1, requires_grad=True)
        self.b = torch.zeros(self.w.shape[1], requires_grad=True)
        opt = torch.optim.LBFGS([self.w, self.b], max_iter=100, line_search_fn="strong_wolfe")

        def loss():
            opt.zero_grad()
            v = torch.nn.functional.cross_entropy(x @ self.w + self.b, y) + self.w.square().sum() / (2 * len(x))
            v.backward()
            return v

        opt.step(loss)
        return self

    def predict_proba(self, x):
        with torch.no_grad():
            return (torch.from_numpy(x) @ self.w + self.b).softmax(1).numpy()


class TorchNeighbors:
    """All distances, by matrix products."""

    def fit(self, x, y):
        self.x, self.y = torch.from_numpy(x), torch.from_numpy(y)
        self.k = int(y.max()) + 1
        return self

    def predict_proba(self, x):
        out = []
        for q in torch.from_numpy(x).split(1000):
            near = torch.cdist(q, self.x).topk(50, largest=False).indices
            out.append(torch.nn.functional.one_hot(self.y[near], self.k).float().mean(1))
        return torch.cat(out).numpy()


MODELS = [
    ("sklearn", "logistic", None, lambda: LogisticRegression()),
    ("pytorch", "logistic", None, TorchLogistic),
    ("sklearn", "naive_bayes", None, GaussianNB),
    ("sklearn", "random_forest", None, lambda: RandomForestClassifier(50, max_depth=12, n_jobs=-1, random_state=1)),
    ("sklearn", "neighbors", 100_000, lambda: KNeighborsClassifier(50, n_jobs=-1)),
    ("pytorch", "neighbors", 100_000, TorchNeighbors),
    ("sklearn", "linear_svm", None, lambda: LinearSVC(random_state=1)),
    ("sklearn", "svm", 20_000, lambda: SVC(cache_size=1000)),
]


def main():
    for table in ("two_classes", "three_classes"):
        path = f"{sys.argv[1]}/{table}.bin"
        n, test, d, k = (int(v) for v in np.fromfile(path, np.uint32, 4))
        v = np.fromfile(path, np.float32, offset=16)
        x = v[: (n + test) * d].reshape(-1, d)
        y = v[(n + test) * d :][:n].astype(np.int64)
        truth = v[(n + test) * (d + 1) :].reshape(-1, k)[:TEST].astype(np.float64)
        for library, model, rows, make in MODELS:
            if sys.argv[2:] and model not in sys.argv[2:]:
                continue
            rows = min(rows or n, n)
            best = float("inf")
            for _ in range(1 if model == "random_forest" else 3):
                start = time.perf_counter()
                m = make().fit(x[:rows], y[:rows])
                best = min(best, time.perf_counter() - start)
            start = time.perf_counter()
            error = "-"
            if hasattr(m, "predict_proba"):
                p = m.predict_proba(x[n : n + TEST])
                labels = p.argmax(1)
                error = f"{np.mean((p - truth) ** 2):.6f}"
            else:
                labels = m.predict(x[n : n + TEST])
            secs = time.perf_counter() - start
            wrong = 100 * np.mean(labels != truth.argmax(1))
            print(f"{library}\t{table}\t{model}\t{rows}\t{best:.3f}\t{secs:.3f}\t{error}\t{wrong:.2f}", flush=True)


if __name__ == "__main__":
    main()
