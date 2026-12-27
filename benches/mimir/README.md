# ferrostat against mimir

Trains the same models with both libraries on the same tables: 1,000,000
rows of 20 columns, made by `examples/against_mimir.rs`. The error printed
is the mean squared distance from the values (or the probabilities) the
tables were made from, over 100,000 rows not trained on, so noise in the
targets doesn't count and lower is better.

With clones of ferrostat and mimir side by side:

```sh
cd ferrostat
cargo run --release --example against_mimir -- make /tmp/tables
cargo run --release --example against_mimir -- run /tmp/tables
(cd benches/mimir && go run . /tmp/tables)
```

Each line is the library, the table, the model, the fastest of three fits in
seconds, and the error. `make DIR ROWS SEED` makes other tables;
`run DIR REPEATS SPLIT_ROWS` sets how many rows choose a tree's splits.

`modal_app.py` runs both on [Modal](https://modal.com):
`modal run benches/mimir/modal_app.py`.

## Other libraries

`libraries.py` trains the same tables with XGBoost, LightGBM, YDF
(TensorFlow's decision forests), PyTorch and TensorFlow; its head says how to
run it.

### Neural networks

Three draws of the tables (`make DIR 1000000 SEED`) on a 4-core Xeon with
AVX-512, all cores each: the fastest training, and the mean of the errors times
1000. mimir ran on the first draw only. ferrostat runs `MlpRegressor` and
`MlpClassifier` as they come (8 networks of three layers of 64, averaged). The
others train one network of three layers of 256 for ten passes with AdamW and a
one-cycle rate, and PyTorch also for five passes with Muon, the best recipe
found for it. That is a comparison of what each takes to reach an error, not of
the same arithmetic: PyTorch would gain from averaging small networks too.
ferrostat's settings were chosen on tables like these. TensorFlow does
badly on three_classes because its network fits the sine in one class by a line
and stays there, which is no slip in the benchmark. mimir's error there is as
large; the reason wasn't looked into. The weight decay for rare classes was
chosen last; on three more draws of rare_class that nothing was chosen on
(seeds 41 to 43) ferrostat's error is 0.0123 and TensorFlow's 0.0217.

| table | ferrostat | PyTorch | PyTorch, Muon | TensorFlow | mimir |
| :--- | ---: | ---: | ---: | ---: | ---: |
| friedman | 9 s, **1.03** | 29 s, 3.12 | 19 s, 1.58 | 32 s, 2.8 | 43 s, 3.11 |
| additive | 9 s, **0.648** | 26 s, 1.3 | 18 s, 0.828 | 32 s, 1.12 | 43 s, 1.3 |
| interaction | 9 s, **5.57** | 29 s, 8.31 | 18 s, 7.38 | 33 s, 8.82 | 42 s, 7.46 |
| steps | 10 s, **120** | 31 s, 132 | 19 s, 121 | 36 s, 123 | 42 s, 131 |
| heavy_noise | 9 s, **2.53** | 30 s, 4.63 | 18 s, 2.83 | 32 s, 3.6 | 42 s, 4.38 |
| counts | 9 s, **0.893** | 31 s, 1.31 | 19 s, 0.946 | 36 s, 1.01 | 42 s, 1.32 |
| two_classes | 10 s, **0.0849** | 30 s, 0.154 | 20 s, 0.0883 | 34 s, 0.125 | 45 s, 0.152 |
| rare_class | 10 s, **0.0141** | 28 s, 0.0243 | 20 s, 0.027 | 37 s, 0.017 | 46 s, 0.032 |
| three_classes | 10 s, **0.0931** | 28 s, 0.227 | 20 s, 0.134 | 36 s, 7.88 | 46 s, 7.68 |

### Boosted trees

100 trees of depth 6 at a rate of 0.1 and 256 bins for every library, on the
same three draws and cores: the fastest training of the three, and the mean of
the errors times 1000. YDF is TensorFlow's library for forests, and PyTorch has
none.

| table | ferrostat | ferrostat, `linear_leaves` | XGBoost | LightGBM | LightGBM, linear | mimir | YDF |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| friedman | 2.1 s, 57.6 | 3.0 s, **33.2** | 3.1 s, 70.9 | 3.5 s, 70.6 | 4.0 s, 77.9 | 4.4 s, 71.8 | 26.5 s, 73.4 |
| additive | 1.7 s, 8.19 | 3.2 s, **4.29** | 3.1 s, 9.88 | 2.8 s, 9.98 | 4.1 s, 5.35 | 4.4 s, 9.97 | 23.6 s, 9.99 |
| interaction | 2.1 s, 15.2 | 3.4 s, **7.45** | 3.2 s, 44 | 3.3 s, 38.8 | 4.7 s, 93.8 | 4.3 s, 35.7 | 24.1 s, 32.9 |
| steps | 1.5 s, 4.68 | 2.6 s, **4.62** | 2.9 s, 25 | 2.6 s, 22.8 | 3.7 s, 32.6 | 3.5 s, 19.3 | 24.7 s, 32.8 |
| heavy_noise | 1.9 s, 39.4 | 2.9 s, **31.3** | 3.3 s, 61.6 | 2.7 s, 58.5 | 3.8 s, 438 | 4.1 s, 57.2 | 26.3 s, 59.1 |
| counts | 1.2 s, 4.31 | 2.4 s, **1.52** | 3.2 s, 6.88 | 4.3 s, 16.6 | 4.5 s, 8.15 | 5.7 s, 17.8 | 26.4 s, 9.3 |
| two_classes | 1.1 s, 0.451 | 2.2 s, **0.276** | 3.3 s, 2.78 | 3.4 s, 2.24 | 4.9 s, 1.89 | 4.1 s, 1.93 | 25.7 s, 2.88 |
| rare_class | 1.2 s, 0.058 | 2.2 s, **0.041** | 3.0 s, 0.112 | 2.8 s, 0.128 | 4.1 s, 0.152 | 3.4 s, 0.12 | 23.0 s, 0.0993 |
| three_classes | 2.9 s, 0.493 | 6.5 s, **0.356** | 8.7 s, 1.46 | 8.7 s, 1.57 | 11.3 s, 1.04 | 6.0 s, 1.08 | 71.1 s, 1.08 |

ferrostat is the fastest on every table as it comes, and the most accurate on
every table with `linear_leaves`, which take longer: on four tables another
library trains up to 0.5 s faster than that. As it comes, it is less accurate
than LightGBM's linear trees on additive. The look at pairs of features, which
makes the difference on interaction and the tables of classes, was made with
tables like these; functions without such pairs gain less from it.

### Classic classifiers

`cargo run --release --example classify -- DIR`, `python classify.py DIR` and
`go run . classify DIR` run logistic regression, naive Bayes, random forests,
nearest neighbours and support vector machines.
Below are the seconds to train and to answer 10,000 rows, and the share of those
whose class is not the likeliest one, on a 4-core Xeon with 1,000,000 rows
unless said otherwise. mimir's linear SVM also fits probabilities.

| model, table | ferrostat | scikit-learn | PyTorch | mimir |
| :--- | ---: | ---: | ---: | ---: |
| logistic regression, two_classes | 0.15 s, 19.0% | 0.36 s, 19.0% | 0.21 s, 19.0% | 0.70 s, 19.0% |
| logistic regression, three_classes | 0.20 s, 26.3% | 0.92 s, 26.3% | 0.30 s, 26.3% | 1.26 s, 26.3% |
| naive Bayes, two_classes | 0.10 s, 17.6% | 0.31 s, 17.6% |  |  |
| naive Bayes, three_classes | 0.10 s, 26.1% | 0.29 s, 26.1% |  |  |
| random forest, 50 trees of depth 12, two_classes | 1.24 s, 7.2% | 68.15 s, 8.1% |  | 4.95 s, 8.2% |
| random forest, 50 trees of depth 12, three_classes | 1.43 s, 14.0% | 66.61 s, 15.4% |  | 4.43 s, 15.7% |
| linear SVM, two_classes | 0.28 s, 19.1% | 1.32 s, 19.1% |  | 19.48 s, 19.3% |
| linear SVM, three_classes | 0.93 s, 26.5% | 4.63 s, 26.5% |  | 20.38 s, 30.6% |
| kernel SVM, 20,000 rows, two_classes | 9.24 s, 9.7% | 18.09 s, 9.7% |  | 32.71 s, 9.6% |
| kernel SVM, 20,000 rows, three_classes | 8.85 s, 18.5% | 20.81 s, 18.5% |  | 36.87 s, 18.8% |
| 50 nearest neighbours, 100,000 rows, two_classes | 0.50 s, 16.1% | 0.83 s, 16.1% | 1.78 s, 16.1% | 8.06 s, 16.1% |
| 50 nearest neighbours, 100,000 rows, three_classes | 0.52 s, 23.2% | 0.77 s, 23.2% | 1.49 s, 23.2% | 5.76 s, 23.2% |

### Several processes

Four processes on the same machine, one core and a quarter of the rows each,
linked by TCP (`examples/group.rs` and `group.py`): the seconds from when all
have their rows to when the last has the model, and the error times 1000, on the
first draw. Between machines, links are slower than here. mimir trains on
several devices of one process only, so it isn't in the tables.

Boosted trees:

| table | ferrostat | ferrostat, `linear_leaves` | XGBoost | LightGBM | LightGBM, linear |
| :--- | ---: | ---: | ---: | ---: | ---: |
| friedman | 3.1 s, 52.8 | 3.9 s, **33.5** | 5.0 s, 68.8 | 4.0 s, 69.6 | 4.5 s, 53.8 |
| additive | 2.4 s, 8.26 | 4.5 s, **4.48** | 5.1 s, 9.65 | 3.3 s, 9.69 | 3.9 s, 10 |
| interaction | 2.7 s, 16.2 | 4.9 s, **7.59** | 5.1 s, 39 | 3.2 s, 29 | 5.1 s, 61.9 |
| steps | 2.8 s, **3.41** | 3.5 s, 3.62 | 5.3 s, 16.7 | 2.9 s, 28.4 | 3.6 s, 54.8 |
| heavy_noise | 3.1 s, 33.1 | 3.4 s, **32.9** | 5.2 s, 67.3 | 3.4 s, 57.1 | 4.5 s, 236 |
| counts | 2.8 s, 4.4 | 4.0 s, **1.6** | 6.3 s, 6.84 | 4.0 s, 17.3 | 4.9 s, 16.2 |
| two_classes | 2.5 s, 0.448 | 3.3 s, **0.298** | 6.2 s, 1.83 | 3.7 s, 2.23 | 6.0 s, 3.23 |
| rare_class | 1.9 s, 0.073 | 2.4 s, **0.043** | 4.9 s, 0.113 | 3.0 s, 0.109 | 5.9 s, 0.146 |
| three_classes | 4.2 s, 0.483 | 6.7 s, **0.356** | 15.3 s, 1.44 | 9.5 s, 1.44 | 15.2 s, 1.84 |

LightGBM trains faster than `linear_leaves` on four of these tables, and none
faster than ferrostat as it comes.

Networks:

| table | ferrostat | PyTorch | PyTorch, Muon | TensorFlow |
| :--- | ---: | ---: | ---: | ---: |
| friedman | 10.6 s, **0.978** | 53.8 s, 3.3 | 31.8 s, 1.57 | 65.3 s, 2.85 |
| additive | 13.2 s, **0.566** | 48.0 s, 1.24 | 36.2 s, 0.805 | 64.0 s, 1.05 |
| interaction | 9.4 s, **5.33** | 45.0 s, 7.89 | 39.8 s, 7.18 | 65.3 s, 8.57 |
| steps | 10.5 s, **121** | 48.4 s, 127 | 36.7 s, 123 | 69.2 s, 125 |
| heavy_noise | 12.1 s, **2.12** | 51.5 s, 4.01 | 34.8 s, 2.44 | 67.7 s, 3.23 |
| counts | 12.2 s, **0.952** | 50.5 s, 1.46 | 36.8 s, 1.01 | 68.8 s, 1.06 |
| two_classes | 12.3 s, **0.074** | 48.1 s, 0.163 | 38.2 s, 0.079 | 68.4 s, 0.122 |
| rare_class | 13.8 s, **0.014** | 52.4 s, 0.029 | 39.9 s, 0.03 | 62.7 s, 0.019 |
| three_classes | 9.8 s, **0.091** | 51.0 s, 0.204 | 41.1 s, 0.138 | 64.6 s, 7.84 |

PyTorch (DistributedDataParallel over gloo) and TensorFlow
(MultiWorkerMirroredStrategy) add up gradients after every batch of 2,048 rows,
512 from each process; with larger batches they would wait less and need other
settings. ferrostat sends whole networks from process to process instead, now
and then. On one core each, all processes together do the work that one process
does with four threads, so these tables show what the link costs, not a speed-up.
