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
ferrostat's settings were chosen on tables like these.

| table | ferrostat | PyTorch | PyTorch, Muon | TensorFlow | mimir |
| :--- | ---: | ---: | ---: | ---: | ---: |
| friedman | 9 s, **1.03** | 29 s, 3.12 | 19 s, 1.58 | 32 s, 2.8 | 43 s, 3.11 |
| additive | 9 s, **0.648** | 26 s, 1.3 | 18 s, 0.828 | 32 s, 1.12 | 43 s, 1.3 |
| interaction | 9 s, **5.57** | 29 s, 8.31 | 18 s, 7.38 | 33 s, 8.82 | 42 s, 7.46 |
| steps | 10 s, **120** | 31 s, 132 | 19 s, 121 | 36 s, 123 | 42 s, 131 |
| heavy_noise | 9 s, **2.53** | 30 s, 4.63 | 18 s, 2.83 | 32 s, 3.6 | 42 s, 4.38 |
| counts | 9 s, **0.893** | 31 s, 1.31 | 19 s, 0.946 | 36 s, 1.01 | 42 s, 1.32 |
| two_classes | 10 s, **0.0847** | 30 s, 0.154 | 20 s, 0.0883 | 34 s, 0.125 | 45 s, 0.152 |
| rare_class | 10 s, 0.0197 | 28 s, 0.0243 | 20 s, 0.027 | 37 s, **0.017** | 46 s, 0.032 |
| three_classes | 10 s, **0.0943** | 28 s, 0.227 | 20 s, 0.134 | 36 s, 7.88 | 46 s, 7.68 |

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
