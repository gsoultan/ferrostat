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

One run on a 4-core Xeon with AVX-512, all cores each: training time, and the
error times 1000. ferrostat runs `MlpRegressor` and `MlpClassifier` as they
come (8 networks of three layers of 64, averaged). The others train one network
of three layers of 256 for ten passes with AdamW and a one-cycle rate, and
PyTorch also for five passes with Muon, the best recipe found for it. That is a
comparison of what each takes to reach an error, not of the same arithmetic:
PyTorch would gain from averaging small networks too.

| table | ferrostat | PyTorch | PyTorch, Muon | TensorFlow | mimir |
| :--- | ---: | ---: | ---: | ---: | ---: |
| friedman | 10 s, **1.07** | 31 s, 3.21 | 28 s, 1.53 | 38 s, 2.82 | 43 s, 3.11 |
| additive | 9 s, **0.597** | 30 s, 1.2 | 21 s, 0.834 | 38 s, 1.09 | 43 s, 1.3 |
| interaction | 9 s, **5.14** | 29 s, 8.52 | 21 s, 7.36 | 38 s, 8.79 | 42 s, 7.46 |
| steps | 9 s, **121** | 31 s, 135 | 20 s, 123 | 37 s, 123 | 42 s, 131 |
| heavy_noise | 9 s, **2.41** | 31 s, 4.24 | 18 s, 2.66 | 38 s, 3.3 | 42 s, 4.38 |
| counts | 9 s, **0.959** | 31 s, 1.36 | 20 s, 1 | 39 s, 1.09 | 42 s, 1.32 |
| two_classes | 10 s, 0.082 | 31 s, 0.158 | 21 s, **0.079** | 37 s, 0.123 | 45 s, 0.152 |
| rare_class | 9 s, 0.019 | 28 s, 0.026 | 20 s, 0.029 | 37 s, **0.018** | 46 s, 0.032 |
| three_classes | 9 s, **0.104** | 28 s, 0.199 | 20 s, 0.137 | 36 s, 7.84 | 46 s, 7.68 |

The settings were chosen on this draw of the tables. On another
(`make DIR 1000000 SEED`) ferrostat's errors are alike, but for three_classes,
which is 0.6.
