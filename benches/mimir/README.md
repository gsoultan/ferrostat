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
`MlpClassifier` as they come: 12 networks of four layers of 32, averaged but for
those that got stuck, half of which take each column along a line of pieces, to
find steps and bends as trees do. The others train one network of three layers of 256
for ten passes with AdamW and a one-cycle rate, and PyTorch also for five
passes with Muon, the best recipe found for it. That is a comparison of what
each takes to reach an error, not of the same arithmetic: PyTorch would gain
from averaging small networks too. ferrostat's settings were chosen on tables
like these. TensorFlow does badly on three_classes because its network fits the
sine in one class by a line and stays there, which is no slip in the benchmark.
ferrostat's networks get stuck there too, and those that did are left out.

| table | ferrostat | PyTorch | PyTorch, Muon | TensorFlow | mimir |
| :--- | ---: | ---: | ---: | ---: | ---: |
| friedman | 6.3 s, **1.05** | 29 s, 3.12 | 19 s, 1.58 | 32 s, 2.8 | 45.1 s, 3.11 |
| additive | 6.2 s, **0.551** | 26 s, 1.3 | 18 s, 0.828 | 32 s, 1.12 | 47.7 s, 1.32 |
| interaction | 6.2 s, **4.48** | 29 s, 8.31 | 18 s, 7.38 | 33 s, 8.82 | 49.3 s, 8.89 |
| steps | 6.2 s, **48.8** | 31 s, 132 | 19 s, 121 | 36 s, 123 | 49.7 s, 129 |
| heavy_noise | 6.3 s, **2.24** | 30 s, 4.63 | 18 s, 2.83 | 32 s, 3.6 | 50.3 s, 4.39 |
| counts | 6.4 s, **0.931** | 31 s, 1.31 | 19 s, 0.946 | 36 s, 1.01 | 63.4 s, 1.4 |
| two_classes | 6.8 s, **0.0683** | 30 s, 0.154 | 20 s, 0.0883 | 34 s, 0.125 | 58.8 s, 0.142 |
| rare_class | 6.7 s, **0.014** | 28 s, 0.0243 | 20 s, 0.027 | 37 s, 0.017 | 65.5 s, 0.0385 |
| three_classes | 6.9 s, **0.0793** | 28 s, 0.227 | 20 s, 0.134 | 36 s, 7.88 | 57.3 s, 0.171 |

On the GPU of a MacBook Pro with an M5 Pro (`examples/networks.rs` with
`device=metal`, `DEVICE=mps` for PyTorch 2.16), one draw of the same tables: the
fastest training of three for ferrostat on the GPU, of two on the processor and one
for PyTorch, and the error times 1000.

| table | ferrostat | ferrostat, processor | PyTorch | PyTorch, Muon |
| :--- | ---: | ---: | ---: | ---: |
| friedman | **1.9 s**, **1.06** | 3.7 s, 1.1 | 2.8 s, 3.17 | 2.8 s, 1.42 |
| additive | **1.9 s**, **0.472** | 3.7 s, 0.542 | 2.8 s, 1.36 | 2.8 s, 0.842 |
| interaction | **1.9 s**, 4.81 | 3.7 s, **4.71** | 2.8 s, 8.71 | 2.8 s, 7.93 |
| steps | **1.9 s**, **49.9** | 3.7 s, **49.9** | 2.8 s, 127 | 2.8 s, 123 |
| heavy_noise | **1.9 s**, 3.38 | 3.7 s, 3.58 | 2.8 s, 5.08 | 2.8 s, **2.9** |
| counts | **1.9 s**, **0.634** | 3.7 s, **0.634** | 2.8 s, 1.2 | 2.8 s, 0.865 |
| two_classes | **1.9 s**, 0.069 | 3.9 s, **0.067** | 2.8 s, 0.149 | 2.8 s, 0.09 |
| rare_class | **1.9 s**, **0.01** | 3.9 s, **0.01** | 2.8 s, 0.028 | 2.8 s, 0.03 |
| three_classes | **2 s**, 0.082 | 4 s, **0.08** | 2.9 s, 0.241 | 2.9 s, 0.138 |

So training is 1.5 times as fast as PyTorch's, and takes 0.7 GB where PyTorch takes
1.7. On the processor PyTorch takes 11.4 to 12.4 s. The first fit of a program takes
longer, for the GPU's kernels are compiled then: up to 0.4 s for ferrostat, and 0.8
to 1.5 s for PyTorch, which the table leaves out. Wider networks gain more from a
GPU: on friedman, networks of three layers of 256 (`hidden=256,256,256 batch=2048
epochs=5`) take 2.8 s in place of 8.6 for one and 7 s in place of 49 for four, and
one of three layers of 1,024 takes 17.5 s in place of 105.

### Boosted trees

100 trees of depth 6 at a rate of 0.1 and 256 bins for every library, on the
same three draws and cores: the fastest training of the three, and the mean of
the errors times 1000. YDF is TensorFlow's library for forests, and PyTorch has
none.

| table | ferrostat | ferrostat, no lines | XGBoost | LightGBM | LightGBM, linear | mimir | YDF |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| friedman | 2.4 s, **22.9** | 2.3 s, 57.6 | 3.1 s, 70.9 | 3.5 s, 70.6 | 4.0 s, 77.9 | 4.4 s, 71.8 | 26.5 s, 73.4 |
| additive | 1.9 s, **1.46** | 1.9 s, 8.19 | 3.1 s, 9.88 | 2.8 s, 9.98 | 4.1 s, 5.35 | 4.4 s, 9.97 | 23.6 s, 9.99 |
| interaction | 2.5 s, **3.72** | 2.3 s, 15.2 | 3.2 s, 44 | 3.3 s, 38.8 | 4.7 s, 93.8 | 4.3 s, 35.7 | 24.1 s, 32.9 |
| steps | 2.1 s, **4.25** | 1.8 s, 4.68 | 2.9 s, 25 | 2.6 s, 22.8 | 3.7 s, 32.6 | 3.5 s, 19.3 | 24.7 s, 32.8 |
| heavy_noise | 2.2 s, **12.8** | 2.0 s, 39.4 | 3.3 s, 61.6 | 2.7 s, 58.5 | 3.8 s, 438 | 4.1 s, 57.2 | 26.3 s, 59.1 |
| counts | 2.1 s, **1.06** | 1.3 s, 4.31 | 3.2 s, 6.88 | 4.3 s, 16.6 | 4.5 s, 8.15 | 5.7 s, 17.8 | 26.4 s, 9.3 |
| two_classes | 2.2 s, **0.214** | 1.2 s, 0.451 | 3.3 s, 2.78 | 3.4 s, 2.24 | 4.9 s, 1.89 | 4.1 s, 1.93 | 25.7 s, 2.88 |
| rare_class | 1.9 s, **0.0443** | 1.3 s, 0.0581 | 3.0 s, 0.112 | 2.8 s, 0.128 | 4.1 s, 0.152 | 3.4 s, 0.12 | 23.0 s, 0.0993 |
| three_classes | 6.1 s, **0.264** | 3.2 s, 0.494 | 8.7 s, 1.46 | 8.7 s, 1.57 | 11.3 s, 1.04 | 6.0 s, 1.08 | 71.1 s, 1.08 |

As it comes, ferrostat gives lines to the leaves of all trees for tables of more
than 50,000 rows, and `linear_leaves(false)` gives them to none. It errs less than
all other libraries on every table, and is the fastest on all but three_classes,
where mimir takes as long. The look at pairs of features and the lines were made with
tables like these, which are smooth but for steps; targets of other kinds gain
less.

ferrostat's columns, here and below, were measured later than most of the
others', on a machine of the same kind and the same tables.

### Real tables

`real.py` downloads the 59 tables of OpenML's tabular benchmark (Grinsztajn et
al., 2022), trains every library on them and compares the errors; its head says
how. Each library learns up to 2,000 trees of depth 6 at a rate of 0.1 and stops
when 50 more don't help; all else is as it comes. Below are the errors against
CatBoost's (the geometric mean of the ratios, of root mean squared errors for
amounts and of the log loss for classes), the tables on which each library is
the best, and the seconds for all fits and their answers on a 4-core Xeon with
nothing else running.

| | ferrostat | CatBoost | XGBoost | LightGBM |
| :--- | ---: | ---: | ---: | ---: |
| amounts, 36 tables | **0.973** | 1 | 1.023 | 1.018 |
| classes, 23 tables | **0.968** | 1 | 1.003 | 0.988 |
| best on | **32** | 16 | 2 | 9 |
| seconds | 99 | 634 | 41 | **37** |
| processor seconds | 305 | 1284 | 160 | **143** |

XGBoost's log loss is not a number on one table of classes, which its mean leaves
out. ferrostat errs less than CatBoost on 38 tables, than XGBoost on 52 and than
LightGBM on 45, so it's the best guess but not the best everywhere. It takes
longer than XGBoost and LightGBM here, for the small models with which it chooses
its kind of trees, and its lines. The numbers that this choice goes by were set
on these tables: expect a little less on others.

`real.py forest` and `real_tables ... model=forest` grow 100 trees as each library
does by default. Below, the errors are against scikit-learn's.

| random forests | ferrostat | scikit-learn |
| :--- | ---: | ---: |
| amounts, 36 tables | **0.988** | 1 |
| classes, 23 tables | **0.915** | 1 |
| best on | **52** | 7 |
| seconds | **67** | 228 |
| processor seconds | **251** | 876 |

On one table of amounts, 44056, ferrostat's forest errs a third more. What a
forest chooses for itself was set on every other table.

`real.py pytorch pytorch_ranks` trains one network of three layers of 256 with
PyTorch for 30 passes, with a one-cycle rate, and keeps the pass that is best on rows
held back, once with inputs scaled to a variance of 1 and once with their ranks made
normal; `real_tables ... model=networks` trains ferrostat's as they come. Below, the
errors are against ferrostat's.

| networks | ferrostat | PyTorch | PyTorch, ranks |
| :--- | ---: | ---: | ---: |
| amounts, 36 tables | **1** | 1.126 | 1.158 |
| classes, 23 tables | **1** | 1.107 | 1.166 |
| best on | **56** | 2 | 1 |
| seconds | **63** | 396 | 415 |
| processor seconds | **236** | 1569 | 1578 |

On one thread PyTorch takes longer still. The settings of ferrostat's networks were
chosen on every other table; on the 29 left out PyTorch errs 8% more for amounts and
11% for classes.

### Pictures

`pictures.py` trains one network, that of airbench94 (Jordan, 2024), with PyTorch
or TensorFlow, and `examples/pictures.rs` with ferrostat (`ConvClassifier`): the
same layers, steps, passes, batches, rates and changes to the pictures, 8 passes
in batches of 1,024. The small network has blocks of 32, 64 and 128 channels, the
large one, which is the default, of 64, 256 and 256. All three multiply numbers
of 16 bits on the processor's matrix units (AMX), which is the fastest for each.
`torch.compile` was no faster here.

Below are the share of the 10,000 pictures held back that a network gets right,
the seconds and processor seconds to train it, the seconds to answer for those
pictures, and the peak memory of the process with the pictures, on a 4-core Xeon
with nothing else running. ferrostat's numbers are the mean of three seeds, as
are PyTorch's for the small network; the others are of one.

| pictures, network | ferrostat | PyTorch | TensorFlow |
| :--- | ---: | ---: | ---: |
| CIFAR-10, large | **94.33%**, 163 s, 636, 14.9 s, 713 MB | 93.91%, 315 s, 1177, 12.0 s, 1704 MB | 93.93%, 330 s, 1233, 20.0 s, 2125 MB |
| CIFAR-10, small | **91.15%**, 45 s, 173, 4.0 s, 452 MB | 90.89%, 95 s, 360, 5.0 s, 1380 MB | 90.75%, 128 s, 453, 9.3 s, 1631 MB |
| Fashion-MNIST, small | 94.18%, 32 s, 126, 2.2 s, 185 MB | 94.10%, 140 s, 552, 8.3 s, 818 MB | 94.07%, 94 s, 328, 4.9 s, 1069 MB |
| MNIST, small | 99.71%, 33 s, 127, 1.1 s, 185 MB | 99.73%, 144 s, 565, 4.4 s, 818 MB | 99.78%, 92 s, 325, 2.6 s, 1069 MB |

From one seed to the next the small networks differ by 0.1 to 0.4 points, so
those for Fashion-MNIST and MNIST are as good as each other. ferrostat's edge on
CIFAR-10 may come from normalizing 64 pictures at a time, where the others
normalize a whole batch. It answers slower than PyTorch with the large network,
since its answers keep almost the precision of `f32`s: the same model file gives
them on any processor. With `f32`s PyTorch takes 39 s to answer. Without matrix units ferrostat takes 462 s for the large
network on this machine and 103 s for the small one.

And on a MacBook Pro with an M5 Pro, on its processor: the share right, the seconds
to train and the peak memory. The threads are those that each chooses, but for
CIFAR-10, where ferrostat and PyTorch have the number that is fastest for them: 8 for
ferrostat's large network, which gains nothing from more, and as many as there are
cores for the rest.

| pictures, network | ferrostat | PyTorch | TensorFlow |
| :--- | ---: | ---: | ---: |
| CIFAR-10, large | **94.24%**, 209 s, 2.0 GB | 93.92%, 252 s, 5.1 GB | 94.00%, 391 s, 4.0 GB |
| CIFAR-10, small | **91.19%**, 42 s, 1.0 GB | 90.81%, 68 s, 3.6 GB | 90.97%, 89 s, 3.3 GB |
| Fashion-MNIST, small | 94.26%, 51 s, 0.7 GB | 94.10%, 111 s, 1.5 GB | 93.97%, 62 s, 1.9 GB |
| MNIST, small | 99.69%, 43 s, 0.7 GB | 99.73%, 112 s, 1.5 GB | 99.68%, 60 s, 1.9 GB |

On the GPU of the same machine (`device=metal`, and `device=mps` for PyTorch,
which then moves the pictures about there too and computes with `bfloat16`, its
fastest): the share right, the seconds to train, the seconds to answer for 10,000
pictures and the peak memory. Means over three seeds, five for ferrostat's large
network, on battery.

| pictures, network | ferrostat | PyTorch |
| :--- | ---: | ---: |
| CIFAR-10, large | **94.26%**, 13.8 s, 0.76 s, 1.1 GB | 93.97%, 34.6 s, 1.25 s, 4.5 GB |
| CIFAR-10, small | **91.26%**, 5.9 s, 0.31 s, 0.8 GB | 90.92%, 10.1 s, 0.49 s, 4.4 GB |
| Fashion-MNIST, small | **94.30%**, 5.2 s, 0.21 s, 0.4 GB | 94.17%, 8.4 s, 0.28 s, 2.2 GB |
| MNIST, small | 99.72%, 5.2 s, 0.11 s, 0.4 GB | **99.75%**, 8.4 s, 0.14 s, 2.2 GB |

So training is 1.6 to 2.5 times as fast as PyTorch's and answering 1.3 to 1.6
times, in a fifth to a quarter of the memory. On MNIST PyTorch is right about
three more pictures of 10,000, which seeds differ by.

### On an NVIDIA GPU

`gpu_app.py` trains on an L4 of [Modal](https://modal.com), next to four cores of a
processor: the same boosted trees and networks as above, on one draw of the tables of
1,000,000 rows, each library on the GPU. Below are the fastest training of five, from
the table in the processor's memory to the model there, and the error times 1000. A
program's first fit takes longer and is left out: ferrostat compiles its kernels then,
in about 2 s. The libraries are XGBoost 3.5, CatBoost 1.2.10, PyTorch 2.16 and
TensorFlow 2.22.

Boosted trees:

| table | ferrostat | XGBoost | CatBoost |
| :--- | ---: | ---: | ---: |
| friedman | **0.16 s**, **20.3** | 1.59 s, 70.8 | 1.27 s, 56.6 |
| additive | **0.18 s**, **1.35** | 1.59 s, 10.1 | 1.23 s, 8.33 |
| interaction | **0.19 s**, **3.34** | 1.57 s, 49.7 | 1.23 s, 205 |
| steps | **0.18 s**, **4.12** | 1.60 s, 23.5 | 1.22 s, 27.6 |
| heavy_noise | **0.18 s**, **9.9** | 1.65 s, 65.2 | 1.22 s, 52.1 |
| counts | **0.17 s**, **0.865** | 1.62 s, 9.19 | 1.26 s, 5.65 |
| two_classes | **0.16 s**, **0.209** | 1.63 s, 1.94 | 1.26 s, 0.508 |
| rare_class | **0.16 s**, 0.039 | 1.58 s, 0.107 | 1.30 s, **0.037** |
| three_classes | **0.31 s**, **0.236** | 2.10 s, 1.29 | 1.50 s, 1.29 |

Networks:

| table | ferrostat | PyTorch | PyTorch, Muon | TensorFlow |
| :--- | ---: | ---: | ---: | ---: |
| friedman | **0.20 s**, **0.978** | 7.88 s, 3.06 | 8.41 s, 1.41 | 5.13 s, 2.8 |
| additive | **0.19 s**, **0.53** | 7.84 s, 1.37 | 8.38 s, 0.848 | 4.92 s, 1.2 |
| interaction | **0.20 s**, **4.5** | 7.84 s, 8.4 | 8.33 s, 7.49 | 5.14 s, 8.16 |
| steps | **0.20 s**, **50.3** | 7.90 s, 134 | 8.28 s, 122 | 5.42 s, 125 |
| heavy_noise | **0.20 s**, 2.91 | 7.85 s, 4.48 | 8.19 s, **2.72** | 5.30 s, 3.36 |
| counts | **0.21 s**, 1.04 | 8.34 s, 1.42 | 8.48 s, **0.952** | 5.22 s, 0.971 |
| two_classes | **0.21 s**, **0.057** | 8.37 s, 0.16 | 8.56 s, 0.087 | 5.23 s, 0.129 |
| rare_class | **0.21 s**, 0.018 | 8.28 s, 0.027 | 8.60 s, 0.027 | 5.11 s, **0.017** |
| three_classes | **0.21 s**, **0.068** | 8.49 s, 0.158 | 8.10 s, 0.118 | 10.89 s, 7.91 |

ferrostat's trees train 5 to 10 times as fast as the others', and its networks 24 to 50
times. CatBoost errs a little less on rare_class, and so do Muon and TensorFlow with
networks where they are bold.

Over the nine tables, a training takes this much (`watch.py`; the joules of fits this
short are rough, and CatBoost keeps most of the GPU's memory for itself unless told
otherwise):

| | ferrostat, trees | XGBoost | CatBoost | ferrostat, networks | PyTorch | PyTorch, Muon | TensorFlow |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| processor seconds | 0.8 to 1.3 | 4.8 to 5.4 | 4.5 to 5.7 | 0.3 to 0.6 | 7.1 to 7.6 | 7.6 to 8.2 | 7.4 to 23.4 |
| the GPU's joules | 2 to 9 | 13 to 39 | 24 to 40 | 6 to 9 | 88 to 99 | 108 to 116 | 80 to 133 |
| MiB of the GPU's memory | 271 to 327 | 387 to 429 | 21,491 | 320 | 397 to 595 | 403 to 601 | 717 to 2,255 |

Networks for pictures, as under [Pictures](#pictures): the share of CIFAR-10's pictures
held back that they get right, the seconds to train, the processor seconds, the seconds
to answer for 10,000 pictures, and the GPU's memory. ferrostat's are the means over 12
seeds and PyTorch's over 3, with numbers of 16 bits, its fastest.

| pictures, network | ferrostat | PyTorch |
| :--- | ---: | ---: |
| CIFAR-10, large | **94.18%**, 5.6 s, 0.8, 0.41 s, 1.2 GB | 94.04%, 15.2 s, 15, 1.08 s, 6.1 GB |
| CIFAR-10, small | **91.20%**, 1.5 s, 0.8, 0.16 s, 1.2 GB | 90.92%, 8.5 s, 8.3, 0.72 s, 6.1 GB |

With 11 passes in place of 8, ferrostat's large network gets 94.51% right, in 7.6 s.

### Classic classifiers

`cargo run --release --example classify -- DIR`, `python classify.py DIR` and
`go run . classify DIR` run logistic regression, naive Bayes, random forests,
nearest neighbours and support vector machines.
Below are the seconds to train and to answer 10,000 rows, and the share of those
whose class is not the likeliest one, on a 4-core Xeon with 1,000,000 rows
unless said otherwise. mimir's linear SVM also fits probabilities.

| model, table | ferrostat | scikit-learn | PyTorch | mimir |
| :--- | ---: | ---: | ---: | ---: |
| logistic regression, two_classes | 0.14 s, 19.0% | 0.36 s, 19.0% | 0.21 s, 19.0% | 0.70 s, 19.0% |
| logistic regression, three_classes | 0.17 s, 26.3% | 0.92 s, 26.3% | 0.30 s, 26.3% | 1.26 s, 26.3% |
| naive Bayes, two_classes | 0.11 s, 17.6% | 0.31 s, 17.6% |  |  |
| naive Bayes, three_classes | 0.08 s, 26.1% | 0.29 s, 26.1% |  |  |
| random forest, 50 trees of depth 12, two_classes | 3.26 s, 5.2% | 68.15 s, 8.1% |  | 4.95 s, 8.2% |
| random forest, 50 trees of depth 12, three_classes | 4.77 s, 10.8% | 66.61 s, 15.4% |  | 4.43 s, 15.7% |
| linear SVM, two_classes | 0.21 s, 19.1% | 1.32 s, 19.1% |  | 19.48 s, 19.3% |
| linear SVM, three_classes | 0.80 s, 26.5% | 4.63 s, 26.5% |  | 20.38 s, 30.6% |
| kernel SVM, 20,000 rows, two_classes | 3.64 s, 9.6% | 18.09 s, 9.7% |  | 32.71 s, 9.6% |
| kernel SVM, 20,000 rows, three_classes | 4.09 s, 18.5% | 20.81 s, 18.5% |  | 36.87 s, 18.8% |
| 50 nearest neighbours, 100,000 rows, two_classes | 0.36 s, 16.1% | 0.83 s, 16.1% | 1.78 s, 16.1% | 8.06 s, 16.1% |
| 50 nearest neighbours, 100,000 rows, three_classes | 0.39 s, 23.2% | 0.77 s, 23.2% | 1.49 s, 23.2% | 5.76 s, 23.2% |

### What a fit costs

Processor seconds to train, MiB of memory above the table, and processor
seconds to answer 100,000 rows, on the first draw (`examples/cost.rs`,
`cost.py`, `cost.go`; the least of three runs for ferrostat, one run for the
others).

| networks | ferrostat | PyTorch | PyTorch, Muon | TensorFlow | mimir |
| :--- | ---: | ---: | ---: | ---: | ---: |
| friedman | 24.4, 118, 0.17 | 98.3, 198, 0.56 | 80.7, 209, 0.60 | 98.7, 307, 0.45 | 168.8, 228, 0.41 |
| additive | 24.4, 119, 0.13 | 101.7, 206, 0.54 | 73.5, 211, 0.55 | 101.8, 305, 0.48 | 178.4, 228, 0.41 |
| interaction | 24.3, 118, 0.07 | 123.3, 199, 0.54 | 74.7, 212, 0.65 | 104.0, 304, 0.47 | 184.5, 229, 0.47 |
| steps | 24.5, 118, 0.08 | 135.5, 204, 0.55 | 77.7, 211, 0.56 | 101.4, 302, 0.47 | 185.0, 227, 0.42 |
| heavy_noise | 24.1, 118, 0.17 | 128.5, 204, 0.56 | 89.5, 211, 0.63 | 103.2, 301, 0.45 | 187.6, 230, 0.47 |
| counts | 24.2, 118, 0.15 | 129.2, 196, 0.78 | 102.9, 211, 0.77 | 111.2, 297, 0.55 | 233.8, 222, 0.60 |
| two_classes | 26.4, 115, 0.18 | 155.3, 202, 0.76 | 98.1, 211, 0.66 | 114.4, 304, 0.51 | 218.5, 233, 0.66 |
| rare_class | 26.4, 115, 0.14 | 160.2, 202, 0.58 | 109.8, 209, 0.64 | 125.5, 300, 0.57 | 241.9, 235, 0.67 |
| three_classes | 26.9, 115, 0.22 | 138.1, 202, 0.73 | 102.5, 213, 0.61 | 116.5, 299, 0.54 | 209.9, 236, 0.46 |

| boosted trees | ferrostat | ferrostat, no lines | XGBoost | LightGBM | LightGBM, linear | mimir | YDF |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| friedman | 7.9, 132, 0.20 | 8.1, 121, 0.09 | 12.4, 107, 0.18 | 13.2, 90, 0.66 | 19.6, 185, 0.77 | 13.0, 80, 0.15 | 50.0, 76, 0.20 |
| additive | 6.8, 133, 0.18 | 6.8, 121, 0.09 | 11.4, 107, 0.14 | 11.0, 90, 0.64 | 16.0, 166, 0.74 | 12.1, 81, 0.14 | 44.2, 77, 0.19 |
| interaction | 8.5, 133, 0.20 | 8.1, 121, 0.09 | 11.3, 107, 0.12 | 11.2, 103, 0.59 | 15.2, 166, 0.66 | 12.8, 80, 0.15 | 41.5, 77, 0.18 |
| steps | 7.3, 138, 0.18 | 7.1, 121, 0.10 | 11.4, 107, 0.12 | 10.3, 89, 0.45 | 14.8, 185, 0.48 | 11.3, 81, 0.15 | 43.6, 77, 0.18 |
| heavy_noise | 7.3, 132, 0.18 | 7.2, 121, 0.09 | 11.3, 107, 0.13 | 12.6, 90, 0.65 | 15.8, 166, 0.65 | 10.8, 81, 0.14 | 40.6, 76, 0.18 |
| counts | 7.7, 126, 0.20 | 4.7, 107, 0.09 | 11.5, 107, 0.12 | 13.2, 89, 0.51 | 16.9, 166, 0.58 | 17.2, 80, 0.14 | 39.7, 77, 0.18 |
| two_classes | 6.8, 133, 0.21 | 4.1, 115, 0.10 | 12.2, 107, 0.12 | 11.4, 99, 0.59 | 16.4, 166, 0.68 | 12.4, 77, 0.16 | 43.1, 88, 0.19 |
| rare_class | 6.9, 133, 0.18 | 4.4, 115, 0.10 | 11.4, 111, 0.13 | 10.2, 103, 0.55 | 15.0, 166, 0.65 | 10.7, 80, 0.14 | 40.5, 88, 0.17 |
| three_classes | 20.9, 174, 0.73 | 11.3, 154, 0.27 | 33.3, 154, 0.33 | 33.4, 139, 1.83 | 46.9, 235, 2.25 | 18.4, 98, 0.16 | 120.8, 109, 1.85 |

ferrostat isn't ahead everywhere. Its boosted trees take more memory than most
of the others', and trees with lines take about twice as long to answer as those
without, longer than XGBoost's and mimir's. A training allocates 23,000 to 151,000
times for boosted trees and 1,700 for networks, where the others allocate 80,000 to
26 million times; answering doesn't allocate.

### Several processes

Four processes on the same machine, one core and a quarter of the rows each,
linked by TCP (`examples/group.rs` and `group.py`): the seconds from when all
have their rows to when the last has the model, and the error times 1000, on the
first draw. Between machines, links are slower than here. mimir trains on
several devices of one process only, so it isn't in the tables.

Boosted trees:

| table | ferrostat | XGBoost | LightGBM | LightGBM, linear |
| :--- | ---: | ---: | ---: | ---: |
| friedman | 2.7 s, **22** | 5.0 s, 68.8 | 4.0 s, 69.6 | 4.5 s, 53.8 |
| additive | 2.5 s, **1.41** | 5.1 s, 9.65 | 3.3 s, 9.69 | 3.9 s, 10 |
| interaction | 3.4 s, **3.78** | 5.1 s, 39 | 3.2 s, 29 | 5.1 s, 61.9 |
| steps | 3.3 s, **3.35** | 5.3 s, 16.7 | 2.9 s, 28.4 | 3.6 s, 54.8 |
| heavy_noise | 3.2 s, **10.5** | 5.2 s, 67.3 | 3.4 s, 57.1 | 4.5 s, 236 |
| counts | 3.4 s, **0.957** | 6.3 s, 6.84 | 4.0 s, 17.3 | 4.9 s, 16.2 |
| two_classes | 3.9 s, **0.214** | 6.2 s, 1.83 | 3.7 s, 2.23 | 6.0 s, 3.23 |
| rare_class | 2.5 s, **0.048** | 4.9 s, 0.113 | 3.0 s, 0.109 | 5.9 s, 0.146 |
| three_classes | 8.3 s, **0.309** | 15.3 s, 1.44 | 9.5 s, 1.44 | 15.2 s, 1.84 |

ferrostat errs less than the other libraries on every one of these tables and is the
fastest on six. LightGBM trains a little faster on the other three: interaction, steps
and two_classes.

Networks:

| table | ferrostat | PyTorch | PyTorch, Muon | TensorFlow |
| :--- | ---: | ---: | ---: | ---: |
| friedman | 6.4 s, **0.981** | 53.8 s, 3.3 | 31.8 s, 1.57 | 65.3 s, 2.85 |
| additive | 6.6 s, **0.537** | 48.0 s, 1.24 | 36.2 s, 0.805 | 64.0 s, 1.05 |
| interaction | 6.5 s, **4.48** | 45.0 s, 7.89 | 39.8 s, 7.18 | 65.3 s, 8.57 |
| steps | 6.5 s, **47.9** | 48.4 s, 127 | 36.7 s, 123 | 69.2 s, 125 |
| heavy_noise | 6.5 s, **2.07** | 51.5 s, 4.01 | 34.8 s, 2.44 | 67.7 s, 3.23 |
| counts | 6.6 s, **0.832** | 50.5 s, 1.46 | 36.8 s, 1.01 | 68.8 s, 1.06 |
| two_classes | 7.0 s, **0.058** | 48.1 s, 0.163 | 38.2 s, 0.079 | 68.4 s, 0.122 |
| rare_class | 6.9 s, **0.017** | 52.4 s, 0.029 | 39.9 s, 0.03 | 62.7 s, 0.019 |
| three_classes | 7.0 s, **0.077** | 51.0 s, 0.204 | 41.1 s, 0.138 | 64.6 s, 7.84 |

PyTorch (DistributedDataParallel over gloo) and TensorFlow
(MultiWorkerMirroredStrategy) add up gradients after every batch of 2,048 rows,
512 from each process; with larger batches they would wait less and need other
settings. ferrostat sends whole networks from process to process instead, now
and then. On one core each, all processes together do the work that one process
does with four threads, so these tables show what the link costs, not a speed-up.
