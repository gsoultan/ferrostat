# Changelog

## Unreleased: boosted trees train twice as fast on small tables

- Trees whose nodes at one depth all ask the same question grow level by level over
  columns: each row keeps the number of its node, a histogram holds the nodes of a
  level side by side, and a tree's dozen steps go to cores that were called once.
  Their lines, the scores and gradients of all rows, and the loss on validation rows
  after every round are each one pass over the rows. On the 59 real tables of OpenML's
  benchmark, training takes 40 s in place of 89 s and 145 processor seconds in place of
  284 on a 4-core Xeon, as fast as LightGBM (41 s) and XGBoost (44 s). The errors are
  the same on average: over three orders of the rows each, 0.999 of what they were for
  amounts and 0.998 for classes. On 14 large tables and nine made-up ones they are the
  same as before.

## Unreleased: boosted trees err less on noisy targets

- A leaf with a line in it counts for less the more its own value may be noise, as its
  slopes did already. It matters for small leaves with a few targets far from all
  others. On nine made-up tables, the error is 4% lower on average with a million rows
  and 5% to 10% with 300,000. On 59 real tables it is the same, and on 14 large ones
  0.2% higher, which is within chance.
- The columns that the first line over a table of more than 200,000 rows takes are
  chosen with all rows, where a sample of 200,000 chose them. On some tables that choice
  was close to a coin toss, and a wrong one cost a fifth of the error.
- A GPU that sorts the rows also adds up what that choice needs. Trained there, both
  changes make the error on the tables of a million rows 8% lower on average.

## Unreleased: boosted trees start sooner, and trees and networks err less

- On tables of more than 200,000 rows, cuts between bins move to where the targets of
  all rows jump; before, a sample of 200,000 rows placed them for good. On nine made-up
  tables of a million rows, each drawn four times, the error is 11% lower on average,
  and on the one of steps half of what it was. Real tables change little.
- What comes before the first tree takes 94 ms in place of 148 ms for a million rows of
  20 features on a 4-core Xeon: cuts are placed by counts in place of a sort, and one
  pass puts all values into bins and into the 256 parts of these that lines read.
- With a GPU, it puts the values into bins itself, moves the cuts, and gives rows their
  first predictions. The processor looks at 200,000 rows to say how.
- `MlpRegressor` and `MlpClassifier` reach their highest learning rate after a tenth of
  the training in place of 0.3, and it is 0.012 in place of 0.015. On the same 36 tables
  the error is 8% lower on average; on tables of 300,000 rows and on 59 real ones it is
  about what it was.

## Unreleased: training asks for no memory in its rounds

- A round of boosting asks the system for memory for the trees it finishes alone: four
  requests a tree, six if it has lines in its leaves. All else is kept from round to
  round. 100 rounds for 300,000 rows made 19,000 to 142,000 requests, by the kind of
  target, and now make 700 to 3,200, most of them before the first round.
- The same goes for random forests (seven requests a tree, 73 to 84 before), isolation
  forests (five, nine before), mixtures of Gaussians (none an iteration, 58 before)
  and linear support vector machines (none, 15 before). Networks, k-means, logistic
  regression, the lasso and kernel machines made none already. A test counts them for
  all of these.
- An isolation forest for a large table no longer writes a list of all rows for
  every tree.
- Training boosted trees on a column of exactly 65, 129 or 193 categories no longer
  stops with a panic.

## Unreleased: networks for pictures learn faster and in less memory

- Convolutions that look at each channel by itself, as those of `MobileNetV2` do, have
  loops of their own. Before, each of their windows was copied for a product of
  matrices. Batch normalizations use all cores and the vectors of the CPU; one core
  did them a number at a time. On a 4-core Xeon a step on 32 pictures of 48 by 48
  takes `MobileNetV2` of half the width 16 ms a picture in place of 54 ms, and
  ResNet-18 17 ms in place of 26 ms.
- What a batch normalization gives, and the sums in these networks, lend their place
  to the activation after them, and a gradient no longer sits in a buffer much larger
  than it is. That step takes 1.4 GB in place of 4.4 GB for `MobileNetV2`, and 519 MB
  in place of 938 MB for ResNet-18.
- `Tape::relu6` is a function of its own. Its gradient at 6 is 0, as in PyTorch, where
  it was 1.
- `Tape::keep` resets a tape for all but one value, so that a long network can answer
  in the memory of a few of its steps.

## Unreleased: boosted trees grow wholly on a GPU

- The first trees of a boosted model, which have lines in their leaves, now grow on
  the GPU as well, where the processor grew them before. The GPU adds up what the
  lines are fitted to, and moves the rows' predictions along them. On nine made-up
  tables the errors are about those of models trained on the processor.
- A program that waits for an NVIDIA or AMD GPU looks for 50 µs whether it is done
  and then sleeps, in place of keeping a core busy.
- A program that gives such a GPU more than it does at the time also sleeps, before
  the GPU's queue is full, for which the driver would keep the core busy.
- `engine::device_clock` tells how long each kernel took on an NVIDIA or AMD GPU, and
  how long the processor waited for it, if `FERROSTAT_CLOCK` is in the environment.

## Unreleased: boosted trees with lines in every round

- Boosted trees for more than 50,000 rows now have lines in the leaves of all rounds,
  not of the first 20 or 30 alone, and are free trees, without a trial of other kinds.
  For fewer rows the trial stays, and its trees with lines have them in all rounds too.
- Lines are fitted to nearly exact values, by which 256th of its bin each is in, in
  place of the means of bins. A leaf's `lambda` for slopes is now in units of how far
  the leaf reaches, which holds back lines through few rows. On 14 real tables of
  67,000 to 600,000 rows the error of 300 rounds at a rate of 0.1 is 4.7% below
  XGBoost's with the same settings (geometric mean).
- The line over all rows that trees go on from is fitted to all of them, where it was
  to 200,000, and takes a feature only where that is better than steps on rows it was
  not fitted to: clearly better for amounts.
- Such models take 1.5 to 2 times as long to train on the processor as before, and
  about twice as long to answer as models with lines in their first trees alone.
  `linear_leaves(false)` leaves the lines out.
- The cuts of bins come from a sort by digits and the bins from cells of even width,
  for which a GPU waits a third less before its first tree.

## Unreleased: faster trees, networks and pictures on NVIDIA's GPUs

- The trees of a round's outputs, up to four, grow in the same launches, and the
  light children of a level have lists of their rows, which the next level counts
  without looking at all others.
- Networks for tables take a step with products of 16-bit numbers alone, and ask for
  rows and weights ahead of their use.
- Networks for pictures multiply 8-bit numbers on the tensor cores of GPUs since Ada
  and Hopper, for half the energy, which is what holds such GPUs back.
- What the processor does before and after it trains a network for pictures is spread
  over its cores, and a GPU no longer waits for weights laid out for the processor.

## Unreleased: networks for pictures learn on tensor cores

- NVIDIA's GPUs since Ampere take pictures through a network and back with products of
  16-bit numbers on their tensor cores, as many pictures at a time as the GPU's cache
  holds at the points of a layer.
  After a batch they move the weights of all convolutions at once, in 13 kernels in
  place of a dozen for each layer.
- With `FERROSTAT_CLOCK=each`, `engine::device_clock` also tells of the last launches
  one by one.

## Unreleased: networks for tables take their steps on tensor cores

- NVIDIA's GPUs since Ampere take networks whose layers have 32 to 64 outputs, as
  they do unless told otherwise, through a step in two kernels of small products on
  their tensor cores, in place of six or more. The GPU also puts the rows in a new
  order for each network, and says how good each network is on the rows held back.
- Tables go to a GPU some rows at a time, so that they no longer lie in the
  processor's memory once more. There the GPU itself finds which piece of a column's
  line each number is on; the processor only moves the numbers.
- `FERROSTAT_CLOCK` now also tells what the processor did meanwhile: how long it
  copied, compiled and launched, and how long it was away between two of these.

## Unreleased: pictures in files

- `ConvClassifier::fit_files` learns from `PictureFiles`, files that hold the bytes
  of pictures one after another, best in random order, and keeps no more of them in
  memory than `PictureFiles::memory` says, or a little over two batches. If all fit,
  the network is the one that `fit` makes. Else a thread reads pieces of up to 64
  pictures from all files in a new order for each epoch and mixes about 256 pieces
  or more, if there is room for them, while the network learns from those that it
  read before. A GPU gets them as they come, too, and has 1 GiB of them at most.

## Unreleased: training keeps its speed

- Training a network no longer gets slower with every epoch. The gradients of rows
  it is sure of, and the averages Adam keeps of units that no longer answer, shrank
  until they were too small to be normal numbers, which processors are about a
  hundred times slower with. They become 0 now. On a 4-core Xeon, 25 epochs of two
  layers of 256 over 16,000 rows take 3.1 s in place of 9.9 s, and one thread
  takes 3.4 s in place of 26 s.
- A step of an optimizer uses AVX2 and AVX-512 where there are any, with the same
  bits on every CPU. Adam divides once for each weight, not twice, so a run can end
  on other last digits than before.
- `Float` has a new constant, `MIN_POSITIVE`.

## Unreleased: networks for tables learn on a GPU

- `MlpClassifier::device` and `MlpRegressor::device` train on the GPU of a Mac, or
  one of NVIDIA or AMD. All networks of a model take each step at once, and a whole
  step runs there; the processor only says which rows come next. Models answer on
  the processor. A million rows of 20 columns take 1.9 s on an M5 Pro with the
  networks there are by default, in place of 3.7 s on its processor; wider networks
  gain up to 7 times.
- Networks no longer lose their numbers to gradients smaller than 1e-7, as those of
  targets that are always the same can have.

## Unreleased: networks for tables of two kinds

- Half of the networks of `MlpClassifier` and `MlpRegressor` now take each column
  along a line of up to 16 pieces, with as many training rows on each, so that they
  find steps and bends as trees do. The other half take the numbers themselves, as
  all did before. The rows held back say how much each kind counts for. On 59 real
  tables they err less than before on 56, by 5% for amounts and 8% for classes
  (geometric means). On made-up tables of a million rows whose targets are smooth in
  every column they err a little more than before.
- There are 12 of them by default, not 15, and training takes as long as before.
- All networks hold back the same rows, of many a fiftieth more than the 10,000
  there were at most.
- Numbers beyond those that were trained on now count as the farthest of them.
- Files of networks from before open as they did. Files written now need this
  version of ferrostat to be read back; their graphs run anywhere, as before.

## Unreleased: forecasts by the calendar

- `forecast::Period` cuts days into days, weeks from Monday, months, quarters, half
  years and years: which step a day is in, the days of a step, how many steps make
  a season, which period dates are apart by, and `Period::totals`, which adds up
  daily amounts by step and leaves out steps that the days don't cover whole.
- `forecast::event_shares` says how much of each step holidays and campaigns fill,
  as inputs for a `GlobalForecaster`, and `civil_date` the year, month and day of a
  day's number.
- `GlobalForecaster` looks back over at most a third of the longest series unless
  told how far, in place of 14 steps or two seasons whatever there is. On made-up
  sales of 12 to 16 quarters it is 9% off in place of 14 to 17%, and 12 quarters of
  one series, which were too few for it, now do.
- Lines in the leaves of boosted trees no longer tell values apart that differ by
  rounding alone, such as the sine of half a turn, 1e-16, from 0. Forecasts of
  quarters and months could end up at 1e10 for that. Features that say what those
  before them do stay out of the line over all rows, too.

## Unreleased: boosted trees with several one-hot runs

- Boosted trees told two runs of one-hot columns (`Category::one_hot`), or one
  and a column of codes, for one another where neighbouring nodes sent the same
  codes left: the model answered wrongly and its file was refused. Other models
  aren't affected.

## Unreleased: what a server needs of the models

- `n_classes(k)` tells a classifier how many classes there are where the training
  rows may lack the last of them: every classifier of `ml`, and `AutoMl`, which
  tells it to the models it tries. A support vector machine takes classes without
  rows anywhere among them, and never answers with one.
- `Map::keep(owner)` reads a file that something else holds in memory, without a
  copy: `TableModel::from_model(&Model::from_map(Map::keep(bytes))?)`.
- `FittedLof::k_distances`.
- The library builds for `wasm32-unknown-unknown`, and CI checks that it does.
  With `-C target-feature=+simd128` the compiler uses the browser's vectors.

## Unreleased: networks for pictures learn on a GPU

- `ConvClassifier::device` trains on the GPU of a Mac, or one of NVIDIA or AMD.
  A whole step runs there, from moving the pictures about to moving the weights;
  the processor only says which pictures come next. Its convolutions are products
  of matrices at the 36 points of Winograd's F(4 × 4, 3 × 3), which the vendors'
  libraries compute, with numbers of 16 bits on a Mac whose GPU multiplies
  tensors (M5 and later). The points lie at 0, ±√½, ±√2 and infinity: rounding
  costs half as much there as at the usual ones.
- After three steps every weight is within a part in 10,000 of the processor's
  where a GPU computes with `f32`s.
- What a GPU trained it answers for too, up to 1,024 pictures at a time, and
  `FittedConvClassifier::to_device` moves a network from one device to another.
- On an M5 Pro the default network learns CIFAR-10 in 14 s, in place of 232 s on
  the processor, and is right about 94.26% of the pictures held back; PyTorch
  takes 35 s on that GPU, for 93.97%. Networks of 32, 64 and 128 channels take 5
  to 6 s, and PyTorch's 8 to 10 s. Answers are 1.3 to 1.6 times as fast as
  PyTorch's, and the peak memory is a fifth to a quarter.

## Unreleased: forests that set themselves, and fits that can be watched

- Random forests choose by the rows that their trees left out how many features
  a split looks at (`MaxFeatures::Auto`, the new default) and how far the leaves
  are drawn towards the nodes above them (`shrinkage`, hierarchical shrinkage).
  `max_features(MaxFeatures::All)`, or `Sqrt` for classes, and `shrinkage(0.0)`
  give the forests there were.
- Below 4,096 rows a node's values get bins of their own where the table's are too
  coarse for them, so that splits far down are nearly as fine as those of exact
  trees. Features that can't split a node no longer count towards those it looks
  at. Tables of 116 to about 500 columns grow from packed rows as narrower ones
  do, five to ten times as fast.
- On the 59 real tables 100 trees err less than before on 53, by 3.9% on average
  for amounts and 5.6% of the log loss for classes (4.0% and 4.4% on the 29 by
  which nothing was set). That is 1.2% and 8.5% less than scikit-learn's forests,
  which take 228 s for all of them in place of 67 s.
- With 1,000,000 rows of `two_classes` 50 trees of depth 12 are wrong about 5.2%
  in place of 7.2% and take 3.3 s in place of 1.2 s, for the trees that settle
  the rest; scikit-learn's take 68 s and are wrong about 8.1%.
- `ferrostat::watch::with(watcher, || model.fit(..))` tells a `Watcher` how far a
  fit is, and ends it with `StatError::Stopped` when the watcher says so: boosted
  trees, forests, networks for tables and pictures, support vector machines,
  AutoML, ALS, fitted Q iteration and forecasters. It changes no result, and the
  members of a group stop together.

## Unreleased: networks for pictures

- `ConvClassifier` learns what is on a picture: the network of airbench94
  (first filters that make neighbours' colours independent, blocks of two 3 × 3
  convolutions, the largest value of each channel), whose convolutions move by
  Muon. Batches are normalized 64 pictures at a time, and training allocates
  nothing by the step. Batch size and epochs follow the number of pictures
  unless set.
- Its convolutions go through Winograd's transform, or through the matrix units
  of processors that have them (AMX of Intel's Xeons since 2023, on Linux),
  which train the default network 2.8 times as fast. Training then rounds
  numbers to 16 bits before it multiplies them, as PyTorch and TensorFlow do
  there; answers don't.
- A step moves a bias or a last weight only so far. Without that limit, the first
  steps threw the network off: small ones learned nothing on MNIST, and
  CIFAR-10 lost two points.
- `Export` and `Restore` take these networks too. The file's graph takes the
  pictures as they are and answers as the model does.
- `benches/mimir/pictures.py` trains the same network with PyTorch and
  TensorFlow, and `examples/pictures.rs` with ferrostat. On CIFAR-10 and a 4-core
  Xeon ferrostat gets 94.3% right after 163 s of training, PyTorch 93.9% after
  315 s and TensorFlow 93.9% after 330 s, with 0.7, 1.7 and 2.1 GB of memory.

## Unreleased: boosted trees that learn less of the noise

- `symmetric(true)` on both boosters gives trees whose nodes of a level all split
  on the same question, as CatBoost's do. They are harder to fool by chance, and
  quicker to grow, on the processor and on a GPU.
- By default a booster now chooses: models of 50 rounds or more first try small
  ones of each kind, with and without lines in the leaves, on up to 20,000 rows,
  and those of which rounds times learning rate come to 20 or more take
  symmetric trees unless free ones do clearly better. `symmetric(false)` and
  `linear_leaves` leave out what they settle.
- On 59 real tables (OpenML's tabular benchmark), up to 2,000 rounds with early
  stopping err less than before on 47, by 1.4% on average for amounts and 1.2%
  of the log loss for classes. That is 2.5% and 2.2% less than CatBoost, 4.7% and
  2.0% less than XGBoost, and 4.1% and 1.0% less than LightGBM. The numbers that
  the choice goes by were set on these tables.
- On tables of 200,000 rows that are smooth but for noise, 400 rounds at a rate
  of 0.1 err 4% to 68% less and take 40 s for all nine in place of 49 s; 100
  rounds at 0.3 err 11% to 66% less.
- Lines take values that are far out for what they are at the ends of the middle
  98%, plus twice its width, so that a few of them don't tilt a line.
- `benches/mimir/real.py` and `examples/real_tables.rs` download these tables and
  repeat the comparison.

## Unreleased: trained models as `.mim` files

- `Export` writes linear and logistic regressions, decision trees, forests,
  boosted trees, the networks for tables, naive Bayes, k-NN, k-means, support
  vector machines, PCA, Gaussian mixtures and isolation forests as `.mim`
  files (`to_mim`, `save_mim`), which ferrostat's `Model`, mimir and
  mimir-server run. `Restore` reads them again as the models they were
  (`restore`, `open_mim`), and reads those that mimir saved, but for its
  networks, its nearest neighbours by angle and its machines of three classes
  and more. Files hold 32-bit numbers, so answers agree to about five digits.
- A file's graph asks every split of every tree, so trees answer from it far
  slower than when read again: 1,000 rows took 31 ms against 0.8 ms with 200
  boosted trees.
- `Svc`'s probabilities of two classes are exact; the loop that finds those of
  more stopped up to 0.005 off for two as well.
- `BernoulliNb` with `alpha(0.0)` no longer rules out a class in which a feature
  is always 1.

## Unreleased: lower errors for the same processor time

- Boosted trees start from one line over all numeric features, and by default
  the leaves of the first trees have lines too: those of the first 30 with the
  squared error and a rate of 0.1, and of the first 20 with other losses.
  `linear_leaves(true)` gives all trees lines and `linear_leaves(false)` none,
  as before. The line keeps only what predicts rows it wasn't fitted on better
  than steps do, so targets that jump lose nothing. Boosters that can't have
  lines (absolute error, quantiles, monotone constraints, one tree for all
  classes) train as before.
- With a GPU the processor grows the first 10 trees, with lines, and the GPU
  goes on from what they predict. It looks at pairs of features for a tree's
  first split, and chooses the splits for the squared error on 262,144 rows. On
  1,000,000 rows and an Apple M5 Pro the errors are 1.1 to 11 times lower than
  before and at most 1.3 times the processor's. Amounts train in about the time
  they took, counts and classes take about 1.4 to 1.5 times as long, and
  training uses 3.5 times the processor time it did, for the first trees.
- Importances count what the first line gains.
- Lines take the values themselves where a bin is wide, as at the ends of a
  feature, not its mean. Errors with heavy noise fall by almost a half, and
  counts no longer get answers far too high for a few rows.
- `MlpClassifier` and `MlpRegressor` are now 15 networks of four hidden layers
  of 32, in place of 8 of three of 64. With many columns their first layers
  start with offsets far beyond the inputs. All networks hold back the same rows,
  and those that got stuck in training, and make the answers for these rows
  worse, are left out. Fewer than 50,000 rows of three columns or fewer get 8
  networks of four layers of 64. On smooth targets of ten columns or fewer with a few
  hundred to a few thousand rows, some errors are higher than before.
- Classes, Poisson, Gamma and Tweedie losses with lines choose splits on 98,304
  rows unless `split_rows` says otherwise, and the squared error on 262,144.
- Trees and forests answer many rows at once with less than half the processor
  time, and kernel support vector machines with a quarter; these also train
  with about a fifth.
- Growing trees allocates less than half as often.
- `examples/cost.rs` and `benches/mimir/cost.py` and `cost.go` measure what a
  fit and its answers cost: seconds, processor time, memory and allocations.

## Unreleased: networks for rare classes

- `MlpClassifier` chooses its weight decay by how much the classes of the rows
  tell, not by the number of rows alone. With one row in 300 of the second
  class, the error on 1,000,000 rows falls by more than a quarter; tables whose classes are
  spread evenly train as before.

## Unreleased: training across processes and machines

- `TcpGroup` links the members of a `Group` by TCP. A member that dies or
  stalls ends the training of the others with an error, never a hang.
- `MlpClassifier::fit_shared` and `MlpRegressor::fit_shared` train the
  networks for tables on rows that are spread over a group. The networks move
  from member to member rather than their gradients at every step, so members
  hardly ever wait for each other.
- Boosting in a group now grows trees as fast, and as well, as one process
  does: with whole-number histograms added up a level at a time, a sample of
  rows for losses other than the squared error, bin edges from all members'
  rows, the look at pairs of features, and `linear_leaves`.
- `Group::sum_whole` adds whole numbers; it has a default.

## Unreleased: boosted trees that see pairs of features

- On tables of more than 16,384 rows both boosters now look at pairs of
  features for the splits near the top of a tree. A feature that only flips
  the sign of another's effect, or multiplies it, gains nothing when split on
  alone and used to be found late or by luck. On 1,000,000 rows of such a
  target the error falls from 0.043 to 0.015, and from 0.10 to 0.008 with
  linear leaves; two classes that depend on a product go from 0.0021 to
  0.0005. Training takes up to 0.4 s longer. Trees grown on a GPU or
  with one tree for all classes don't have this yet.

## Unreleased: faster nearest neighbours

- `KnnClassifier` and `KnnRegressor` rule most rows out by distances in single
  precision and measure the rest exactly, so answers are the same to the bit:
  10,000 queries among 100,000 rows of 20 columns take 0.5 s in place of 3.5 s.
  With up to 8 columns they search a k-d tree.

## Unreleased: faster and better neural networks for tables

- `MlpClassifier` and `MlpRegressor` are now a few small networks (8 of three
  hidden layers of 64, `networks` and `hidden_layers` say otherwise), trained
  side by side, whose answers are averaged. A new training loop keeps each
  piece of a batch in one core's cache, moves the weights by a cheaper form of
  Muon and allocates nothing per step.
- `MlpRegressor::counts(true)` trains with the Poisson loss.
- Epochs, batch size and weight decay follow the number of rows unless set.
- Changed: `patience` and `plateau` are gone, since the learning rate now rises
  and falls over a fixed number of epochs, of which each network keeps its
  best. `epochs()` returns the epochs trained and the one that each network
  kept. Hidden layers are followed by SiLU, not ReLU.

## Unreleased: boosted trees that see jumps and rare classes

- Before boosting, each feature's bin edges move to where the targets jump, if
  they do. A step between two edges used to leave the rows between them on the
  wrong side in every tree: on a table of steps the error falls to about 0.3 of
  what it was. On 1,000,000 rows of 20 features this takes about 0.02 s.
- A leaf for classes stays within 3 of 0 before shrinkage, and so does a line
  for Poisson, Gamma and Tweedie losses, unless `max_delta_step` says otherwise
  (`max_delta_step(0.0)` is no limit). With one row in a few hundred of the
  rare class the error falls to 0.6 of what it was, and with linear leaves to
  less than a third.

## Unreleased: boosted trees with linear leaves

- `linear_leaves(true)` on both boosters gives every leaf a line over the
  features that its path splits on, fitted by the loss's second-order model.
  Where targets are smooth the error falls to a half or less.

## Unreleased: boosted trees on a GPU

- `GradientBoostingRegressor::device` and `GradientBoostingClassifier::device`
  grow the trees on a GPU: gradients, the draw of rows, histograms, splits
  and leaves are all computed there. It takes tables of more than 16,384 rows
  without categories, trees up to 7 deep, and every loss but absolute error
  and quantiles; the processor grows the rest as before.

## Unreleased: import of GGUF, safetensors and ONNX models

- `model::import` converts a model to a `.mim` file: llama.cpp's GGUF, a
  Hugging Face safetensors checkpoint in one file or several, or an ONNX
  model made of the operators of convolutional networks.
  Quantized weights are copied as they are, so nothing is rounded. A
  language model of a family that ferrostat runs gets a graph too, so that
  both `llm::Pretrained` and `model::Model` read the file.
  `model::import_maps` takes mapped files, for ones larger than memory.
- Logits of six small Q4_K_M models (Llama, Qwen 2 and 3, Gemma 2 and 3,
  Phi 3) converted from GGUF are those of the files mimir-model's Go tool
  converted, to the bit.
- The `mim` crate is at the commit with its importers. It still has no
  dependencies.

## Unreleased: GPUs (mimir engine port, step E6)

- `engine::Engine::on` computes on a GPU: `Device::Cuda` and `Device::Rocm`
  on Linux, `Device::Metal` on a Mac. `engine::set_default_device` chooses
  one for every engine and model made after it, and `Mesh::on` takes a list
  of them. Nothing is linked and no crate is added: the drivers are loaded
  when a device is asked for, and without one that is an error.
- Kernels are generated from the graph for the device, compiled once and
  kept: fused elementwise programs, products, convolutions, reductions,
  attention, scans, sorts, FFTs, lookups, 16-bit and quantized weights.
  Products use cuBLAS, hipBLAS, Metal Performance Shaders or the tensor
  operations of Metal 4 where they are. Decompositions, gamma and Poisson
  samples, and a few very long lines are computed by the CPU, on copies.
- Results are within about 1e-6 of a tensor's largest element of the CPU's,
  and uniform random numbers are the same to the bit. On a Mac, a power below
  1.2e-38, the smallest normal number, may come out as 0. A product by quantized
  weights is nearer to the definition than the CPU's, which rounds the other
  operand to 8 bits. An index out of range or an integer division by zero is
  an error, and leaves every tensor as it was.
- **Not measured on a CUDA or ROCm device**: none was at hand. The tests
  build a stand-in for those drivers (`tests/fake_gpu`), which compiles each
  kernel with a C++ compiler and stops at a read or write out of bounds, at
  memory read before it is written, and at threads that wait at different
  barriers. All kernels run on it as CUDA, as ROCm with waves of 32 and 64
  threads, and as Metal, against the CPU.
- Not ported from mimir: recorded CUDA graphs, NCCL and direct copies from
  one GPU to another (parts of a mesh move through the CPU's memory).

## Unreleased: sharding over a mesh (mimir engine port, step E6)

- `engine::Mesh` computes one graph on several devices, after
  `jax.sharding`. Tensors are placed with a `Spec` that says which axis of
  the mesh splits which dimension, by sections if asked; operations and
  gradients are recorded for whole tensors, and the mesh works out what each
  device computes and what they exchange. So a model trains data-parallel,
  tensor-parallel, or fully sharded as FSDP and ZeRO-3 do, by where its
  weights lie. The devices are GPUs, or parts of the CPU.
- Results and gradients of 55 graphs agree with one engine within 2e-5
  of their largest element in thousands of random layouts, and so do weights
  after training. A step moves what the strategies are known for: fully
  sharded, each weight is gathered once and each gradient scattered once.
- A recorded step (`Mesh::record`, `Mesh::replay`) allocates nothing.
- A product of a stack of matrices by one matrix is recorded as one product
  of a taller matrix. Its gradient no longer computes a matrix for each of
  the stack to add them up.
- A training step of a GPT-2 block (256 features, 8 heads, sequences of 64,
  AdamW, 8 sequences for each device that splits the batch) on 4 cores,
  against mimir, best of two interleaved runs:

  | | ferrostat | mimir |
  |---|---|---|
  | one engine | 13.6 ms | 12.6 ms |
  | mesh of one device | 13.0 ms | 12.4 ms |
  | data-parallel, 4 devices | 43 ms | 57 ms |
  | fully sharded, 4 devices | 39 ms | 54 ms |
  | tensor-parallel, 4 devices | 15 ms | 21 ms |

  Matrix products near the speed limit of the cores take most of a step, so
  one engine is level with mimir; a mesh loses less on top of it.

## Unreleased: encoders, speech and pictures (mimir engine port, step E7)

- `text::Encoder` turns texts into embeddings for search and scores texts
  against a question, with BERT, Nomic BERT, XLM-RoBERTa and their
  re-rankers. It has the tokenizers that these need: WordPiece, and
  `text::Unigram` of SentencePiece. Embeddings are within 3e-6 of `f64`
  references.
- `vision::Clip` puts pictures and texts in one space, within 1e-6 of
  Hugging Face Transformers. Pictures are resized to the bit as Pillow 11
  resizes them.
- `audio::Whisper` transcribes speech in the languages of its model, or
  translates it into English, in windows of 30 seconds.
- `vision::Vlm` answers questions about pictures and reads the fields of
  documents, by joining CLIP and a language model as LLaVA does. It trains
  its projector, and LoRA pairs if asked. Its loss and gradients follow
  mimir's, and each reads the other's files. The fields of one page share
  the reading of the picture, which mimir repeats for each.
- `llm::Pretrained` takes vectors in the place of tokens' embeddings
  (`feed_vectors`, `hidden_vectors`, `loss_vectors`), and gives their
  gradient.
- All of these allocate nothing once warm; the transcript of a sound is
  allocated.
- Products with weights in memory are faster. A few rows, or up to 160 of
  them, are multiplied by weights read where they lie, instead of packed
  copies, and those of 16 bits or quantized are decoded a part at a time.
- Fixed: on CPUs without AVX2 or NEON, convolutions with windows of 3×3 and
  8 channels or more could be wrong.
- On 4 cores (Xeon, 2.1 GHz, AVX-512) against mimir, on a machine that
  other programs share:

  | | ferrostat | mimir |
  |---|---|---|
  | embedding of a question, BERT of 33 million weights | 5 ms | 21 ms |
  | the same, 16 texts of 400 letters | 250 ms | 576 ms |
  | the same, 64 texts of 20 to 620 letters | 1.08 s | 3.59 s |
  | preparing a picture of 2000 × 1500 pixels | 3 ms | 182 ms |
  | CLIP ViT-B/32, 1 picture | 55 to 61 ms | 55 ms |
  | the same, 8 pictures | 254 ms | 314 ms |
  | the same, 1 text | 12 ms | 19 ms |
  | the same, 16 texts | 97 ms | 165 ms |
  | Whisper base, spectrogram of 30 s | 7 ms | 78 ms |
  | the same, encoder with the spectrogram | 400 ms | 553 ms |
  | the same, one token | 6.5 ms | 9.8 ms |

  One picture reads 350 MB of weights once, so the speed of the memory sets
  its time, and the two are level.

## Unreleased: faster boosted trees for several classes

- `GradientBoostingClassifier::multi_output_tree(true)`: one tree per round
  whose leaves hold a value for every class (XGBoost's
  `multi_strategy = "multi_output_tree"`, and how mimir grows them), instead
  of one tree per class. Each round reads the rows once rather than once per
  class. On 1,000,000 rows of 20 columns with 3 classes, 100 rounds of
  depth 6 train in about 6.9 s instead of 12.1 s on 4 cores, at the same
  held-out accuracy. Categories, missing values, subsampling, early
  stopping and merging work as before; monotone rules still need one tree
  per class.
- Exact CART thresholds (decision trees and random forests) read raw
  values only for the rows in the two bins either side of a split, found
  from the node's bin codes, instead of every row of the node. The trees
  are the same; a 50-tree forest of depth 12 on 1,000,000 rows of 20
  columns trains in 3.35 s instead of 5.5 s on 4 cores.
- Multi-output rounds take each row's softmax with one exponential per
  class, and keep 1 + 2k statistics per row unpadded.
- Histogram building starts loading each row's statistics and bin codes 16
  rows ahead, and adds blocks of 5 to 16 statistics with AVX2 or
  AVX-512 when the CPU has them.

## Unreleased: random forests from packed rows

- Each tree of a forest keeps its own rows as short records and moves them
  as nodes split, so it reads memory in order; nodes of up to 256 rows look
  only at the bins their rows fall in. For forests of 4 trees or more
  without `max_leaves`, up to 16 classes and about 115 columns; others grow
  as before. The trees are those of `DecisionTreeRegressor` and
  `DecisionTreeClassifier` on the same rows, but nodes of more than 4,096
  rows put thresholds at the edges of bins, and a node's random features
  differ from before.
- 50 trees of depth 12 on 1,000,000 rows of 20 columns take 1.6 to 2.8 s on
  4 cores, 3 times less than before and 3.2 to 3.9 times less than mimir's.
  Fully grown, 20 regression trees on 100,000 rows take 0.8 s, not 26 s, and
  104 MB at the peak, not 275 MB.

## Unreleased: boosted trees with finer bins and fewer wake-ups

- Features with more distinct values than bins are cut finer where values
  are sparse: 30% of the cuts by the cube root of the values' density
  (Panter and Dite, 1951), the others by equal counts as before. Trees of
  every kind bin so, and their fits differ from before. Over 72 generated
  tables of 300,000 rows with normal features, boosted trees' mean error is
  10% lower than before and 18% lower than mimir's: half of it on counts, a
  quarter to 40% less on heavy noise and steps, level on two of the nine
  kinds.
- A level of a boosted tree grows in two parallel steps, however many nodes
  it has, where each large node took about six. Trees are the same; squared
  error on 1,000,000 rows takes about a quarter less time on 4 cores, and a
  third less inside gVisor, where waking threads is slow.

## Unreleased: a new engine for boosted trees, faster logistic regression

- Boosted trees choose their splits from whole-number statistics (16-bit
  gradients rounded at random, Shi et al., 2022) on tables of more than
  16,384 rows. Smaller tables, and settings the new engine leaves
  (`colsample_bylevel`, `colsample_bynode`, groups, more than 8 classes in
  one tree), still sum in `f64`s.
- `split_rows`: how many rows choose a tree's splits, drawn afresh each
  round by minimal variance sampling (Ibragimov and Gusev, 2019); all rows
  still set the leaves' values. By default 131,072 for every loss but
  squared error and quantiles, which take all rows.
- Features are binned a block of rows at a time on all cores.
- `examples/against_mimir.rs` and `benches/mimir` train the same models with
  ferrostat and mimir on nine kinds of tables. With 1,000,000 rows, 20
  columns, 100 rounds of depth 6, on 4 cores (Xeon, 2.1 GHz, AVX-512):
  regression takes 1.4 s against mimir's 3.4 s with about the same error;
  two classes 0.6 s against 3.4 s, three classes 1.7 s (1.1 s with one tree
  for all) against 5.6 s and counts 0.8 s against 4.7 s, with lower errors,
  but for a class of 1 row in 300, where they are about the same.
- Logistic regression (Newton) handles rows 64 at a time with vector
  instructions, sums each pair of classes' curvature once, and on big tables
  takes the curvature from some of the rows. The gradient still takes all of
  them, down to the same tolerance, so the weights are the same. On those
  tables two classes take 0.13 s against mimir's 0.52 s and three classes
  0.16 s (2.3 s before) against 0.78 s.
- Random forests hold up to 48 MiB less a thread and train a little
  faster when they split on every feature. Regression forests may differ
  from before in the last digits, for sums are rounded in another order.

## Unreleased: convolutions padded only after the image

- A convolution, or an unfolding into windows, whose padding was all after
  the image (ONNX's `SAME_UPPER` with an even stride) could read numbers
  left over from an earlier step instead of zeros. Which sizes it hit
  depended on the CPU: with AVX2 or NEON vectors it changed the output of
  small image models by a few percent. Both now clear their windows
  whenever one reaches past the image on any side.

## Unreleased: model files (mimir engine port, step E5)

- `model` runs `.mim` files, the format of mimir-model: all 33 operations
  and 31 composites, on every type but `f64`. A session keeps its variables,
  such as a cache of keys and values, and writes them in place; a run with
  shapes seen before allocates nothing. The format's conformance corpus
  passes, and exported networks agree with PyTorch, ONNX Runtime and the
  format's own executor.
- `llm::Pretrained` reads language models from those files: Llama, Qwen 2
  and 3, Gemma 2 and 3, and Phi 3. It generates, scores texts, gives
  embeddings, trains LoRA pairs through frozen quantized weights, keeping
  the inputs of blocks alone if memory is short, merges them, quantizes,
  and saves models and adapters. With the weights decoded, the logits of all
  six families are within 2.1e-5 of `f64` references, which is rounding, and
  every token picked is the same; quantized, they are as near as
  llama.cpp's. Generating allocates nothing once warm.
- An adapter of another family is refused; mimir loads it if the shapes fit.
- `model::Weights` and `Model::load` save and load the parameters of a tape
  by name, all or none, and convert between widths and from quantized
  types. `turned` and `load_turned` are for the `[out, in]` matrices of
  linear layers in files of mimir and PyTorch.
- Attention reads keys and values of 16 bits, and products read weights of
  16 bits, where they lie, without widening them first.
- A new dependency, approved by the maintainer: `mim`, the reader and writer
  of the format, which has none of its own. It comes from git, so ferrostat
  cannot be published on crates.io before `mim` is.
- Not yet: importing GGUF files.
- On 4 cores (Xeon, 2.1 GHz, AVX-512) against mimir, a Llama of 90 million
  weights, best of 15 and the median of two to five such runs taken in
  turns on a machine that other programs share:

  | | ferrostat | mimir |
  |---|---|---|
  | prompt of 64 tokens, Q4_K | 31 ms | 51 ms |
  | the same, Q8_0 | 40 ms | 111 ms |
  | the same, 16-bit | 82 ms | 154 ms |
  | one token, Q4_K | 3.6 ms | 3.2 ms |
  | the same, Q8_0 | 3.8 ms | 4.1 ms |
  | the same, 16-bit | 13 ms | 90 ms |
  | LoRA step, 2 texts of 64 tokens, Q4_K | 211 ms | 297 ms |
  | the same, Q8_0 | 235 ms | 427 ms |

  One token reads every weight once, so with quantized weights the speed of
  the memory sets its time, and the two are level.

## Unreleased: training and data (mimir engine port, step E4)

- `train::Trainer`, the port of mimir's `nn.Fit`: epochs, evaluation and
  metrics, learning-rate schedules, early stopping, micro-batches (fixed or
  chosen to fit a memory budget), fixed and dynamic loss scales, precise
  batch-norm statistics, callbacks, and replicas of a network that share a
  batch on several threads. Losses follow mimir's within 2e-6 in every one
  of these set-ups; replicas give the same result in any number of threads.
- Checkpoints hold everything that training changes (parameters, optimizer,
  batch-norm averages, dropout generators, loss scale), so a resumed run
  repeats the uninterrupted one bit for bit. Files are checksummed, replaced
  in one step, and checked in full before anything is loaded.
- `data`: batches from memory, CSV, Parquet and IDX files (plain, gzip,
  Snappy or Zstandard), and synthetic sets, with shuffling, normalization
  and shards read ahead on other threads. The order of rows is mimir's, bit
  for bit, with any number of threads. `read_csv` reads whole tables and
  `Stats` a source's means and deviations.
- `parquet` reads flat Parquet files, all types but INT96 and all of the
  encodings that writers use, and `codec` decodes gzip, Snappy and
  Zstandard. Neither
  has `unsafe` code. Compared with pyarrow on 1,500 files and with the
  reference decoders on 7,500 streams: no difference. About 120,000 damaged
  inputs: an error or a value each, no panic.
- There is no download of MNIST as mimir has: it needs TLS, and ferrostat
  has no dependency for that. `data::mnist` reads the files from a folder.
- The tape uses the vector kernels of the engine for convolutions,
  transposed convolutions and max pooling, elementwise loops use AVX2 and
  AVX-512, and layers hand memory they no longer need to the next one.
  A CNN training step takes a tenth of the time it did.
- `exp`, `tanh`, `erf`, sigmoid, SiLU, GELU and softmax of `f32` are vector
  code that computes in `f64` and rounds once: within 0.501 units in the
  last place, closer than the C library's functions, and 2 to 9 times as
  fast.
- `Tape::set_memory_budget` limits what a tape allocates. New error kinds:
  `Io`, `BadData` (with the shard, row and column) and `MemoryBudget`.
- Reading batches and training steps allocate nothing after the first few.
- On 4 cores (Xeon, 2.1 GHz, AVX-512) against mimir, means of runs taken in
  turns on a machine that other programs share, so a difference below a
  fifth means little:

  | training step | ferrostat | mimir |
  |---|---|---|
  | 4-16-2, batch 32 | 22 µs | 274 µs |
  | the same, 4 replicas | 21 µs | 1560 µs |
  | 20-128-128-3, batch 256 | 0.54 ms | 1.15 ms |
  | the same, 4 replicas | 0.37 ms | 1.98 ms |
  | 784-256-10, batch 128 | 0.76 ms | 1.23 ms |
  | the same, 4 replicas | 1.0 ms | 3.2 ms |
  | six layers up to 1024 wide, batch 512 | 28 ms | 41 ms |
  | CNN, 2 convolutions, batch 128 | 15.2 ms | 13.4 ms |

  | reading | ferrostat | mimir |
  |---|---|---|
  | batches from memory, in order, 1 and 4 threads | 11.8, 7.4 ms | 33.4, 22.5 ms |
  | the same, shuffled | 12.4 ms | 28.8 ms |
  | 4 CSV files of 48 MB, plain and gzip | 0.60, 1.33 s | 1.84, 3.54 s |
  | Parquet, plain, Snappy, Zstandard | 52, 84, 199 ms | 93, 152, 203 ms |
  | `read_csv` | 211 ms | 592 ms |

## Unreleased: the CPU backend (mimir engine port, step E3)

- `ml::MlpClassifier` and `ml::MlpRegressor`: a ready-made network for
  tables (scikit-learn's `MLPClassifier` and `MLPRegressor`). Inputs are
  standardized; it trains with AdamW, stops once the held-back rows go
  `patience` epochs without a lower loss, keeps the best epoch, and halves
  the learning rate on stalls under a cosine over `max_epochs`.
  Predictions write into the caller's buffer without allocating.
- The lazy engine has the rest of mimir's operations: convolutions in one
  to three dimensions, transposed and grouped, pooling, `unfold` and
  `fold`; `attention`; running sums, maxima and `logcumsumexp`; `sort`,
  `argsort`, `topk`; sparse patterns; FFTs; Cholesky, triangular and
  general solves, `inv`, `det`, `slogdet`, QR, SVD and `eigh`; Gamma and
  Poisson draws; the special functions. All have gradients but the draws of
  Poisson.
- Half precision in the graph: `DType::BF16` and `DType::F16` tensors take
  two bytes an element; kernels work in `f32` and round each result, bit
  for bit as mimir.
- `map::Map` maps a file into memory, and `Engine::mapped` makes tensors
  of its parts without copying them. A write gives a tensor memory of its
  own first.
- `Engine::quantized` and `matmul_t` multiply by `Q8_0`, `Q4_K` and `Q6_K`
  weights, with gradients to the activations.
- `f32` and `f64` matrix products with AVX-512, AVX2 and NEON kernels;
  Winograd's algorithm for 3×3 convolutions; blocked linear algebra; four
  rows of quantized weights at a time. The tape uses the same kernels.
- A repeated graph of any of these allocates nothing after its first runs.
- `unsafe` is allowed in `tensor::{gemm, gemm64, conv, qkernel}`,
  `engine::eval` and `map`, for SIMD kernels and file mappings only.
- On 4 cores (Xeon, 2.1 GHz, AVX-512) against mimir's assembly, medians
  against means, run in turns on a machine that other programs share, so a
  difference below a fifth means little:

  | | ferrostat | mimir |
  |---|---|---|
  | training step, CNN, batch 128 | 15.5 ms | 14.7 ms |
  | training step, MLP 784-256-10, batch 128 | 1.4 ms | 1.2 ms |
  | attention, forward, 256 and 1024 long | 5.9, 72 ms | 7.3, 67 ms |
  | attention, training, 256 and 1024 long | 23, 237 ms | 28, 236 ms |
  | `Q8_0` product, 1 and 64 rows by 2048² | 121 µs, 1.6 ms | 184 µs, 4.8 ms |
  | `Q4_K` product, 1 and 64 rows | 97 µs, 0.89 ms | 90 µs, 1.4 ms |
  | `Q6_K` product, 1 and 64 rows | 88 µs, 1.2 ms | 126 µs, 1.6 ms |
  | Cholesky, SVD, `eigh` of 1024² | 7.4, 389, 190 ms | 10, 604, 232 ms |

  Whole convolution steps are still a little behind mimir, whose kernels
  apply the bias and activation as they write a convolution.

## Unreleased: the lazy engine (mimir engine port, step E2)

- `engine::Engine`: lazy tensors, the port of mimir's graph, scheduler
  and reverse mode. Operations record a graph; `realize` fuses runs of
  elementwise operations into one loop, turns reshapes, transposes and
  slices into views, plans memory (reuse after the last reader, updates
  in place) and runs the kernels on looma.
- Plans are kept. A training step that builds the same graph as an
  earlier one replays its plan, whatever its constants and seeds, and
  allocates nothing.
- `Engine::grad` differentiates every operation and its results can be
  differentiated again. `assign` writes new parameters after everything
  has read the old ones; a run that fails changes no tensor.
- Elementwise, reduction, indexing, assembly, random and matrix product
  kernels for `f32` and `i32`; elementwise programs are compiled for the
  baseline CPU, AVX2 and AVX-512 and picked at run time, with the same
  bits.
- Checked against mimir's portable kernels bit for bit: `exp2`, `log2`,
  `sin`, `fmod` and `max` on 4 million inputs each, 1 million uniform and
  normal numbers each, and 16 functions with their gradients. 400 random
  graphs give the same bits fused as computed one operation at a time.
- Handles are checked: one that was released, or belongs to another
  engine, is an error. So is reading memory written over since. A memory
  limit is enforced before a run starts.
- Not in the lazy graph yet: convolutions, pooling, fused attention,
  scans, sorts and half precision, which come with the CPU backend of
  step E3. The tape has all but the last.
- On 4 cores, a training step of a 784-256-10 MLP (batch 128, AdamW)
  spends about 21 µs building, differentiating and replaying its graph,
  small kernels included, where mimir spends 187 µs outside its kernels.
  The whole step takes 1.7 ms against mimir's 1.0 ms: the matrix product
  is not yet at the speed of mimir's assembly.

## Unreleased: half precision and quantized weights (mimir engine port, step E1)

- `tensor::Bf16` and `tensor::F16`, the half-precision storage types,
  with `tensor::half::{to_bf16, from_bf16, to_f16, from_f16}` for
  slices: values round to nearest, ties to even, as mimir's.
- `tensor::quant`: ggml's block-quantized types `Q8_0`, `Q4_K` and
  `Q6_K` (`QType`), with `quantize` (ggml's reference quantizers),
  `dequantize`, `dequantize_at`, the `QMatrix` weight matrix and
  `qmatmul`, the product `x · Wᵀ` in integer arithmetic as llama.cpp
  and mimir compute it.
- Bit for bit the same as mimir: conversions, quantized bytes, decoded
  values and products are checked against hashes computed by mimir's
  own Go code (37 cases, plus 4 million conversions).
- AVX2 kernels for single rows and AVX-512 VNNI kernels for tiles of
  sixteen rows, chosen at run time, with a portable fallback; every
  kernel gives the same bits.
- First `unsafe` in the crate, confined to `tensor::qkernel`: loading
  SIMD vectors from fixed-size array references and calling the kernels
  after the CPU check. The crate root now denies `unsafe` instead of
  forbidding it, so that such modules can opt in one by one.
- On 4 cores against mimir's assembly (2048 × 2048 weights): a 64-row
  Q8_0 product takes 2.6 ms (mimir 3.6 ms), Q4_K 1.4 ms (mimir 1.0 ms),
  Q6_K 1.7 ms (mimir 1.2 ms); a single row takes 154, 95 and 106 µs
  (mimir 113, 78 and 121 µs). No call allocates after the first.

## Unreleased: more layers and graph networks (mimir parity, step 2d)

- `nn::Conv1dLayer`, `ConvTranspose1dLayer` and `Conv3dLayer`.
- `nn::GroupNorm` (with or without an affine part) and `nn::Upsample`
  (nearest, by an integer factor).
- `nn::Lora`: a frozen base `Linear` plus a trainable low-rank update,
  with `merge` to fold it back in.
- Graph neural networks: `nn::Graph` (edge lists with self loops and
  degree coefficients computed once), `GcnConv`, `SageConv` (mean) and
  `GatConv` (multi-head, concatenated or averaged), as PyTorch
  Geometric. Built on two new tape operations, `Tape::aggregate` and
  `Tape::segment_sum`, which group edges by node once and then run in
  parallel over nodes with no atomics.
- Stacked RNN, LSTM and GRU layers take dropout between layers
  (`with_layer_dropout`).
- GroupNorm, Upsample, GCN, GraphSAGE, GAT and LoRA match PyTorch 2.16
  to 1e−12. A GCN plus GAT training step on 100k nodes and 1M edges
  takes 350 ms and allocates nothing after the first.

## Unreleased: derivative and function transforms (mimir parity, step 2c)

- `tensor::Dual`, a dual number that is a `Float`: a `Tape<Dual<F>>`
  runs every operation with tangents, giving forward mode and, through
  `backward`, forward over reverse. Operations that compute through
  `f64` (linear algebra, FFTs, `cumsum`, `logcumsumexp`, `var`, `fmod`,
  `digamma`, batch norm, the samplers) return an error on duals rather
  than drop the tangent; `exp2`, `log2`, `lgamma` and `erfinv` carry it.
- `tensor::vjp`, `jvp`, `jacobian` (reverse mode, a backward pass per
  row), `jacobian_fwd` (forward mode, a run per column), `hessian` and
  `hvp` (forward over reverse), as `torch.autograd.functional` and JAX.
- `Tape::backward_with` (a seeded backward pass, `y.backward(seed)`),
  `clear_grads` and `requires_grad`.
- `Tape::checkpoint`: runs a function on a scratch tape and again for
  the gradient, keeping only its output (`torch.utils.checkpoint`).
- `Tape::vmap` and `Tape::scan` (forward or reverse), mimir's `VMap` and
  `Scan`, with gradients through every step.
- Jacobian, JVP, VJP, Hessian and HVP match PyTorch 2.16 to 1e−12;
  checkpointed, mapped and scanned training steps allocate nothing after
  the first.

## Unreleased: linear algebra and Fourier transforms on the tape (mimir parity, step 2b)

- Batched linear algebra with gradients, as `torch.linalg`: `solve`
  (broadcasting, vector right-hand sides), `triangular_solve`, `cholesky`,
  `inv`, `det`, `slogdet`, `qr` (LAPACK's signs), `eigh` and `svd`
  (reduced). Factorizations run in `f64` whatever the element type, one
  matrix per thread: Householder QR, tridiagonal QL for `eigh` and
  Golub–Kahan for `svd`. Eigenvectors and singular vectors follow mimir's
  sign rule (the first element at least half the largest is positive).
- Singular, non-square, not positive definite and non-finite input is an
  error or NaN, never a panic or a hang.
- `fft`, `ifft`, `rfft` and `irfft` with gradients, as `torch.fft`
  (complex values as a trailing dimension of 2, unnormalized forward,
  `1/n` inverse): powers of two by radix-2, any other length by
  Bluestein's algorithm, `O(n log n)` for every length.
- Every value and gradient matches PyTorch 2.16 in `f64` to 1e−12;
  training steps through them allocate nothing after the first. A batch
  of 16 matrices of 128 × 128 solves, takes `eigh` and `svd` forward and
  backward in 72 ms.

## Unreleased: more tensor operations (mimir parity, step 2a)

- Indexing on the tape: `gather`, `scatter`, `scatter_add`, `slice`,
  `slice_scatter`, `pad`, `flip`, `unfold`, `stack`, `split`, `squeeze`,
  `unsqueeze` and `flatten`, with PyTorch's rules (the last of repeated
  scatter positions lands; indices are whole numbers held as values and
  checked, so a bad one is an error).
- Ordering: `sort`, `argsort` and `topk` (stable, NaN above every number,
  −0 equal to +0), `argmax` (first on a tie, NaN largest) and `cummax`;
  the values' gradients flow back to their positions.
- Running and reducing: `cumsum` (added in `f64`), `logcumsumexp` (no
  overflow, no NaN gradient from leading −∞), `var` (sample variance) and
  `min`.
- `where_`, `fmod` and the comparisons `equal`, `less` and `greater`.
- New element-wise functions: `exp2`, `log2`, `lgamma`, `digamma` and
  `erfinv`, with gradients (digamma's from a new `special::trigamma`,
  within 4e−15 of mpmath).
- `conv1d`, `conv_transpose1d` (`Conv1d` settings) and `conv3d` (`Conv3d`
  settings), with groups, stride, padding and dilation.
- `rand_gamma` (Gamma samples with the implicit reparameterization
  gradient, within 2e−13 of mpmath) and `rand_poisson`.
- Every value and gradient matches PyTorch 2.16 in `f64` to 1e−12, and a
  training step through all of them allocates nothing after the first.

## Unreleased: missing values, categories and XGBoost models in trees (mimir parity)

- Trees, forests and boosting read NaN as a missing value: each split
  sends missing values to the side that suits the training rows best (a
  feature with missing values keeps one bin code for them), as XGBoost and
  LightGBM do. Prediction takes NaN too; ±∞ is still refused. Boosting
  with missing values matches XGBoost 3.4's `hist` trees to 2e-5.
- `Category` and `categorical(&[...])` on every tree builder: a column of
  codes `0..=254` or a run of one-hot columns is split on a *set* of its
  categories (categories ordered by mean, class share or gradient over
  smoothed Hessian, every cut of that order tried), which for one output
  is the best of all sets (Fisher 1958). Unseen codes go with the
  categories left out.
- `colsample_bylevel` on boosting: each depth draws its features once.
- `load_xgboost`, `FittedGradientBoostingRegressor::from_xgboost` and
  `FittedGradientBoostingClassifier::from_xgboost`: models XGBoost saved
  as JSON or UBJSON (gbtree and dart; squared, absolute, quantile,
  pseudo-Huber, Poisson, Tweedie, Gamma, logistic and softmax objectives;
  category splits; parallel trees) predict as XGBoost's `predict` does,
  thresholds placed so every `f64` follows its `f32` rounding.
- `xgboost_params`: an XGBoost params dict, as JSON, sets up the
  matching booster; parameters that would change the model are refused.
- `GradientBoostingClassifier::n_classes` and `n_rounds` setters.

## Unreleased: models fit on shares of the rows (mimir PRs 60 and 61)

- `GradientBoostingRegressor::fit_shared` and
  `GradientBoostingClassifier::fit_shared`: several processes boost one
  model together, each from its own share of the rows, as XGBoost and
  LightGBM train across machines. A `Group` trait (`rank`, `size`, an
  in-place `sum`) carries the sums over whatever links the members:
  member 0's bin cuts go to all, the base score, classes, node counts,
  histograms and early-stopping loss are the group's, and columns are
  drawn from a stream every member shares. Every member gets the same
  model; a group of one is bit for bit a plain fit, and two or four
  members match one process to 1e-9. Quantile and absolute-error losses
  are refused; a failed sum ends the fit with its error.
- `merge` on `FittedRandomForestRegressor`/`Classifier`,
  `FittedGradientBoostingRegressor`/`Classifier`, `FittedLinearRegression`
  and `FittedLogisticRegression`: one model answering with the weighted
  mean of models fit on separate shares (forests: all trees, each model's
  scaled; boosting: the mean raw score; linear: the mean weights).
- Trees: the open nodes' histograms are capped at 64 MiB; past it a node
  builds its histograms from its rows, so a forest's deep trees never
  hold more than the table. A tight budget grows the identical tree.

## Unreleased: looma 0.3 and multi-core resampling

- looma upgraded from 0.2 to 0.3 (still dependency-free; no code changes
  were needed).
- `resampling::Looma` runs the `_par` bootstrap and permutation functions
  on looma's global pool, and `resampling::Parallel` is implemented for any
  `looma::ThreadPool`. Results stay bit-identical to the single-threaded
  functions, and warmed-up calls never allocate.

## Unreleased: large language models (phase 9e)

- `llm::LlmConfig`: decoder-only transformers of the Llama family, with
  grouped-query attention, RoPE on halves or interleaved pairs (partial
  and linearly scaled), and the options of Qwen 2 (query, key and value
  biases), Qwen 3 (per-head norms) and Gemma 2/3 (scaled embeddings,
  tanh-GELU, post-norms, sliding-window local layers with their own RoPE
  base, soft-capped scores and logits). `param_count` gives Llama 2 7B's
  6 738 415 616 and Llama 3 8B's 8 030 261 248.
- `Llm`: weights as tape parameters; `logits`, `hidden`, `head`, `loss`
  (causal LM with per-token learn masks, only learned positions through
  the head) and `score`. Logits of Llama, Qwen 2 and Gemma configurations
  match an independent numpy implementation of Hugging Face's forward
  pass to 1e-12; gradients match finite differences.
- `Decoder`: token-by-token generation with key and value caches, reading
  the tape's weights, column-parallel matrix-vector products, no
  allocation per token; matches the full forward pass to 1e-12. A 40M
  parameter model decodes about 60 tokens/s on 4 cores.
- `Sampler`: greedy, temperature, top-k (heap) and top-p sampling,
  seeded, allocation-free after its first draw; draws follow the kept
  softmax.
- LoRA: `add_lora` (rank, alpha, targets, base frozen), `adapters`,
  `save_adapters` / `load_adapters` and `merge_lora`. `nn::checkpoint`
  gains `save_params` / `load_params` for any set of parameters.

## Unreleased: reinforcement learning (phase 9d)

- `rl`: an `Env` trait that writes observations into the caller's buffer,
  `Policy`, `evaluate`, Gymnasium's CartPole-v1 (checked step by step
  against its equations) and mimir's Chain.
- `Ppo` / `train_ppo`: PPO with GAE, clipped surrogate, value loss,
  optional entropy bonus and Stable Baselines3's defaults; balances
  CartPole (≥ 300 of 500 steps) after 40 000 steps.
- `Dqn` / `train_dqn`: deep Q-learning with replay, double-Q targets, a
  target network, Huber loss and gradient clipping; walks the chain to
  its far reward.
- Offline: `Log`, `Episode`, `record`, `Log::split`, `fitted_q`
  (fitted Q-iteration on boosted trees with batch-constrained support) and
  `Q::estimate` (weighted doubly robust off-policy evaluation with fitted
  Q evaluation and a bootstrap range); on mimir's customer simulation the
  estimate lands within 4% of the simulated truth.
- Agents act and train without allocating per step.

## Unreleased: audio (phase 9c)

- `audio::fft`: complex and real FFTs of any length (mixed radix 2, 3, 4,
  5 and small primes; Bluestein for large prime factors), in place with
  caller scratch, matching a direct DFT to 1e-13 relative. A 400-point
  transform takes 3.1 µs.
- `audio::Clip`: WAV reading (8/16/24/32-bit integer, 32/64-bit float,
  extensible headers, multi-channel averaged; byte-identical to scipy's
  files, and fuzzed: malformed files give errors), 16-bit writing,
  band-limited resampling (mimir's windowed sinc, parallel, trig by
  rotation: 10 s at 44.1 kHz to 16 kHz in 19 ms) and centred fitting.
- `Spectrogram`, `filterbank`, `MelSpectrogram` and `Mfcc` matching numpy
  re-implementations of torchaudio to 1e-9 (filters to 1e-13); a minute
  of 16 kHz audio becomes log mels in 11 ms.
- `AudioClassifier`: mimir's four-block CNN on per-clip normalized log
  mels (4 691 274 parameters at width 1) with head replacement.
- Everything above allocates nothing once warm, training steps included.

## Unreleased: text (phase 9b)

- `text::Tokenizer`: BERT's WordPiece tokenizer, cased or uncased, with
  Unicode 15.1 tables for punctuation, controls, whitespace and accent
  stripping (NFD) and CJK splitting. It gives the same words, tokens and
  ids as Hugging Face's `BertTokenizer` on every reference case (accents,
  ligatures, Hangul, emoji, controls, over-long words). It streams with no
  allocation once warm: 10 000 texts in 12.9 ms on one core, 3.2 ms with
  `encode_batch` on four.
- `text::build_vocab` (mimir's `BuildVocab`) and `text::Bert`: word,
  position and segment embeddings, post-norm GELU encoder layers with
  padding masked from attention, a tanh pooler and a classifier head;
  `BertConfig::{BASE, MINI, TINY}` (BERT-base: 109 482 240 parameters).
- nn: `MultiheadAttention::attend_masked` and
  `TransformerBlock::forward_masked` hide chosen keys.

## Unreleased: vision (phase 9a)

- `vision`: ResNet-18/34/50 (v1.5), MobileNetV2 and the Vision
  Transformer with torchvision's parameter counts (11 689 512,
  21 797 672, 25 557 032, 3 504 872, 86 567 656), U-Net, and a
  CenterNet-style detector with targets, loss and peak decoding; a
  `Model` trait for features and head replacement (transfer learning).
- Boxes: IoU, class-aware NMS, generalized-IoU loss on the tape, COCO-rule
  mean average precision, mean IoU and per-pixel arg-max for segmentation.
- Tensors: grouped and depthwise convolutions (`Conv2d::groups`),
  `conv_transpose2d`, a fused `batch_norm` (one pass forward, one
  backward; seven times faster than composing it), parallel im2col and
  col2im, and convolution gradients as register-blocked products.
  ResNet-18 forward and backward on 32 pictures of 32×32: 4.4 s → 2.1 s.
- nn: `ConvTranspose2dLayer`, grouped `Conv2dLayer`, `Activation::Relu6`,
  `TransformerBlock::eps`.

## Unreleased: neural networks (phase 8)

- `nn`: a `Module` trait and layers on the tape: `Linear`, `Conv2dLayer`,
  `Embedding`, `LayerNorm`, `RmsNorm`, `BatchNorm` (running statistics),
  `Dropout`, `Activation` (including flatten and pooling) and
  `Sequential`; `Recurrent` RNN, LSTM and GRU layers (stacked, batch
  first); `MultiheadAttention` (self, cross, causal) and
  `TransformerBlock` (post- or pre-norm). Initialization follows PyTorch.
- `nn::loss`: cross-entropy (label smoothing), NLL, BCE and BCE with
  logits, MSE, L1, Huber, smooth L1, KL (batch mean), Poisson and
  Gaussian NLL, hinge, sigmoid focal, margin ranking, triplet, cosine
  embedding and dice.
- `nn::optim`: SGD (momentum, dampening, Nesterov), Adam, AdamW, RMSprop,
  Adagrad, Adadelta, Adamax, NAdam, RAdam and Lion, with weight decay and
  global-norm gradient clipping, matching PyTorch's update rules to 1e-12
  over 30 steps; large parameters update on all cores. Schedules: step
  decay, cosine, warm-up, exponential, polynomial, one-cycle (mimir's
  formulas).
- `nn::checkpoint`: save and load parameters; every header field is
  checked against the network before any value is read.
- `Tape::input_rows` (mini-batches gathered into pooled buffers) and
  `Tape::input_fn`; element-wise kernels are now compiled per operation.
  A full training step with batch norm, dropout, an LSTM, a transformer
  block and AdamW allocates nothing after the first.

## Unreleased: tensors and autograd (phase 7)

- `tensor::{Tensor, Tape, Var}`: dense `f32`/`f64` tensors (up to 6
  dimensions) and reverse-mode differentiation. Operations broadcast like
  NumPy: element-wise math and activations, batched `matmul`, sum, mean,
  max, logsumexp, softmax, log-softmax, reshape, permute, expand, narrow,
  cat, `index_select`, fused `cross_entropy`, `layer_norm`, `conv2d`
  (stride, padding, dilation), max and average pooling.
- Parameters persist across `Tape::reset`; every other buffer goes to a
  pool, so a fixed-shape training step allocates nothing after the first.
- Matrix products use 4-row register blocking and cache blocking; tall
  products in the backward pass split rows into fixed blocks. Results are
  bit-identical on any thread count.

## Unreleased: distributions (phase 6)

- `Laplace` (continuous) and `Bernoulli`, `Categorical` (discrete) on the
  shared `Continuous` / `Discrete` API, with maximum-likelihood fits.
- `Dirichlet` and `MultivariateNormal`: densities, entropy, moments,
  allocation-free draws, a parallel `ln_pdf_rows`, and an MLE fit for
  the multivariate normal.
- `KlDivergence`: closed-form KL for Normal, MVN, Bernoulli, categorical,
  Uniform, Exponential, Laplace, Gamma, Beta, Dirichlet and Poisson,
  written so that nearly equal distributions keep full relative
  precision; checked against 60-digit mpmath values.

## Unreleased: AutoML (phase 5)

- `automl::AutoMl`: searches boosted trees, random forests, logistic or
  ridge regression, RBF SVMs (up to 10 000 rows), k-NN (up to 50 000
  rows) and Gaussian naive Bayes, scored by cross-validated log loss or
  RMSE (a held-out fifth past 20 000 rows), with a time budget, and
  fits the winner to every row.
- `AutoMl::stack(n)`: greedy ensemble selection over the best `n`
  candidates' out-of-fold answers, kept when 0.5% better.

## Unreleased: forecasting (phase 5)

- `forecast::HoltWinters`: damped-trend smoothing with an additive
  season. Its tuning reaches an SSE no worse than mimir's on the same
  series.
- `forecast::Croston`: SBA and TSB intermittent-demand forecasts,
  matching mimir's method and parameters.
- `forecast::GlobalForecaster`: one boosted model over many series, with
  lags, season and known-ahead inputs, early stopping, and
  allocation-free recursive forecasts.
- `forecast::{Event, event_columns, civil_day}`: holiday and sale windows
  (Lebaran, Harbolnas, annual dates) as inputs.
- `forecast::Hierarchy`: sums and reconciliation (bottom-up, OLS,
  structural WLS, MinT), checked against the dense projection.

## Unreleased: recommendations and association rules (phase 5)

- `recommend::Als`: alternating least squares for implicit feedback
  (Hu, Koren and Volinsky) or ratings (weighted-λ). Allocation-free
  `recommend_into` and `similar_into`, plus `hit_rate`. 1M events in
  4.2 s.
- `rules::Apriori`: frequent itemsets and single-consequent rules with
  support, confidence and lift. 1M baskets in 0.16 s.

## Unreleased: survival analysis (phase 5)

- `survival::KaplanMeier` with Greenwood variance and log-log confidence
  bands, quantiles and the median.
- `survival::concordance_index`: Harrell's C in `O(n log n)` with exact
  counts.
- `survival::CoxPh`: Efron ties, optional L2 penalty, hazard ratios,
  standard errors, Wald p-values, the cumulative baseline hazard and
  per-row survival curves. It matches lifelines to 1e-12 and fits 1M
  rows × 20 columns in 1.4 s.
- `survival::RandomSurvivalForest`: log-rank splits, Nelson–Aalen
  leaves, mortality risk scores, cumulative hazard and survival curves,
  and out-of-bag concordance.

## Unreleased: machine learning, phase 4 (support vector machines)

- `Svc` and `Svr` with `Kernel::{Linear, Rbf, Poly, Sigmoid}` and
  `Gamma::{Scale, Auto, Value}`: libsvm's SMO (second-order working
  sets, kernel-row cache, parallel gradient updates), one-vs-one voting,
  `class_weight`, scikit-learn's `dual_coef_`, `support_` and
  `intercept_`.
- `LinearSvc` (hinge or squared hinge, one-vs-rest) with a primal Newton
  solver and liblinear's dual coordinate descent with shrinking.
- `Svc::probability(true)`: libsvm's Platt scaling (5-fold
  cross-validated decision values) and pairwise coupling, through
  `PredictProba`; held-out log loss within 0.01 of scikit-learn's.

## Unreleased: machine learning, phase 3 (unsupervised)

- `Pca` (fixed count, all, or a variance fraction; whitening;
  `inverse_transform`), with scikit-learn's component signs.
- `GaussianMixture` with `CovarianceType::{Full, Tied, Diag, Spherical}`:
  EM from k-means, `reg_covar`, `n_init`, `predict_proba`,
  `score_samples`, BIC and AIC.
- `Dbscan` and `LocalOutlierFactor` (training scores, `contamination`,
  novelty scoring), on a new k-d tree for any Minkowski distance.
- `AgglomerativeClustering` with Ward, complete, average and single
  linkage, returning SciPy-style merges.
- `metrics::{silhouette_samples_into, silhouette_score,
  calinski_harabasz, davies_bouldin}`.

## Unreleased: machine learning, phase 2 (trees)

- `DecisionTreeClassifier` (Gini or entropy) and `DecisionTreeRegressor`
  (squared error): CART with `max_depth`, `max_leaves` (best-first growth),
  `min_samples_split`, `min_samples_leaf`, `min_impurity_decrease`,
  `max_features`, `max_bins`. With at most `max_bins` distinct values per
  feature the trees are exactly scikit-learn's, thresholds included.
- `RandomForestClassifier` and `RandomForestRegressor`: bootstrap samples,
  per-split feature sampling (`MaxFeatures`), trees grown in parallel on
  per-tree random streams.
- `GradientBoostingRegressor` (`Loss::{SquaredError, AbsoluteError,
  Quantile, Poisson, Gamma, Tweedie}`) and `GradientBoostingClassifier`
  (logistic or softmax): XGBoost's second-order split gain and leaf values
  with `lambda`, `alpha`, `gamma`, `min_child_weight`, `max_delta_step`,
  `subsample`, `colsample_bytree`, `colsample_bynode`, monotone constraints,
  `pos_weight` and early stopping on a validation set.
- `IsolationForest`: scikit-learn's `score_samples`, `decision_function`
  and `contamination`.
- All of them report feature importances and predict without allocating in
  their `*_into` forms; fits are bit-identical on any number of threads.

## Unreleased: machine learning, phase 1

### New modules

- `ml`: `LinearRegression` (OLS, Ridge, Lasso, Elastic Net), `LogisticRegression`
  (binary and multinomial, L1/L2, `Solver::{Auto, Newton, ProximalGradient}`),
  `GaussianNb`, `MultinomialNb`, `BernoulliNb`, `KnnClassifier`, `KnnRegressor`
  (Euclidean, Manhattan, Chebyshev, Minkowski; uniform or distance weights),
  `KMeans` (greedy k-means++, Hamerly-accelerated Lloyd, `n_init`). Traits
  `Predict`, `PredictProba`, `Transform`, each with an allocation-free
  `*_into` form.
- `metrics`: accuracy, confusion matrix, precision/recall/F1 with binary,
  macro, micro and weighted averages, log loss, ROC AUC, MAE, MSE, RMSE, R².
- `preprocessing`: `StandardScaler`, `MinMaxScaler`, `train_test_split`,
  `k_fold`, `stratified_k_fold`, `take_rows`.

### Dependency and toolchain

- ferrostat now depends on [looma](https://crates.io/crates/looma) 0.2 (the
  one approved dependency) for multi-core loops, which raises the minimum
  Rust version to 1.100.

## Unreleased: more hypothesis tests

### New tests (`hypothesis`)

| Test | Function | SciPy / statsmodels |
|---|---|---|
| Two-way ANOVA, Type I, II and III, with or without interaction, unbalanced | `anova_twoway` | `anova_lm(ols("y ~ C(a) * C(b)"))`; Type III with `C(a, Sum) * C(b, Sum)` |
| Tukey HSD, Games–Howell, simultaneous intervals | `tukey_hsd`, `TukeyPair::confidence_interval` | `tukey_hsd` |
| McNemar (exact binomial, χ², corrected χ²) | `mcnemar` | statsmodels `mcnemar` |
| Fisher's exact test for r×c tables (Freeman–Halton) | `fisher_exact_rxc` | `fisher_exact(table, method=PermutationMethod())` |
| Kruskal–Wallis H | `kruskal` | `kruskal` |
| Friedman | `friedmanchisquare` | `friedmanchisquare` |
| Fisher's exact test (2×2) | `fisher_exact` | `fisher_exact` |
| Conditional and sample odds ratio, exact and Woolf intervals | `odds_ratio`, `OddsRatio::confidence_interval` | `contingency.odds_ratio` |
| Exact binomial test, Clopper–Pearson / Wilson intervals | `binomtest`, `BinomTest::proportion_ci` | `binomtest` |
| Anderson–Darling (normal, exponential, logistic, Gumbel) | `anderson` | `anderson(method="interpolate")` |
| D'Agostino skewness, kurtosis and omnibus tests; Jarque–Bera | `skewtest`, `kurtosistest`, `normaltest`, `jarque_bera` | same |
| Bartlett, Levene / Brown–Forsythe, Fligner–Killeen | `bartlett`, `levene`, `fligner` | same |
| Bonferroni, Holm, Benjamini–Hochberg, Benjamini–Yekutieli | `adjust_pvalues` | `false_discovery_control`, `multipletests` |

- Exact Fisher and conditional odds-ratio probabilities are built from term
  ratios around the mode with a separate binary exponent, so p-values far
  below `1e-300` keep their relative precision; no `ln Γ` differences on
  tables up to millions of counts.
- Kruskal–Wallis and Friedman compute `Σ nᵢ(R̄ᵢ − R̄)²` instead of SciPy's
  `Σ Rᵢ²/nᵢ − 3(N+1)`, which cancels when the groups barely differ.
- Two-way ANOVA sums of squares are distances between nested fits on
  cell means (never differences of residual sums), on data shifted by its
  first value: a design at `10⁶ ± 0.01` keeps 12+ digits where statsmodels
  keeps about 7.
- The logistic and Gumbel fits for Anderson–Darling are solved to machine
  precision (SciPy stops its logistic fit at `1e-5`).
- New distribution `distributions::StudentizedRange` (cdf, sf, pdf, ppf,
  isf) for Tukey's test. Both integrals use the trapezoidal rule with step
  halving, which converges exponentially for these analytic integrands; the
  upper tail is integrated directly in a form that does not cancel, so
  `sf(40; 4, 60) = 1.3e-35` is right where SciPy returns `2e-15`. One
  p-value takes 2–5 ms (SciPy: 4–20 ms), a quantile about 40 ms.
- `fisher_exact_rxc` enumerates every table with the observed margins
  depth-first, carrying `Π 1/nᵢⱼ!` as an exactly scaled mantissa and
  exponent and summing with compensation: results match exact rational
  arithmetic to the last digit, at about 30 ns per table.
- Type III sums of squares use Yates' weighted squares of means, again
  free of residual-sum differences.
- Every new test has a `*_with(…, &mut Workspace)` form where it needs
  scratch, and none allocates once the workspace has grown.

### Tests

- `tests/hypothesis_extra.rs` checks all of the above against 512-bit
  references from a new `gen_reference` mode, `hypothesis_extra`
  (pure Rust, no Python); hostile-input and zero-allocation tests cover
  every new function.
- `tests/hypothesis_more.rs` does the same for the studentized range,
  Tukey HSD, McNemar, r×c Fisher and Type III, from the `hypothesis_more`
  mode. Its studentized-range values are nested 24-point Gauss–Legendre
  integrals at 128 bits (a different method from the library's), and
  rerunning with every panel halved (`REFINE=1`) reproduces those tables digit for digit.

## Unreleased: high precision

### Arbitrary precision (`bigfloat` feature, off by default, pure std)

- `ferrostat::bigfloat::BigFloat<L>` (aliases `F128`, `F256`, `F512`,
  `F1024`): a stack-only, `Copy` binary float with a `64·L`-bit
  significand. `+ − × ÷` and `f64` conversions are correctly rounded;
  `sqrt`, `exp`, `ln`, `pow`, trigonometric and hyperbolic functions,
  parsing and `Display`.
- `bigfloat::special`: gamma, ln_gamma, digamma, trigamma, beta, ln_beta,
  regularized incomplete gamma and beta, erf, erfc and their inverses, at
  the chosen precision.

### No more Python

- The reference tables in `tests/reference/` are generated by
  `examples/gen_reference` from 512-bit `BigFloat` arithmetic instead of
  NumPy/SciPy/mpmath scripts. The new values follow the same definitions;
  where they differ from the old tables, the old ones carried SciPy's own
  `f64` error. This includes the resampling tables (bootstrap intervals and
  permutation p-values), which agree with SciPy to 4e-15, and the
  hypothesis-test tables, which agree with SciPy to 7e-12 or better (SciPy's
  own rounding) except for p-values below 1e-15.

### More accurate `f64` results

| Function | Worst error before | After |
|---|---|---|
| `variance`, `std_dev`, `Moments`, `OnlineStats::extend_from_slice` | 404 ulp | 0.7 ulp |
| `covariance` | 8e9 ulp | 1.8 ulp |
| `pearson` / `correlation` | 3e11 ulp | 1.2 ulp |
| `Normal::cdf` / `sf` far tail | 2 000 ulp | 2.1 ulp |
| `Matrix::solve` (random 80×80) | 11 600 ulp | 0.5 ulp |
| `Matrix::solve` (condition ≈ 1e8) | 1.5e7 ulp | 0.5 ulp |

The mean is now held as a double-double for the deviation passes, sums are
blocked and compensated, and `Matrix::solve` iteratively refines its
solution with residuals in twice the working precision. New:
`Lu::solve_refined` and `Cholesky::solve_refined` (same refinement for a
factorization you keep); `Lu::solve` and `Cholesky::solve` stay plain and
fast. `examples/ulp_report` measures all of this against `BigFloat`.

Speed: `mean` and `variance` got faster (0.6–0.8×), skewness and kurtosis
about 12% slower, covariance and correlation unchanged; `Matrix::solve`
costs 1.5× at n = 100 (2.7× at n = 10) for the refinement.

## Unreleased: hypothesis tests

- New `hypothesis` module matching `scipy.stats`: `ttest_1samp`,
  `ttest_ind` (Student and Welch), `ttest_rel` with
  `TTest::confidence_interval`; `f_oneway`; `chisquare`,
  `chi2_contingency`, `expected_freq`; `mannwhitneyu`; `wilcoxon`,
  `wilcoxon_paired`; `ks_1samp`, `ks_2samp`; `shapiro`. Each takes an
  `Alternative` where it has a direction and, for rank and KS tests, a
  `Method` (`Auto` follows SciPy's rules for exact versus asymptotic
  p-values).
- Null distributions `kolmogorov_smirnov_sf` (SciPy's `kstwo`),
  `smirnov_sf` (`ksone`) and `kolmogorov_sf` (`kstwobign`).
- `ferrostat::Alternative` (two-sided, less, greater), shared with
  resampling.
- t-tests, ANOVA and `chisquare` never allocate. Rank, KS, Shapiro–Wilk
  and contingency tests use stack scratch up to 512 values and have
  `*_with` forms taking a reusable `Workspace`, so repeated tests never
  allocate. Exact Mann–Whitney and Wilcoxon p-values build only the tail
  of the null distribution they need.

## Unreleased: resampling

### Added

- `resampling` module, following `scipy.stats.bootstrap` and
  `scipy.stats.permutation_test`:
  - `bootstrap`, `bootstrap_two_sample`, `bootstrap_paired`: percentile,
    basic and BCa intervals, two-sided or one-sided, with the standard
    error and the bootstrap distribution. The statistic is any closure.
  - `permutation_test_two_sample`, `permutation_test_paired` (sign flips),
    `permutation_test_correlation`: exact enumeration when the number of
    rearrangements fits in `n_resamples`, otherwise random, with SciPy's
    p-value rules (`(k + 1)/(n + 1)` and a relative tie tolerance).
  - `jackknife`: bias and standard error.
  - `Workspace`: reusable buffers; once sized, no call allocates.
  - `_par` twins of every bootstrap and random permutation test, run on any
    thread pool through the `Parallel` trait (ferrostat ships only the
    single-threaded `Serial`). Results are bit-identical to the serial
    functions at any thread count, and warmed-up calls never allocate.
- `Rng::stream(key, index)`: an independent generator per numbered task.
  Resample `i` always uses stream `i`, so results are reproducible and
  will stay bit-identical when resamples run in parallel.
- `Alternative` (crate root), shared by resampling and hypothesis tests.

## Unreleased: performance and robustness pass

### Breaking changes

- `StatError` is now `Copy + Eq + Hash` and `#[non_exhaustive]` (match it
  with a wildcard arm). `StatError::InvalidParameter` holds a
  `&'static str` instead of a `String`, so building an error never
  allocates.
- `Qr::new` on a matrix with fewer rows than columns now fails with
  `NotEnoughData { needed: cols, got: rows }` instead of `InvalidParameter`.
- `Rng::sample_indices(n, k)` with `k > n` now fails with
  `NotEnoughData { needed: k, got: n }`.
- `histogram` with an automatic rule (Sturges, Scott, Freedman–Diaconis)
  fails if the rule asks for more than `MAX_AUTO_BINS` (2²⁴) bins, and any
  rule fails cleanly instead of aborting if the bins cannot be allocated.
- Minimum supported Rust version is now 1.88.

### New allocation-free APIs

| Function | What it does |
|---|---|
| `quantile_in_place`, `quantiles_in_place`, `median_in_place`, `describe_in_place` | Work on a caller-owned buffer by reordering it (`O(n)` selection), no copy |
| `quantile_sorted`, `quantiles_sorted`, `median_sorted` | `O(1)` on data already sorted |
| `zscores_into`, `rank_into` | Write into a caller-provided slice |
| `OnlineStats::extend_from_slice` | Adds a whole batch at kernel speed, all-or-nothing on NaN |
| `Matrix::try_zeros` | Fallible allocation for sizes from untrusted input |

### Faster

- Reductions (mean, variance, moments, skewness, kurtosis, covariance,
  Pearson, weighted/geometric means) run fused multi-lane kernels with NaN
  detected inside the pass. None of them allocate any more.
- Median, quantiles, IQR, MAD and trimmed mean use `O(n)` partial selection
  instead of a full sort; copies of up to 512 values use the stack.
- `describe` does four passes plus selection instead of a sort and about a
  dozen passes.
- `kendall_tau` uses Knight's `O(n log n)` algorithm instead of `O(n²)`.
- `histogram` locates equal-width bins arithmetically.
- `dot`, LU, Cholesky and the Gram matrix run on contiguous rows.

### Fixed

- Quantile interpolation no longer overflows to `inf` when the two order
  statistics span more than `f64::MAX` (for example `-1e308` and `1e308`).
- The median and quantiles of equal subnormal values are returned exactly
  (halving each value used to underflow to 0).
- `mean` of data containing `inf` now returns `±inf` (or NaN for
  `inf − inf`) instead of always NaN.
- `Matrix::from_vec` checks `rows * cols` for overflow.
- Distributions and KDE (merged from the Python-parity work), found by the
  new hostile-input tests:
  - `Poisson` sampling no longer loops forever for `λ` above 2⁶⁴; means
    above 10¹⁵ use the normal limit.
  - `Binomial::entropy` no longer sums ~10¹¹ terms for huge `n`; variances
    above 10⁹ use the normal limit.
  - `Binomial` sampling no longer overflows (`n + 1`) for `n = u64::MAX`.
  - `Beta` quantiles for small shapes (e.g. `Beta(0.001, 0.001)`) returned
    NaN because the root lay below the smallest `f64`; they now converge.
  - `ln_gamma` and `beta_inc` keep precision for subnormal arguments.
- `quantile_cuts` works on a scratch copy without unchecked indexing and
  fails cleanly if the requested number of cuts cannot be allocated.
- Distribution parameter errors use static messages (no allocation).

### Safety and tooling

- Clippy denies `unwrap`, `expect`, `panic!` and `unreachable!` in library
  code; the `descriptive` module also denies unchecked indexing. The only
  panics left are the documented ones that mirror `std`: `Matrix` indexing
  and the `+ - *` operators (use `get`, `try_add`, `try_sub`, `matmul`).
- `distributions` and `density` also deny unchecked indexing.
- `tests/robustness.rs` feeds every public function (including all
  distributions and KDE kernels) seeded adversarial input
  (NaN, ±∞, −0.0, subnormals, values near `f64::MAX`, heavy ties, lengths
  around the stack threshold) and checks invariants.
- `tests/zero_alloc.rs` uses a counting allocator to prove the hot paths make
  no heap allocations, including distribution pdf/cdf/ppf, sampling into a
  buffer, and KDE evaluation.
- Benchmarks in `benches/` (`cargo bench`), using a small std-only harness so the crate has no third-party dependencies at all.
