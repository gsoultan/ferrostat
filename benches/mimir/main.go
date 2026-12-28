// Command bench trains the models of examples/against_mimir.rs with mimir,
// on the tables that program made. See README.md.
package main

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"slices"
	"strconv"
	"time"

	"github.com/gsoultan/mimir/data"
	"github.com/gsoultan/mimir/linear"
	"github.com/gsoultan/mimir/nn"
	"github.com/gsoultan/mimir/nn/loss"
	"github.com/gsoultan/mimir/optim"
	"github.com/gsoultan/mimir/tabular"
	"github.com/gsoultan/mimir/tensor"
	"github.com/gsoultan/mimir/train"
	"github.com/gsoultan/mimir/tree"
)

type table struct {
	kind     int // 0 for values, 1 for counts, else the classes
	train    tabular.Data
	x, truth []float32
}

func check(err error) {
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func read(path string) table {
	b, err := os.ReadFile(path)
	check(err)
	var head [4]int
	for i := range head {
		head[i] = int(binary.LittleEndian.Uint32(b[4*i:]))
	}
	v := make([]float32, len(b)/4-4)
	for i := range v {
		v[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[16+4*i:]))
	}
	rows, test, d := head[0], head[1], head[2]
	cells := (rows + test) * d
	return table{
		kind:  head[3],
		train: tabular.Data{X: v[: rows*d : rows*d], Features: d, Y: v[cells : cells+rows : cells+rows]},
		x:     v[rows*d : cells],
		truth: v[cells+rows+test:],
	}
}

// report trains repeats times and prints the fastest fit with its error.
func report(name, model string, repeats int, t table, fit func() (tabular.Model, error)) {
	best, sum := math.Inf(1), 0.0
	for range repeats {
		start := time.Now()
		m, err := fit()
		secs := time.Since(start).Seconds()
		check(err)
		best = min(best, secs)
		p := m.Predict(t.x)
		if len(p)*2 == len(t.truth) { // only the second class's probability
			all := make([]float32, 0, len(t.truth))
			for _, v := range p {
				all = append(all, 1-v, v)
			}
			p = all
		}
		if len(p) != len(t.truth) {
			check(fmt.Errorf("%s: %d answers for %d truths", name, len(p), len(t.truth)))
		}
		sum = 0
		for i, v := range p {
			d := float64(v) - float64(t.truth[i])
			sum += d * d
		}
		sum /= float64(len(p))
	}
	fmt.Printf("mimir\t%s\t%s\t%.3f\t%.6f\n", name, model, best, sum)
}

// network is a network for a table, with its inputs and outputs scaled.
type network struct {
	net       *nn.Sequential
	kind, d   int
	mean, dev float64
}

func (n network) Predict(x []float32) []float32 {
	var all []float32
	for rows := range slices.Chunk(x, 10_000*n.d) {
		out := n.net.Forward(tensor.FromSlice(rows, len(rows)/n.d, n.d))
		switch {
		case n.kind == 1:
			out = out.Exp()
		case n.kind > 1:
			out = out.Softmax(-1)
		}
		v, err := out.Data[float32](context.Background())
		check(err)
		all = append(all, v...)
	}
	if n.kind == 0 {
		for i, v := range all {
			all[i] = float32(float64(v)*n.dev + n.mean)
		}
	}
	return all
}

// trainNetwork trains the network of libraries.py with its usual recipe:
// three hidden layers of 256, ten passes with AdamW on a one-cycle rate.
func trainNetwork(ctx context.Context, t table) (tabular.Model, error) {
	const batch, passes, peak = 2048, 10, 4e-3
	d, rows := t.train.Features, len(t.train.Y)
	n := network{kind: t.kind, d: d, dev: 1}
	y := slices.Clone(t.train.Y)
	outputs, lossOf := 1, loss.Func(loss.MSE)
	opts := []data.Option{data.BatchSize(batch), data.Shuffle(1)}
	switch {
	case t.kind == 0:
		for _, v := range y {
			n.mean += float64(v) / float64(rows)
		}
		square := 0.0
		for _, v := range y {
			square += (float64(v) - n.mean) * (float64(v) - n.mean) / float64(rows)
		}
		n.dev = math.Sqrt(square)
		for i, v := range y {
			y[i] = float32((float64(v) - n.mean) / n.dev)
		}
	case t.kind == 1:
		lossOf = loss.PoissonNLL
	default:
		outputs, lossOf = t.kind, loss.CrossEntropy
	}
	target := tensor.FromSlice(y, rows, 1)
	if t.kind > 1 {
		class := make([]int32, rows)
		for i, v := range y {
			class[i] = int32(v)
		}
		target = tensor.FromSlice(class, rows)
	}
	n.net = nn.NewSequential(
		nn.NewLinear(d, 256), nn.SiLU(),
		nn.NewLinear(256, 256), nn.SiLU(),
		nn.NewLinear(256, 256), nn.SiLU(),
		nn.NewLinear(256, outputs))
	set, err := data.FromTensors(tensor.FromSlice(t.train.X, rows, d), target, opts...)
	if err != nil {
		return nil, err
	}
	steps := passes * set.Batches()
	rate := optim.OneCycle(peak, steps, 0.3)
	opt := optim.AdamW(nn.Parameters(n.net), optim.LR(rate(0)), optim.WeightDecay(1e-4))
	return n, train.Fit(ctx, n.net, opt, set,
		train.Loss(lossOf), train.Epochs(passes),
		train.OnBatch(func(b train.Batch) error {
			opt.SetLR(rate((b.Epoch-1)*set.Batches() + b.Index + 1))
			return nil
		}))
}

func main() {
	if len(os.Args) < 2 {
		check(fmt.Errorf("bench DIR [REPEATS] | bench classify DIR [MODEL ...] | bench cost TABLE MODEL"))
	}
	ctx := context.Background()
	if os.Args[1] == "classify" && len(os.Args) > 2 {
		classify(ctx, os.Args[2], os.Args[3:])
		return
	}
	if os.Args[1] == "cost" && len(os.Args) > 3 {
		cost(ctx, os.Args[2], os.Args[3])
		return
	}
	repeats := 3
	if len(os.Args) > 2 {
		n, err := strconv.Atoi(os.Args[2])
		check(err)
		repeats = n
	}
	for _, name := range []string{"friedman", "additive", "interaction", "steps", "heavy_noise",
		"counts", "two_classes", "rare_class", "three_classes"} {
		t := read(os.Args[1] + "/" + name + ".bin")
		task, opts := tabular.Regression, []tree.Option{}
		if t.kind == 1 {
			opts = append(opts, tree.Loss(tree.Poisson()))
		}
		if t.kind > 1 {
			task, opts = tabular.Classification, append(opts, tree.Classes(t.kind))
		}
		boost := append([]tree.Option{tree.Trees(100), tree.LearningRate(0.1), tree.MaxDepth(6)}, opts...)
		report(name, "boosted_trees", repeats, t, func() (tabular.Model, error) {
			return tree.GradientBoosting(ctx, t.train, task, boost...)
		})
		report(name, "neural_net", 1, t, func() (tabular.Model, error) {
			return trainNetwork(ctx, t)
		})
		if name == "friedman" || t.kind > 1 && name != "rare_class" {
			forest := append([]tree.Option{tree.Trees(50), tree.MaxDepth(12)}, opts...)
			report(name, "random_forest", repeats, t, func() (tabular.Model, error) {
				return tree.RandomForest(ctx, t.train, task, forest...)
			})
		}
		if t.kind > 1 && name != "rare_class" {
			report(name, "logistic", repeats, t, func() (tabular.Model, error) {
				return linear.Logistic(ctx, t.train)
			})
		}
	}
}
