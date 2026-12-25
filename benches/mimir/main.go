// Command bench trains the models of examples/against_mimir.rs with mimir,
// on the tables that program made. See README.md.
package main

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"strconv"
	"time"

	"github.com/gsoultan/mimir/linear"
	"github.com/gsoultan/mimir/tabular"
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

func main() {
	if len(os.Args) < 2 {
		check(fmt.Errorf("bench DIR [REPEATS]"))
	}
	repeats := 3
	if len(os.Args) > 2 {
		n, err := strconv.Atoi(os.Args[2])
		check(err)
		repeats = n
	}
	ctx := context.Background()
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
