package main

import (
	"context"
	"fmt"
	"math"
	"slices"
	"time"

	"github.com/gsoultan/mimir/linear"
	"github.com/gsoultan/mimir/neighbors"
	"github.com/gsoultan/mimir/svm"
	"github.com/gsoultan/mimir/tabular"
	"github.com/gsoultan/mimir/tree"
)

func largest(p []float32) int { return slices.Index(p, slices.Max(p)) }

type classifier struct {
	model string
	rows  int // the most to train on
	fit   tabular.Fit
}

// classifiers are those of examples/classify.rs for k classes.
func classifiers(k int) []classifier {
	return []classifier{
		{"logistic", math.MaxInt, func(ctx context.Context, d tabular.Data) (tabular.Model, error) {
			return linear.Logistic(ctx, d)
		}},
		{"random_forest", math.MaxInt, func(ctx context.Context, d tabular.Data) (tabular.Model, error) {
			return tree.RandomForest(ctx, d, tabular.Classification, tree.Classes(k), tree.Trees(50), tree.MaxDepth(12))
		}},
		{"neighbors", 100_000, func(ctx context.Context, d tabular.Data) (tabular.Model, error) {
			return neighbors.Fit(ctx, d, tabular.Classification, neighbors.K(50), neighbors.Raw())
		}},
		{"linear_svm", math.MaxInt, func(ctx context.Context, d tabular.Data) (tabular.Model, error) {
			return svm.Fit(ctx, d, tabular.Classification, svm.Kernel(svm.Linear))
		}},
		{"svm", 20_000, func(ctx context.Context, d tabular.Data) (tabular.Model, error) {
			return svm.Fit(ctx, d, tabular.Classification)
		}},
	}
}

// classify runs the classifiers of examples/classify.rs, and prints what it
// prints.
func classify(ctx context.Context, dir string, wanted []string) {
	const test = 10_000
	for _, name := range []string{"two_classes", "three_classes"} {
		t := read(dir + "/" + name + ".bin")
		k, d := t.kind, t.train.Features
		x, truth := t.x[:test*d], t.truth[:test*k]
		for _, c := range classifiers(k) {
			if len(wanted) > 0 && !slices.Contains(wanted, c.model) {
				continue
			}
			rows := min(c.rows, len(t.train.Y))
			data := tabular.Data{X: t.train.X[:rows*d], Features: d, Y: t.train.Y[:rows]}
			best := math.Inf(1)
			var m tabular.Model
			for range 3 {
				start := time.Now()
				var err error
				m, err = c.fit(ctx, data)
				check(err)
				best = min(best, time.Since(start).Seconds())
			}
			start := time.Now()
			p := m.Predict(x)
			secs := time.Since(start).Seconds()
			if len(p) == test { // only the second class's probability
				all := make([]float32, 0, 2*test)
				for _, v := range p {
					all = append(all, 1-v, v)
				}
				p = all
			}
			sum, wrong := 0.0, 0
			for i, v := range p {
				off := float64(v) - float64(truth[i])
				sum += off * off / float64(len(p))
			}
			for i := range test {
				if largest(p[i*k:(i+1)*k]) != largest(truth[i*k:(i+1)*k]) {
					wrong++
				}
			}
			fmt.Printf("mimir\t%s\t%s\t%d\t%.3f\t%.3f\t%.6f\t%.2f\n", name, c.model, rows, best, secs, sum, float64(wrong)*100/test)
		}
	}
}
