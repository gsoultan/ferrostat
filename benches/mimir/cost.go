package main

import (
	"bytes"
	"context"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"runtime/debug"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/gsoultan/mimir/tabular"
	"github.com/gsoultan/mimir/tree"
)

// memory reads a size of the process in MiB.
func memory(what string) float64 {
	b, err := os.ReadFile("/proc/self/status")
	check(err)
	for line := range bytes.Lines(b) {
		if f := strings.Fields(string(line)); len(f) > 1 && f[0] == what+":" {
			kib, err := strconv.ParseFloat(f[1], 64)
			check(err)
			return kib / 1024
		}
	}
	return 0
}

// cpu is the processor time of the process so far.
func cpu() float64 {
	var u syscall.Rusage
	check(syscall.Getrusage(syscall.RUSAGE_SELF, &u))
	return time.Duration(u.Utime.Nano() + u.Stime.Nano()).Seconds()
}

func mallocs() uint64 {
	var s runtime.MemStats
	runtime.ReadMemStats(&s)
	return s.Mallocs
}

// cost trains one model and prints what examples/cost.rs prints.
func cost(ctx context.Context, path, model string) {
	t := read(path)
	d := t.train.Features
	task, opts := tabular.Regression, []tree.Option{}
	if t.kind == 1 {
		opts = append(opts, tree.Loss(tree.Poisson()))
	}
	if t.kind > 1 {
		task, opts = tabular.Classification, append(opts, tree.Classes(t.kind))
	}
	var fit func() (tabular.Model, error)
	switch model {
	case "boosted_trees":
		opts = append(opts, tree.Trees(100), tree.LearningRate(0.1), tree.MaxDepth(6))
		fit = func() (tabular.Model, error) { return tree.GradientBoosting(ctx, t.train, task, opts...) }
	case "neural_net":
		fit = func() (tabular.Model, error) { return trainNetwork(ctx, t) }
	case "random_forest":
		opts = append(opts, tree.Trees(50), tree.MaxDepth(12))
		fit = func() (tabular.Model, error) { return tree.RandomForest(ctx, t.train, task, opts...) }
	default:
		for _, c := range classifiers(t.kind) {
			if c.model == model {
				rows := min(c.rows, len(t.train.Y))
				data := tabular.Data{X: t.train.X[:rows*d], Features: d, Y: t.train.Y[:rows]}
				fit = func() (tabular.Model, error) { return c.fit(ctx, data) }
			}
		}
		if model == "neighbors" || model == "svm" {
			t.x, t.truth = t.x[:10_000*d], t.truth[:10_000*t.kind]
		}
	}
	if fit == nil {
		check(fmt.Errorf("no model %s", model))
	}
	debug.FreeOSMemory()
	check(os.WriteFile("/proc/self/clear_refs", []byte("5"), 0))
	held, made, used, start := memory("VmRSS"), mallocs(), cpu(), time.Now()
	m, err := fit()
	secs := time.Since(start).Seconds()
	check(err)
	used, made = cpu()-used, mallocs()-made
	rose := memory("VmHWM") - held

	p := m.Predict(t.x)
	before, from := mallocs(), cpu()
	for range 10 {
		m.Predict(t.x)
	}
	answering, answers := (cpu()-from)/10, (mallocs()-before)/10
	if len(p)*2 == len(t.truth) { // only the second class's probability
		all := make([]float32, 0, len(t.truth))
		for _, v := range p {
			all = append(all, 1-v, v)
		}
		p = all
	}
	sum := 0.0
	for i, v := range p {
		off := float64(v) - float64(t.truth[i])
		sum += off * off / float64(len(p))
	}
	if strings.HasSuffix(model, "svm") { // which answer with a class
		wrong, k := 0, t.kind
		for i := 0; i < len(p); i += k {
			if largest(p[i:i+k]) != largest(t.truth[i:i+k]) {
				wrong++
			}
		}
		sum = float64(wrong*k) / float64(len(p))
	}
	name := strings.TrimSuffix(filepath.Base(path), ".bin")
	fmt.Printf("mimir\t%s\t%s\t%.3f\t%.2f\t%.0f\t%d\t%.7f\t%.3f\t%d\n", name, model, secs, used, rose, made, sum, answering, answers)
}
