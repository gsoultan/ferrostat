module bench

go 1.27.0

require github.com/gsoultan/mimir v0.0.0

require github.com/ebitengine/purego v0.11.3 // indirect

// A clone of mimir beside the one of ferrostat.
replace github.com/gsoultan/mimir => ../../../mimir
