//! Layers added for mimir parity against PyTorch (float64): group norm,
//! upsampling, LoRA, and the graph layers GCN, GraphSAGE and GAT as
//! PyTorch Geometric defines them; values and gradients.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "reference/layers.rs"]
mod r;

use ferrostat::nn::{GatConv, GcnConv, Graph, GroupNorm, Linear, Lora, Module, SageConv, Upsample};
use ferrostat::random::Rng;
use ferrostat::tensor::{Tape, Tensor, Var};

fn set(t: &mut Tape<f64>, v: Var, data: &[f64]) {
    let (p, _) = t.param_mut(v).unwrap();
    assert_eq!(p.len(), data.len());
    p.copy_from_slice(data);
}

#[track_caller]
fn close(got: &[f64], want: &[f64], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (k, (&a, &b)) in got.iter().zip(want).enumerate() {
        assert!(
            (a - b).abs() <= 1e-12 * b.abs().max(1.0),
            "{what} {k}: {a} vs {b}"
        );
    }
}

/// Backward from Σ r ⊙ y; checks y and each (var, gradient).
#[track_caller]
fn check(t: &mut Tape<f64>, y: Var, rr: &[f64], want_y: &[f64], gs: &[(Var, &[f64])], what: &str) {
    close(t.value(y).unwrap().data(), want_y, what);
    let dims = t.value(y).unwrap().dims().to_vec();
    let rv = t.input_slice(&dims, rr).unwrap();
    let p = t.mul(y, rv).unwrap();
    let l = t.sum_all(p).unwrap();
    t.backward(l).unwrap();
    for (k, (v, g)) in gs.iter().enumerate() {
        close(t.grad(*v).unwrap(), g, &format!("{what} gradient {k}"));
    }
}

fn x(t: &mut Tape<f64>, dims: &[usize], d: &[f64]) -> Var {
    t.param(Tensor::from_vec(dims, d.to_vec()).unwrap())
        .unwrap()
}

fn edges() -> (Vec<usize>, Vec<usize>) {
    (
        r::E_SRC.iter().map(|&v| v as usize).collect(),
        r::E_DST.iter().map(|&v| v as usize).collect(),
    )
}

#[test]
fn group_norm_and_upsample_match_pytorch() {
    let mut t = Tape::<f64>::new();
    let mut gn = GroupNorm::new(&mut t, 3, 6).unwrap();
    let (w, b) = (gn.weight.unwrap(), gn.bias.unwrap());
    set(&mut t, w, r::GN_W);
    set(&mut t, b, r::GN_B);
    let xv = x(&mut t, &[2, 6, 3, 4], r::GN_X);
    let y = gn.forward(&mut t, xv).unwrap();
    check(
        &mut t,
        y,
        r::GN_R,
        r::GN_Y,
        &[(xv, r::GN_GX), (w, r::GN_GW), (b, r::GN_GB)],
        "group norm",
    );

    let mut t = Tape::<f64>::new();
    let xv = x(&mut t, &[1, 2, 2, 3], r::UP_X);
    let y = Upsample { factor: 2 }.forward(&mut t, xv).unwrap();
    assert_eq!(t.value(y).unwrap().dims(), &[1, 2, 4, 6]);
    check(&mut t, y, r::UP_R, r::UP_Y, &[(xv, r::UP_GX)], "upsample");
}

#[test]
fn graph_layers_match_pytorch_geometric() {
    let (src, dst) = edges();
    let g = Graph::new(5, &src, &dst).unwrap();
    let mut rng = Rng::seed_from_u64(1);

    let mut t = Tape::<f64>::new();
    let gcn = GcnConv::new(&mut t, 3, 4, &mut rng).unwrap();
    set(&mut t, gcn.weight, r::GCN_W);
    set(&mut t, gcn.bias.unwrap(), r::GCN_B);
    let xv = x(&mut t, &[5, 3], r::G_X);
    let y = gcn.convolve(&mut t, &g, xv).unwrap();
    check(
        &mut t,
        y,
        r::GCN_R,
        r::GCN_Y,
        &[
            (xv, r::GCN_GX),
            (gcn.weight, r::GCN_GW),
            (gcn.bias.unwrap(), r::GCN_GB),
        ],
        "gcn",
    );

    let mut t = Tape::<f64>::new();
    let mut sage = SageConv::new(&mut t, 3, 4, &mut rng).unwrap();
    let (wl, bl, wr) = (
        sage.neighbors.weight,
        sage.neighbors.bias.unwrap(),
        sage.root.weight,
    );
    set(&mut t, wl, r::SAGE_WL);
    set(&mut t, bl, r::SAGE_BL);
    set(&mut t, wr, r::SAGE_WR);
    let xv = x(&mut t, &[5, 3], r::S_X);
    let y = sage.convolve(&mut t, &g, xv).unwrap();
    check(
        &mut t,
        y,
        r::SAGE_R,
        r::SAGE_Y,
        &[
            (xv, r::SAGE_GX),
            (wl, r::SAGE_GWL),
            (bl, r::SAGE_GBL),
            (wr, r::SAGE_GWR),
        ],
        "sage",
    );

    // GAT needs no repeated edges: a dense softmax can't hold them.
    for (concat, xs, w, a_s, a_d, b, rr, yy, gx, gw, gas, gad, gb) in [
        (
            true,
            r::GATC_X,
            r::GATC_W,
            r::GATC_AS,
            r::GATC_AD,
            r::GATC_B,
            r::GATC_R,
            r::GATC_Y,
            r::GATC_GX,
            r::GATC_GW,
            r::GATC_GAS,
            r::GATC_GAD,
            r::GATC_GB,
        ),
        (
            false,
            r::GATM_X,
            r::GATM_W,
            r::GATM_AS,
            r::GATM_AD,
            r::GATM_B,
            r::GATM_R,
            r::GATM_Y,
            r::GATM_GX,
            r::GATM_GW,
            r::GATM_GAS,
            r::GATM_GAD,
            r::GATM_GB,
        ),
    ] {
        let mut t = Tape::<f64>::new();
        let mut gat = GatConv::new(&mut t, 4, 3, 2, concat, &mut rng).unwrap();
        set(&mut t, gat.weight, w);
        set(&mut t, gat.att_src, a_s);
        set(&mut t, gat.att_dst, a_d);
        set(&mut t, gat.bias.unwrap(), b);
        let xv = x(&mut t, &[5, 4], xs);
        let y = gat.convolve(&mut t, &g, xv).unwrap();
        let ps = [
            (xv, gx),
            (gat.weight, gw),
            (gat.att_src, gas),
            (gat.att_dst, gad),
            (gat.bias.unwrap(), gb),
        ];
        check(
            &mut t,
            y,
            rr,
            yy,
            &ps,
            if concat { "gat concat" } else { "gat mean" },
        );
    }

    assert!(Graph::new(3, &[0, 5], &[1, 2]).is_err());
    assert!(Graph::new(3, &[0], &[1, 2]).is_err());
}

#[test]
fn lora_matches_pytorch_and_merges() {
    let mut rng = Rng::seed_from_u64(2);
    let mut t = Tape::<f64>::new();
    let base = Linear::new(&mut t, 4, 3, &mut rng).unwrap();
    set(&mut t, base.weight, r::L_W);
    set(&mut t, base.bias.unwrap(), r::L_B);
    let mut lora = Lora::new(&mut t, base, 2, 4.0, &mut rng).unwrap();
    set(&mut t, lora.a, r::L_A);
    set(&mut t, lora.b, r::L_BB);
    let xv = x(&mut t, &[2, 5, 4], r::L_X);
    let y = lora.forward(&mut t, xv).unwrap();
    check(
        &mut t,
        y,
        r::L_R,
        r::L_Y,
        &[(xv, r::L_GX), (lora.a, r::L_GA), (lora.b, r::L_GBB)],
        "lora",
    );
    // The base layer is frozen.
    assert!(!t.is_trainable(lora.base.weight));
    // Merging keeps the output.
    t.reset();
    let xi = t.input_slice(&[2, 5, 4], r::L_X).unwrap();
    lora.merge(&mut t).unwrap();
    let y2 = lora.forward(&mut t, xi).unwrap();
    close(t.value(y2).unwrap().data(), r::L_Y, "merged lora");
}

#[test]
fn conv_layers_shapes_and_recurrent_layer_dropout() {
    use ferrostat::nn::{Conv1dLayer, Conv3dLayer, ConvTranspose1dLayer, Recurrent};
    let mut rng = Rng::seed_from_u64(3);
    let mut t = Tape::<f64>::new();
    let mut c1 = Conv1dLayer::new(&mut t, 2, 4, 3, &mut rng).unwrap();
    let mut ct = ConvTranspose1dLayer::new(&mut t, 4, 2, 2, 2, &mut rng).unwrap();
    let mut c3 = Conv3dLayer::new(&mut t, 2, 3, 2, &mut rng).unwrap();
    let mut rnn = Recurrent::new(&mut t, ferrostat::nn::Cell::Lstm, 3, 5, 3, &mut rng)
        .unwrap()
        .with_layer_dropout(0.5, 9)
        .unwrap();
    let x1 = t.input_fn(&[2, 2, 10], |i| (i as f64).sin()).unwrap();
    let y1 = c1.forward(&mut t, x1).unwrap();
    assert_eq!(t.value(y1).unwrap().dims(), &[2, 4, 8]);
    let y2 = ct.forward(&mut t, y1).unwrap();
    assert_eq!(t.value(y2).unwrap().dims(), &[2, 2, 16]);
    let x3 = t.input_fn(&[1, 2, 3, 4, 5], |i| (i as f64).cos()).unwrap();
    let y3 = c3.forward(&mut t, x3).unwrap();
    assert_eq!(t.value(y3).unwrap().dims(), &[1, 3, 2, 3, 4]);
    // Layer dropout acts while training only.
    let xs = t.input_fn(&[2, 4, 3], |i| (i as f64 * 0.3).sin()).unwrap();
    let a = rnn.forward(&mut t, xs).unwrap();
    <Recurrent as Module<f64>>::set_training(&mut rnn, false);
    let b = rnn.forward(&mut t, xs).unwrap();
    let c = rnn.forward(&mut t, xs).unwrap();
    assert_eq!(t.value(b).unwrap().data(), t.value(c).unwrap().data());
    assert_ne!(t.value(a).unwrap().data(), t.value(b).unwrap().data());
}
