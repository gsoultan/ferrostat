//! Vision: torchvision's parameter counts, shapes, boxes against hand
//! computations, GIoU against its formula and central differences, and
//! models that learn small synthetic tasks.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::too_many_lines,
    clippy::cast_possible_wrap
)]

use ferrostat::nn::optim::Optimizer;
use ferrostat::nn::Module;
use ferrostat::random::Rng;
use ferrostat::tensor::{Tape, Tensor, Var};
use ferrostat::vision::{
    average_precision, giou_loss, iou, mean_iou, nms, segment, BBox, Detection, Detector,
    MobileNetV2, Model, ResNet, TinyBackbone, UNet, VisionOptions, Vit, VitConfig,
};

fn count<T: ferrostat::tensor::Float>(tape: &Tape<T>) -> usize {
    tape.params().map(|p| tape.value(p).unwrap().numel()).sum()
}

#[test]
fn parameter_counts_match_torchvision() {
    let mut rng = Rng::seed_from_u64(1);
    let o = VisionOptions::default();
    let mut t = Tape::<f32>::new();
    let _ = ResNet::resnet18(&mut t, 1000, o, &mut rng).unwrap();
    assert_eq!(count(&t), 11_689_512);
    let mut t = Tape::<f32>::new();
    let _ = ResNet::resnet34(&mut t, 1000, o, &mut rng).unwrap();
    assert_eq!(count(&t), 21_797_672);
    let mut t = Tape::<f32>::new();
    let _ = ResNet::resnet50(&mut t, 1000, o, &mut rng).unwrap();
    assert_eq!(count(&t), 25_557_032);
    let mut t = Tape::<f32>::new();
    let _ = MobileNetV2::new(&mut t, 1000, o, &mut rng).unwrap();
    assert_eq!(count(&t), 3_504_872);
    // ViT: patch conv + class token + positions + layers + norm + head.
    let v = VitConfig::TINY;
    let mut t = Tape::<f32>::new();
    let _ = Vit::new(&mut t, v, 10, o, &mut rng).unwrap();
    let (d, h, n) = (v.dim, v.hidden, (v.size / v.patch).pow(2));
    let layer = 4 * (d * d + d) + 2 * 2 * d + (d * h + h) + (h * d + d);
    let want =
        (3 * v.patch * v.patch * d + d) + d + (1 + n) * d + v.depth * layer + 2 * d + (d * 10 + 10);
    assert_eq!(count(&t), want);
    // ViT-B/16's count by the same formula is torchvision's.
    let v = VitConfig::B16;
    let (d, h, n) = (v.dim, v.hidden, (v.size / v.patch).pow(2));
    let layer = 4 * (d * d + d) + 2 * 2 * d + (d * h + h) + (h * d + d);
    let b16 = (3 * v.patch * v.patch * d + d)
        + d
        + (1 + n) * d
        + v.depth * layer
        + 2 * d
        + (d * 1000 + 1000);
    assert_eq!(b16, 86_567_656);
}

#[test]
fn models_give_the_right_shapes() {
    let mut rng = Rng::seed_from_u64(2);
    let o = VisionOptions::default().small().width(0.25);
    let x = Tensor::<f32>::randn(&[2, 3, 32, 32], &mut rng).unwrap();
    let mut t = Tape::<f32>::new();
    let mut r = ResNet::resnet50(&mut t, 7, o, &mut rng).unwrap();
    t.reset();
    let xv = t.input(&x).unwrap();
    let y = r.forward(&mut t, xv).unwrap();
    assert_eq!(t.value(y).unwrap().dims(), &[2, 7]);
    let f = r.features(&mut t, xv).unwrap();
    assert_eq!(t.value(f).unwrap().dims(), &[2, Model::<f32>::width(&r)]);
    // A new head trains alone.
    t.reset();
    Model::<f32>::set_head(&mut r, &mut t, 3, &mut rng).unwrap();
    let xv = t.input(&x).unwrap();
    let y = r.forward(&mut t, xv).unwrap();
    assert_eq!(t.value(y).unwrap().dims(), &[2, 3]);
    assert_eq!(Model::<f32>::head_params(&r).len(), 2);

    let mut t = Tape::<f32>::new();
    let mut m = MobileNetV2::new(&mut t, 5, o, &mut rng).unwrap();
    let xv = t.input(&x).unwrap();
    let y = m.forward(&mut t, xv).unwrap();
    assert_eq!(t.value(y).unwrap().dims(), &[2, 5]);

    let cfg = VitConfig {
        size: 32,
        patch: 8,
        dim: 32,
        depth: 2,
        heads: 4,
        hidden: 64,
    };
    let mut t = Tape::<f32>::new();
    let mut v = Vit::new(&mut t, cfg, 4, VisionOptions::default(), &mut rng).unwrap();
    let xv = t.input(&x).unwrap();
    let y = v.forward(&mut t, xv).unwrap();
    assert_eq!(t.value(y).unwrap().dims(), &[2, 4]);
    let bad = t
        .input(&Tensor::<f32>::zeros(&[1, 3, 16, 16]).unwrap())
        .unwrap();
    assert!(v.forward(&mut t, bad).is_err());

    let mut t = Tape::<f32>::new();
    let mut u = UNet::new(&mut t, 3, 2, 4, 2, &mut rng).unwrap();
    let xv = t.input(&x).unwrap();
    let y = u.forward(&mut t, xv).unwrap();
    assert_eq!(t.value(y).unwrap().dims(), &[2, 2, 32, 32]);
    let bad = t
        .input(&Tensor::<f32>::zeros(&[1, 3, 30, 32]).unwrap())
        .unwrap();
    assert!(u.forward(&mut t, bad).is_err());
    assert!(Vit::new(
        &mut t,
        VitConfig { patch: 5, ..cfg },
        2,
        VisionOptions::default(),
        &mut rng
    )
    .is_err());
}

/// What the tape holds after steps on `n` pictures of 32 by 32, in values.
fn held<M: Model<f32>>(make: impl Fn(&mut Tape<f32>, &mut Rng) -> M, n: usize) -> usize {
    let mut rng = Rng::seed_from_u64(9);
    let mut t = Tape::new();
    let mut m = make(&mut t, &mut rng);
    let x = Tensor::<f32>::randn(&[n, 3, 32, 32], &mut rng).unwrap();
    for _ in 0..3 {
        t.reset();
        t.clear_grads();
        let x = t.input(&x).unwrap();
        let y = m.forward(&mut t, x).unwrap();
        let loss = t.mean_all(y).unwrap();
        t.backward(loss).unwrap();
    }
    t.memory() / size_of::<f32>()
}

/// A network learns with little more than two values for each convolution: what
/// it finds, and that after its batch norm, whose place the activation and the
/// sum with what was before take. Its gradients take no more room than they need.
///
/// With a value for each of these steps, and gradients in whatever buffer was
/// free, a picture took 15.3 and 1.4 million numbers.
#[test]
fn a_step_of_a_network_holds_no_value_twice() {
    let o = VisionOptions::default().small().width(0.5);
    let mobile = |t: &mut Tape<f32>, rng: &mut Rng| MobileNetV2::new(t, 5, o, rng).unwrap();
    let residual = |t: &mut Tape<f32>, rng: &mut Rng| ResNet::resnet18(t, 5, o, rng).unwrap();
    let each = |two: usize, eight: usize| (eight - two) / 6;
    let mobile = each(held(mobile, 2), held(mobile, 8));
    let residual = each(held(residual, 2), held(residual, 8));
    assert!(mobile < 5_500_000, "{mobile} numbers a picture");
    assert!(residual < 900_000, "{residual} numbers a picture");
}

#[test]
fn boxes_iou_nms_and_average_precision() {
    let a = BBox::new(0.0, 0.0, 2.0, 2.0);
    let b = BBox::new(1.0, 1.0, 3.0, 3.0);
    assert!((iou(&a, &b) - 1.0 / 7.0).abs() < 1e-15);
    assert_eq!(iou(&a, &BBox::new(2.0, 0.0, 3.0, 1.0)), 0.0);
    assert_eq!(iou(&a, &a), 1.0);
    let det = |x: f64, class, score| Detection {
        bbox: BBox::new(x, 0.0, x + 2.0, 2.0),
        class,
        score,
    };
    let mut d = vec![
        det(0.0, 0, 0.5),
        det(0.2, 0, 0.9),
        det(5.0, 0, 0.7),
        det(0.1, 1, 0.8),
    ];
    nms(&mut d, 0.5);
    let kept: Vec<f64> = d.iter().map(|d| d.score).collect();
    assert_eq!(kept, [0.9, 0.8, 0.7]);

    // One class, two pictures, three true boxes. Ranked detections:
    // TP, FP, TP, FP(duplicate) → recall .33 .33 .67 .67, precision 1, .5, .67, .5.
    let truth = vec![
        vec![det(0.0, 0, 1.0), det(10.0, 0, 1.0)],
        vec![det(0.0, 0, 1.0)],
    ];
    let dets = vec![
        vec![det(0.0, 0, 0.9), det(20.0, 0, 0.8), det(0.1, 0, 0.6)],
        vec![det(0.0, 0, 0.7)],
    ];
    let ap = average_precision(&dets, &truth, 1, 0.5);
    let want = (1.0 / 3.0) * 1.0 + (1.0 / 3.0) * (2.0 / 3.0);
    assert!((ap - want).abs() < 1e-15, "{ap} vs {want}");
    let shifted: Vec<Vec<Detection>> = dets
        .iter()
        .map(|d| d.iter().map(|d| det(d.bbox.x1 + 0.5, 0, d.score)).collect())
        .collect();
    assert_eq!(average_precision(&shifted, &truth, 1, 0.9), 0.0);
    assert_eq!(average_precision(&[], &[], 3, 0.5), 0.0);

    let m = mean_iou(&[0, 0, 1, 1], &[0, 1, 1, 1], 2).unwrap();
    assert!((m - (0.5 + 2.0 / 3.0) / 2.0).abs() < 1e-15);
    assert!(mean_iou(&[0], &[0, 1], 2).is_err());
}

#[test]
fn giou_matches_its_formula_and_differentiates() {
    let p = [0.0, 0.0, 2.0, 2.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 4.0, 5.0];
    let q = [1.0, 1.0, 3.0, 3.0, 2.0, 2.0, 3.0, 4.0, 0.5, 1.5, 3.5, 4.5];
    let giou = |a: &[f64], b: &[f64]| {
        let (ba, bb) = (
            BBox::new(a[0], a[1], a[2], a[3]),
            BBox::new(b[0], b[1], b[2], b[3]),
        );
        let i = iou(&ba, &bb);
        let inter = i * (ba.area() + bb.area()) / (1.0 + i);
        let union = ba.area() + bb.area() - inter;
        let hull = (a[2].max(b[2]) - a[0].min(b[0])) * (a[3].max(b[3]) - a[1].min(b[1]));
        i - (hull - union) / hull
    };
    let want = (0..3)
        .map(|i| 1.0 - giou(&p[i * 4..i * 4 + 4], &q[i * 4..i * 4 + 4]))
        .sum::<f64>()
        / 3.0;
    let mut t = Tape::<f64>::new();
    let pv = t
        .param(Tensor::from_vec(&[3, 4], p.to_vec()).unwrap())
        .unwrap();
    let qv = t
        .param(Tensor::from_vec(&[3, 4], q.to_vec()).unwrap())
        .unwrap();
    let l = giou_loss(&mut t, pv, qv).unwrap();
    assert!((t.value(l).unwrap().item().unwrap() - want).abs() < 1e-14);
    t.backward(l).unwrap();
    let g: Vec<f64> = t.grad(pv).unwrap().to_vec();
    for e in 0..12 {
        let h = 1e-6;
        let f = |d: f64| {
            let mut pp = p;
            pp[e] += d;
            (0..3)
                .map(|i| 1.0 - giou(&pp[i * 4..i * 4 + 4], &q[i * 4..i * 4 + 4]))
                .sum::<f64>()
                / 3.0
        };
        let num = (f(h) - f(-h)) / (2.0 * h);
        assert!((g[e] - num).abs() < 1e-6, "{e}: {} vs {num}", g[e]);
    }
    let bad = t.input(&Tensor::<f64>::zeros(&[3, 3]).unwrap()).unwrap();
    assert!(giou_loss(&mut t, bad, bad).is_err());
}

/// Pictures of stripes: vertical (class 0) or horizontal (class 1).
fn stripes(n: usize, rng: &mut Rng) -> (Tensor<f32>, Vec<usize>) {
    let mut x = Tensor::<f32>::zeros(&[n, 1, 16, 16]).unwrap();
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let class = (rng.next_u64() % 2) as usize;
        let phase = (rng.next_u64() % 4) as usize;
        for r in 0..16 {
            for c in 0..16 {
                let along = if class == 0 { c } else { r };
                let v = if (along + phase) % 4 < 2 { 1.0 } else { -1.0 };
                x.data_mut()[i * 256 + r * 16 + c] = v + 0.5 * rng.standard_normal() as f32;
            }
        }
        y.push(class);
    }
    (x, y)
}

#[test]
fn a_resnet_learns_to_tell_stripes_apart() {
    let mut rng = Rng::seed_from_u64(3);
    let (x, y) = stripes(512, &mut rng);
    let mut t = Tape::<f32>::new();
    let o = VisionOptions::default().channels(1).small().width(0.125);
    let mut net = ResNet::resnet18(&mut t, 2, o, &mut rng).unwrap();
    let mut opt = Optimizer::adam(3e-3);
    let mut yb = Vec::new();
    for _ in 0..3 {
        let order = ferrostat::nn::shuffled(512, &mut rng);
        for batch in order.chunks(32) {
            t.reset();
            yb.clear();
            yb.extend(batch.iter().map(|&i| y[i]));
            let xb = t.input_rows(&x, batch).unwrap();
            let z = net.forward(&mut t, xb).unwrap();
            let l = t.cross_entropy(z, &yb).unwrap();
            t.zero_grad();
            t.backward(l).unwrap();
            opt.step(&mut t).unwrap();
        }
    }
    Module::<f32>::set_training(&mut net, false);
    let (xt, yt) = stripes(200, &mut rng);
    t.reset();
    let xv = t.input(&xt).unwrap();
    let z = net.forward(&mut t, xv).unwrap();
    let p = t.value(z).unwrap().data();
    let acc = p
        .chunks(2)
        .zip(&yt)
        .filter(|(r, &c)| usize::from(r[1] > r[0]) == c)
        .count() as f64
        / 200.0;
    assert!(acc > 0.95, "accuracy {acc}");
}

/// Noisy pictures with one bright rectangle each, its box and its mask.
fn squares(n: usize, side: usize, rng: &mut Rng) -> (Tensor<f32>, Vec<Vec<Detection>>, Vec<usize>) {
    let mut x = Tensor::<f32>::zeros(&[n, 1, side, side]).unwrap();
    let mut boxes = Vec::with_capacity(n);
    let mut mask = vec![0usize; n * side * side];
    for i in 0..n {
        let w = 6 + (rng.next_u64() % 7) as usize;
        let h = 6 + (rng.next_u64() % 7) as usize;
        let x0 = (rng.next_u64() % (side - w) as u64) as usize;
        let y0 = (rng.next_u64() % (side - h) as u64) as usize;
        for r in 0..side {
            for c in 0..side {
                let inside = r >= y0 && r < y0 + h && c >= x0 && c < x0 + w;
                let v = if inside { 1.0 } else { 0.0 };
                x.data_mut()[(i * side + r) * side + c] = v + 0.2 * rng.standard_normal() as f32;
                mask[(i * side + r) * side + c] = usize::from(inside);
            }
        }
        boxes.push(vec![Detection {
            bbox: BBox::new(x0 as f64, y0 as f64, (x0 + w) as f64, (y0 + h) as f64),
            class: 0,
            score: 1.0,
        }]);
    }
    (x, boxes, mask)
}

#[test]
fn a_unet_learns_to_segment() {
    let mut rng = Rng::seed_from_u64(4);
    let side = 16;
    let (x, _, mask) = squares(256, side, &mut rng);
    let mut t = Tape::<f32>::new();
    let mut net = UNet::new(&mut t, 1, 2, 8, 2, &mut rng).unwrap();
    let mut opt = Optimizer::adam(1e-2);
    let mut yb = Vec::new();
    let px = side * side;
    for _ in 0..4 {
        let order = ferrostat::nn::shuffled(256, &mut rng);
        for batch in order.chunks(16) {
            t.reset();
            yb.clear();
            for &i in batch {
                yb.extend_from_slice(&mask[i * px..(i + 1) * px]);
            }
            let xb = t.input_rows(&x, batch).unwrap();
            let z = net.forward(&mut t, xb).unwrap();
            // [n, 2, h, w] → [n·h·w, 2].
            let z = t.permute(z, &[0, 2, 3, 1]).unwrap();
            let z = t.reshape(z, &[batch.len() * px, 2]).unwrap();
            let l = t.cross_entropy(z, &yb).unwrap();
            t.zero_grad();
            t.backward(l).unwrap();
            opt.step(&mut t).unwrap();
        }
    }
    Module::<f32>::set_training(&mut net, false);
    let (xt, _, mt) = squares(32, side, &mut rng);
    t.reset();
    let xv = t.input(&xt).unwrap();
    let z = net.forward(&mut t, xv).unwrap();
    let mut pred = Vec::new();
    segment(t.value(z).unwrap(), &mut pred).unwrap();
    let m = mean_iou(&pred, &mt, 2).unwrap();
    assert!(m > 0.85, "mean IoU {m}");
}

#[test]
fn a_detector_learns_to_find_squares() {
    let mut rng = Rng::seed_from_u64(5);
    let side = 32;
    let (x, boxes, _) = squares(384, side, &mut rng);
    let mut t = Tape::<f32>::new();
    let bb = TinyBackbone::new(&mut t, 1, 8, &mut rng).unwrap();
    let mut det = Detector::new(&mut t, 1, bb, &mut rng).unwrap();
    let mut opt = Optimizer::adam(5e-3);
    let mut first = None;
    let mut last = 0.0;
    let mut truth = Vec::new();
    for epoch in 0..8 {
        let order = ferrostat::nn::shuffled(384, &mut rng);
        for batch in order.chunks(16) {
            truth.clear();
            truth.extend(batch.iter().map(|&i| boxes[i].clone()));
            let targets = det.targets(&truth, side, side).unwrap();
            t.reset();
            let xb = t.input_rows(&x, batch).unwrap();
            let out = det.forward(&mut t, xb).unwrap();
            let l = det.loss(&mut t, out, &targets).unwrap();
            last = f64::from(t.value(l).unwrap().item().unwrap());
            if epoch == 0 && first.is_none() {
                first = Some(last);
            }
            t.zero_grad();
            t.backward(l).unwrap();
            opt.step(&mut t).unwrap();
        }
    }
    assert!(last < 0.3 * first.unwrap(), "loss {first:?} → {last}");
    Module::<f32>::set_training(&mut det, false);
    let (xt, bt, _) = squares(64, side, &mut rng);
    t.reset();
    let xv = t.input(&xt).unwrap();
    let out = det.forward(&mut t, xv).unwrap();
    let mut found = det.detect(t.value(out).unwrap(), 0.1, 5).unwrap();
    for f in &mut found {
        nms(f, 0.5);
    }
    let ap = average_precision(&found, &bt, 1, 0.5);
    assert!(ap > 0.8, "mAP@0.5 {ap}");
}

#[test]
fn detector_loss_differentiates() {
    let mut rng = Rng::seed_from_u64(6);
    let mut t = Tape::<f64>::new();
    let bb = TinyBackbone::new(&mut t, 1, 2, &mut rng).unwrap();
    let det = Detector::new(&mut t, 2, bb, &mut rng).unwrap();
    let out0 = Tensor::<f64>::randn(&[2, 6, 4, 4], &mut rng).unwrap();
    let out = t.param(out0.clone()).unwrap();
    let truth = vec![
        vec![Detection {
            bbox: BBox::new(2.0, 3.0, 9.0, 11.0),
            class: 1,
            score: 1.0,
        }],
        vec![
            Detection {
                bbox: BBox::new(0.0, 0.0, 6.0, 6.0),
                class: 0,
                score: 1.0,
            },
            Detection {
                bbox: BBox::new(8.0, 8.0, 15.0, 14.0),
                class: 1,
                score: 1.0,
            },
        ],
    ];
    let tg = det.targets(&truth, 16, 16).unwrap();
    assert_eq!(tg.objects, 3);
    assert_eq!(tg.heat.data().iter().filter(|&&v| v == 1.0).count(), 3);
    let eval = |t: &mut Tape<f64>| -> (f64, Var) {
        t.reset();
        let l = det.loss(t, out, &tg).unwrap();
        (t.value(l).unwrap().item().unwrap(), l)
    };
    let (_, l) = eval(&mut t);
    t.zero_grad();
    t.backward(l).unwrap();
    let g = t.grad(out).unwrap().to_vec();
    for e in (0..out0.numel()).step_by(5) {
        let x0 = t.param_mut(out).unwrap().0[e];
        t.param_mut(out).unwrap().0[e] = x0 + 1e-6;
        let lp = eval(&mut t).0;
        t.param_mut(out).unwrap().0[e] = x0 - 1e-6;
        let lm = eval(&mut t).0;
        t.param_mut(out).unwrap().0[e] = x0;
        let num = (lp - lm) / 2e-6;
        assert!(
            (g[e] - num).abs() < 1e-6 * num.abs().max(1.0),
            "{e}: {} vs {num}",
            g[e]
        );
    }
    assert!(det
        .targets(
            &[vec![Detection {
                class: 5,
                ..Detection::default()
            }]],
            16,
            16
        )
        .is_err());
}
