//! Bounding boxes: IoU, non-maximum suppression, the generalized-IoU
//! loss, mean average precision, and mean IoU for segmentation.

use crate::error::{Result, StatError};
use crate::tensor::{Float, Tape, Var};

/// A rectangle in pixels: top-left `(x1, y1)`, bottom-right `(x2, y2)`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BBox {
    /// Left.
    pub x1: f64,
    /// Top.
    pub y1: f64,
    /// Right.
    pub x2: f64,
    /// Bottom.
    pub y2: f64,
}

impl BBox {
    /// A box from its corners.
    pub const fn new(x1: f64, y1: f64, x2: f64, y2: f64) -> Self {
        Self { x1, y1, x2, y2 }
    }

    /// The area, 0 for an empty box.
    pub fn area(&self) -> f64 {
        (self.x2 - self.x1).max(0.0) * (self.y2 - self.y1).max(0.0)
    }
}

/// Intersection over union of two boxes (0 when they do not overlap).
pub fn iou(a: &BBox, b: &BBox) -> f64 {
    let w = a.x2.min(b.x2) - a.x1.max(b.x1);
    let h = a.y2.min(b.y2) - a.y1.max(b.y1);
    if !(w > 0.0 && h > 0.0) {
        return 0.0;
    }
    let inter = w * h;
    inter / (a.area() + b.area() - inter)
}

/// A box found by a detector, its class and score.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Detection {
    /// Where.
    pub bbox: BBox,
    /// The class.
    pub class: usize,
    /// The score.
    pub score: f64,
}

/// Keeps the best-scoring detections, dropping each that overlaps a kept
/// one of its class by more than `threshold` (torchvision's
/// `batched_nms`). `dets` is reordered, best first, and truncated to the
/// kept ones. NaN scores sort last.
pub fn nms(dets: &mut Vec<Detection>, threshold: f64) {
    dets.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept = 0;
    for i in 0..dets.len() {
        let d = dets[i];
        let clash = dets[..kept]
            .iter()
            .any(|k| k.class == d.class && iou(&k.bbox, &d.bbox) > threshold);
        if !clash {
            dets[kept] = d;
            kept += 1;
        }
    }
    dets.truncate(kept);
}

/// Mean over classes of the average precision of `dets` against `truth`
/// at IoU `threshold` (mAP@0.5 for 0.5): `dets[i]` and `truth[i]` are the
/// found and the true boxes of picture `i`. Each detection, best first,
/// matches the unmatched true box of its class it overlaps most (COCO's
/// rule); precision is interpolated at every point. Classes without a
/// true box are left out; 0 if none has one.
pub fn average_precision(
    dets: &[Vec<Detection>],
    truth: &[Vec<Detection>],
    classes: usize,
    threshold: f64,
) -> f64 {
    let mut sum = 0.0;
    let mut counted = 0usize;
    let mut found: Vec<(usize, f64, BBox)> = Vec::new();
    let mut used: Vec<Vec<bool>> = truth.iter().map(|t| vec![false; t.len()]).collect();
    let mut curve: Vec<(f64, f64)> = Vec::new();
    for c in 0..classes {
        let total: usize = truth
            .iter()
            .map(|t| t.iter().filter(|d| d.class == c).count())
            .sum();
        if total == 0 {
            continue;
        }
        found.clear();
        for (p, ds) in dets.iter().enumerate().take(truth.len()) {
            found.extend(
                ds.iter()
                    .filter(|d| d.class == c)
                    .map(|d| (p, d.score, d.bbox)),
            );
        }
        found.sort_by(|a, b| b.1.total_cmp(&a.1));
        for u in &mut used {
            u.iter_mut().for_each(|v| *v = false);
        }
        curve.clear();
        let (mut tp, mut fp) = (0.0, 0.0);
        for &(p, _, bx) in &found {
            let mut best = threshold;
            let mut at = None;
            for (j, t) in truth[p].iter().enumerate() {
                if t.class != c || used[p][j] {
                    continue;
                }
                let v = iou(&bx, &t.bbox);
                if v >= best {
                    best = v;
                    at = Some(j);
                }
            }
            match at {
                Some(j) => {
                    used[p][j] = true;
                    tp += 1.0;
                }
                None => fp += 1.0,
            }
            curve.push((tp / total as f64, tp / (tp + fp)));
        }
        // Area under the precision envelope (suffix maxima).
        let mut best = 0.0f64;
        for e in curve.iter_mut().rev() {
            best = best.max(e.1);
            e.1 = best;
        }
        let mut prev = 0.0;
        let mut ap = 0.0;
        for &(r, p) in &curve {
            ap += (r - prev) * p;
            prev = r;
        }
        sum += ap;
        counted += 1;
    }
    if counted == 0 {
        0.0
    } else {
        sum / counted as f64
    }
}

/// Mean over classes of the intersection over union of predicted and true
/// pixel labels; classes absent from both are left out (1 if all are).
/// Labels outside `0..classes` count only against the other side.
pub fn mean_iou(pred: &[usize], truth: &[usize], classes: usize) -> Result<f64> {
    if pred.len() != truth.len() {
        return Err(StatError::DimensionMismatch {
            expected: pred.len(),
            found: truth.len(),
        });
    }
    let mut inter = vec![0u64; classes];
    let mut union = vec![0u64; classes];
    for (&p, &t) in pred.iter().zip(truth) {
        if p == t {
            if let (Some(i), Some(u)) = (inter.get_mut(p), union.get_mut(p)) {
                *i += 1;
                *u += 1;
            }
        } else {
            if let Some(u) = union.get_mut(p) {
                *u += 1;
            }
            if let Some(u) = union.get_mut(t) {
                *u += 1;
            }
        }
    }
    let (mut sum, mut n) = (0.0, 0usize);
    for (i, u) in inter.iter().zip(&union) {
        if *u > 0 {
            sum += *i as f64 / *u as f64;
            n += 1;
        }
    }
    Ok(if n == 0 { 1.0 } else { sum / n as f64 })
}

/// `x1, y1, x2, y2` columns (`[n, 1]` each) of `[n, 4]` boxes.
fn corners<T: Float>(tape: &mut Tape<T>, b: Var) -> Result<[Var; 4]> {
    Ok([
        tape.narrow(b, 1, 0, 1)?,
        tape.narrow(b, 1, 1, 1)?,
        tape.narrow(b, 1, 2, 1)?,
        tape.narrow(b, 1, 3, 1)?,
    ])
}

/// One minus the generalized IoU (Rezatofighi et al. 2019) of each
/// predicted box with its target, `[n, 4]` each, averaged
/// (torchvision's `generalized_box_iou_loss`, its 1e-7 floors
/// included). Unlike `1 − IoU` it still pulls a box that does not
/// overlap its target.
pub fn giou_loss<T: Float>(tape: &mut Tape<T>, pred: Var, target: Var) -> Result<Var> {
    let (sp, st) = (tape.value(pred)?.shape(), tape.value(target)?.shape());
    if sp != st || !matches!(*sp.dims(), [n, 4] if n > 0) {
        return Err(StatError::InvalidParameter("boxes must both be [n, 4]"));
    }
    let p = corners(tape, pred)?;
    let q = corners(tape, target)?;
    let tiny = tape.input_fn(&[], |_| T::from_f64(1e-7))?;
    // Intersection.
    let x2 = tape.minimum(p[2], q[2])?;
    let x1 = tape.maximum(p[0], q[0])?;
    let w = tape.sub(x2, x1)?;
    let w = tape.relu(w)?;
    let y2 = tape.minimum(p[3], q[3])?;
    let y1 = tape.maximum(p[1], q[1])?;
    let h = tape.sub(y2, y1)?;
    let h = tape.relu(h)?;
    let inter = tape.mul(w, h)?;
    let mut area = |c: &[Var; 4]| -> Result<Var> {
        let w = tape.sub(c[2], c[0])?;
        let w = tape.relu(w)?;
        let h = tape.sub(c[3], c[1])?;
        let h = tape.relu(h)?;
        tape.mul(w, h)
    };
    let ap = area(&p)?;
    let aq = area(&q)?;
    let s = tape.add(ap, aq)?;
    let union = tape.sub(s, inter)?;
    let union = tape.maximum(union, tiny)?;
    let iou = tape.div(inter, union)?;
    // The smallest enclosing box.
    let hx2 = tape.maximum(p[2], q[2])?;
    let hx1 = tape.minimum(p[0], q[0])?;
    let hw = tape.sub(hx2, hx1)?;
    let hy2 = tape.maximum(p[3], q[3])?;
    let hy1 = tape.minimum(p[1], q[1])?;
    let hh = tape.sub(hy2, hy1)?;
    let hull = tape.mul(hw, hh)?;
    let hull = tape.maximum(hull, tiny)?;
    let gap = tape.sub(hull, union)?;
    let gap = tape.div(gap, hull)?;
    let giou = tape.sub(iou, gap)?;
    let m = tape.mean_all(giou)?;
    let m = tape.neg(m)?;
    tape.shift(m, T::ONE)
}
