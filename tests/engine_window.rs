//! Convolutions, pooling and windows of the lazy engine: against PyTorch,
//! and against the same functions built from products of windows, to the
//! second derivative.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use ferrostat::engine::{Engine, Lazy, Window};
use ferrostat::Result;

/// `7 i mod 11 − 5` in the given shape.
fn ints(g: &mut Engine, shape: &[usize]) -> Lazy {
    let n: usize = shape.iter().product();
    let v: Vec<f32> = (0..n).map(|i| (i * 7 % 11) as f32 - 5.0).collect();
    g.data(&v, shape).unwrap()
}

#[test]
fn values_match_pytorch() {
    let mut g = Engine::new();
    let w = Window {
        stride: 2,
        padding: 1,
        groups: 2,
        ..Window::default()
    };
    let (x, k, b) = (
        ints(&mut g, &[1, 4, 5, 4]),
        ints(&mut g, &[6, 2, 3, 2]),
        g.data(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], &[6]).unwrap(),
    );
    let y = g.conv(x, k, Some(b), w).unwrap();
    let (x, k, b) = (
        ints(&mut g, &[1, 4, 3, 2]),
        ints(&mut g, &[4, 2, 3, 2]),
        g.data(&[0.0, 1.0, 2.0, 3.0], &[4]).unwrap(),
    );
    let t = g.conv_transpose(x, k, Some(b), w, 1).unwrap();
    let x = ints(&mut g, &[1, 2, 5, 5]);
    let a = g.avg_pool(x, &[3, 3], w).unwrap();
    let m = g.max_pool(x, &[3, 3], w).unwrap();
    g.realize(&[y, t, a, m]).unwrap();
    assert_eq!(g.shape(y).unwrap().as_slice(), [1, 6, 3, 3]);
    assert_eq!(
        g.read(y).unwrap(),
        [
            -9.0, -50.0, -15.0, -7.0, -2.0, -11.0, 4.0, -21.0, -21.0, -7.0, 13.0, 47.0, 5.0, 56.0,
            -8.0, -7.0, 5.0, -5.0, 6.0, 32.0, -1.0, -5.0, 15.0, 6.0, -7.0, 75.0, 0.0, 32.0, -8.0,
            22.0, 31.0, -1.0, 43.0, 1.0, 76.0, -6.0, -2.0, -28.0, -18.0, 0.0, 15.0, 36.0, -2.0,
            8.0, -4.0, -14.0, 7.0, 30.0, -31.0, -13.0, -26.0, -16.0, -16.0, 9.0
        ]
    );
    assert_eq!(g.shape(t).unwrap().as_slice(), [1, 4, 6, 3]);
    assert_eq!(
        g.read(t).unwrap(),
        [
            -21.0, -4.0, 10.0, 35.0, -17.0, -2.0, -14.0, 5.0, 28.0, -6.0, 1.0, 1.0, 4.0, -19.0,
            -20.0, -7.0, 12.0, -11.0, -18.0, -7.0, 7.0, 50.0, 19.0, -21.0, -1.0, -10.0, 13.0, 7.0,
            -31.0, 2.0, 5.0, -2.0, -3.0, -6.0, 29.0, 6.0, -4.0, 12.0, -8.0, 30.0, -13.0, 22.0,
            -1.0, 6.0, -5.0, -30.0, 8.0, 28.0, -9.0, 0.0, -2.0, 22.0, 18.0, -6.0, -7.0, 25.0, 5.0,
            11.0, 0.0, -9.0, -16.0, 7.0, -4.0, 4.0, -3.0, 6.0, 8.0, -11.0, -13.0, -16.0, 7.0, 5.0
        ]
    );
    let nines = [
        -2.0, 5.0, 5.0, -7.0, -4.0, -2.0, 0.0, -3.0, -4.0, 5.0, -1.0, 1.0, -2.0, -2.0, -8.0, -4.0,
        2.0, -8.0,
    ];
    for (a, n) in g.read(a).unwrap().iter().zip(nines) {
        assert!((a - n / 9.0).abs() < 1e-6);
    }
    assert_eq!(
        g.read(m).unwrap(),
        [
            4.0, 5.0, 5.0, 4.0, 4.0, 5.0, 3.0, 4.0, 2.0, 5.0, 4.0, 4.0, 5.0, 5.0, 4.0, 2.0, 5.0,
            1.0
        ]
    );
}

type Fun<'a> = &'a dyn Fn(&mut Engine, &[Lazy]) -> Result<Lazy>;

/// The value of `f`, its gradients, and those of the gradients' squares.
fn derivatives(shapes: &[Vec<usize>], f: Fun<'_>) -> Vec<Vec<f32>> {
    let mut g = Engine::new();
    let xs: Vec<Lazy> = shapes
        .iter()
        .enumerate()
        .map(|(i, s)| g.randn(i as u64, s).unwrap())
        .collect();
    let y = f(&mut g, &xs).unwrap();
    let s = g.shape(y).unwrap();
    let r = g.randn(99, s.as_slice()).unwrap();
    let y2 = g.mul(y, y).unwrap();
    let l = g.mul(y2, r).unwrap();
    let l = g.sum(l, &[]).unwrap();
    let first = g.grad(l, &xs).unwrap();
    let mut all = g.scalar(0.0).unwrap();
    for &d in &first {
        let d2 = g.mul(d, d).unwrap();
        let d2 = g.sum(d2, &[]).unwrap();
        all = g.add(all, d2).unwrap();
    }
    let second = g.grad(all, &xs).unwrap();
    let out = [&[y][..], &first, &second].concat();
    g.realize(&out).unwrap();
    out.iter().map(|&t| g.read(t).unwrap().to_vec()).collect()
}

fn agree(what: &str, shapes: &[Vec<usize>], f: Fun<'_>, h: Fun<'_>) {
    let (a, b) = (derivatives(shapes, f), derivatives(shapes, h));
    for (i, (a, b)) in a.iter().zip(&b).enumerate() {
        assert_eq!(a.len(), b.len());
        let size = b.iter().fold(1.0f32, |m, v| m.max(v.abs()));
        for (a, b) in a.iter().zip(b) {
            assert!((a - b).abs() <= 3e-6 * size, "{what}, output {i}: {a} {b}");
        }
    }
}

#[test]
fn convolutions_are_products_of_windows() {
    type Case<'a> = (usize, usize, usize, &'a [usize], &'a [usize], Window);
    let sizes: [Case<'_>; 7] = [
        (
            2,
            3,
            4,
            &[11],
            &[3],
            Window {
                stride: 2,
                padding: 1,
                ..Window::default()
            },
        ),
        (
            3,
            12,
            9,
            &[8, 9],
            &[3, 3],
            Window {
                padding: 1,
                ..Window::default()
            },
        ),
        (
            2,
            16,
            24,
            &[7, 6],
            &[3, 3],
            Window {
                groups: 2,
                padding: 2,
                ..Window::default()
            },
        ),
        (
            2,
            4,
            6,
            &[9, 8],
            &[2, 3],
            Window {
                groups: 2,
                stride: 2,
                dilation: 2,
                ..Window::default()
            },
        ),
        (2, 5, 3, &[6, 6], &[1, 1], Window::default()),
        (
            1,
            2,
            3,
            &[5, 6, 4],
            &[2, 3, 2],
            Window {
                stride: 2,
                padding: 1,
                ..Window::default()
            },
        ),
        (
            2,
            6,
            6,
            &[7, 7],
            &[3, 3],
            Window {
                groups: 6,
                padding: 1,
                ..Window::default()
            },
        ),
    ];
    for (n, c, m, image, kernel, w) in sizes {
        let g0 = w.groups;
        let shapes = [
            [&[n, c], image].concat(),
            [&[m, c / g0], kernel].concat(),
            vec![m],
        ];
        let taps: usize = kernel.iter().product();
        let s = kernel.len();
        agree(
            "conv",
            &shapes,
            &|g, x| g.conv(x[0], x[1], Some(x[2]), w),
            &|g, x| {
                let v = g.unfold(x[0], kernel, w, 0.0)?;
                let o = g.shape(v)?.as_slice()[2 + s..].to_vec();
                let oo: usize = o.iter().product();
                let v = g.reshape(v, &[n, g0, c / g0 * taps, oo])?;
                let k = g.reshape(x[1], &[g0, m / g0, c / g0 * taps])?;
                let y = g.matmul(k, v)?;
                let y = g.reshape(y, &[&[n, m], &o[..]].concat())?;
                let b = g.reshape(x[2], &[&[m][..], &vec![1; s]].concat())?;
                g.add(y, b)
            },
        );
        // Transposed, from the output's shape back to the image's.
        let mut g = Engine::new();
        let x = g.randn(0, &shapes[0]).unwrap();
        let k = g.randn(1, &shapes[1]).unwrap();
        let y = g.conv(x, k, None, w).unwrap();
        let o = g.shape(y).unwrap().as_slice()[2..].to_vec();
        let oo: usize = o.iter().product();
        let shapes = [
            [&[n, m], &o[..]].concat(),
            [&[m, c / g0], kernel].concat(),
            vec![c],
        ];
        agree(
            "transposed conv",
            &shapes,
            &|g, x| g.conv_transpose(x[0], x[1], Some(x[2]), w, 0),
            &|g, x| {
                let v = g.reshape(x[0], &[n, g0, m / g0, oo])?;
                let k = g.reshape(x[1], &[g0, m / g0, c / g0 * taps])?;
                let k = g.transpose(k)?;
                let v = g.matmul(k, v)?;
                let v = g.reshape(v, &[&[n, c], kernel, &o[..]].concat())?;
                // The image without what no window of a stride reaches.
                let reach: Vec<usize> = (0..s)
                    .map(|d| {
                        (o[d] - 1) * w.stride.max(1) + w.dilation * (kernel[d] - 1) + 1
                            - 2 * w.padding
                    })
                    .collect();
                let y = g.fold(v, &reach, kernel, w)?;
                let b = g.reshape(x[2], &[&[c][..], &vec![1; s]].concat())?;
                g.add(y, b)
            },
        );
    }
}

#[test]
fn pools_reduce_windows() {
    for (kernel, w) in [
        (&[2usize, 2][..], Window::default()),
        (&[3, 2], Window::default()),
        (
            &[3, 3],
            Window {
                stride: 2,
                padding: 1,
                ..Window::default()
            },
        ),
        (
            &[3],
            Window {
                stride: 1,
                padding: 1,
                dilation: 2,
                ..Window::default()
            },
        ),
        (
            &[2, 2, 2],
            Window {
                stride: 1,
                ..Window::default()
            },
        ),
    ] {
        let shapes = [vec![2, 3, 8, 9, 7]];
        let s = kernel.len();
        let own = |g: &mut Engine, x: Lazy, fill: f32| -> Result<(Lazy, Vec<usize>)> {
            if w.stride != 0 || kernel.iter().all(|&k| k == kernel[0]) {
                let stride = if w.stride == 0 { kernel[0] } else { w.stride };
                let v = g.unfold(x, kernel, Window { stride, ..w }, fill)?;
                return Ok((v, (5 - s..5).collect()));
            }
            // Windows of 3 × 2 that tile the last two dimensions.
            let x = g.shrink(x, &[0; 5], &[2, 3, 8, 9, 6])?;
            let v = g.reshape(x, &[2, 3, 8, 3, 3, 3, 2])?;
            Ok((v, vec![4, 6]))
        };
        agree(
            "max pool",
            &shapes,
            &|g, x| g.max_pool(x[0], kernel, w),
            &|g, x| {
                let (v, axes) = own(g, x[0], f32::NEG_INFINITY)?;
                g.max(v, &axes)
            },
        );
        agree(
            "avg pool",
            &shapes,
            &|g, x| g.avg_pool(x[0], kernel, w),
            &|g, x| {
                let (v, axes) = own(g, x[0], 0.0)?;
                g.mean(v, &axes)
            },
        );
    }
}

#[test]
fn windows_that_do_not_fit_are_refused() {
    let mut g = Engine::new();
    let x = g.randn(1, &[2, 4, 5, 5]).unwrap();
    let k = g.randn(1, &[4, 4, 3, 3]).unwrap();
    let i = g.full_i32(1, &[2, 4, 5, 5]).unwrap();
    let w = Window::default();
    assert!(g.conv(x, k, Some(x), w).is_err());
    assert!(g.conv(i, k, None, w).is_err());
    assert!(g.conv(k, x, None, w).is_err());
    assert!(g.conv(x, k, None, Window { groups: 3, ..w }).is_err());
    assert!(g.conv(x, k, None, Window { dilation: 3, ..w }).is_err());
    assert!(g
        .conv(
            x,
            k,
            None,
            Window {
                dilation: usize::MAX,
                ..w
            }
        )
        .is_err());
    assert!(g
        .conv(
            x,
            k,
            None,
            Window {
                padding: usize::MAX,
                ..w
            }
        )
        .is_err());
    assert!(g
        .conv_transpose(x, k, None, Window { padding: 9, ..w }, 0)
        .is_err());
    assert!(g.conv_transpose(x, k, None, w, 1).is_err());
    assert!(g.max_pool(x, &[2, 2], Window { padding: 2, ..w }).is_err());
    assert!(g.max_pool(x, &[0, 2], w).is_err());
    assert!(g.max_pool(x, &[], w).is_err());
    assert!(g.unfold(x, &[1; 5], w, 0.0).is_err());
    assert!(g.fold(x, &[5], &[2], w).is_err());
    // No images are an empty result, and no channels a zero one.
    let none = g.full(1.0, &[0, 4, 5, 5]).unwrap();
    let y = g.conv(none, k, None, w).unwrap();
    let (x0, k0) = (
        g.full(1.0, &[1, 0, 5, 5]).unwrap(),
        g.full(1.0, &[2, 0, 3, 3]).unwrap(),
    );
    let z = g.conv(x0, k0, None, w).unwrap();
    g.realize(&[y, z]).unwrap();
    assert!(g.read(y).unwrap().is_empty());
    assert_eq!(g.read(z).unwrap(), [0.0; 18]);
}
