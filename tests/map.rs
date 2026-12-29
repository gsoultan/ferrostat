//! Files in memory, and tensors of the lazy engine that lie in them.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![allow(unsafe_code)]

use ferrostat::engine::{DType, Engine};
use ferrostat::map::Map;

fn file(name: &str, b: &[u8]) -> std::path::PathBuf {
    let p = std::env::temp_dir().join(format!("ferrostat-{}-{name}", std::process::id()));
    std::fs::write(&p, b).unwrap();
    p
}

fn both(name: &str, b: &[u8]) -> [Map; 4] {
    let p = file(name, b);
    // SAFETY: nobody writes to the file, which only this test knows.
    let m = [
        unsafe { Map::open(&p) }.unwrap(),
        Map::read(&p).unwrap(),
        Map::from_bytes(b).unwrap(),
        Map::keep(b.to_vec()),
    ];
    // Unlinked, the pages stay.
    #[cfg(unix)]
    std::fs::remove_file(&p).unwrap();
    m
}

#[test]
fn maps_hold_the_bytes_of_the_file() {
    for n in [0usize, 1, 3, 4, 7, 65535, 65536, 65537, 200_003] {
        #[allow(clippy::cast_possible_truncation)]
        let b: Vec<u8> = (0..n).map(|i| (i * 7 + i / 251) as u8).collect();
        for m in both(&n.to_string(), &b) {
            assert_eq!(m.bytes(), b);
            assert_eq!((m.len(), m.is_empty()), (n, n == 0));
            assert!(m.floats(0, n / 4).unwrap().len() == n / 4);
            assert!(m.floats(0, n / 4 + 1).is_err());
            assert!(m.floats(usize::MAX, 2).is_err());
            assert!(m.floats(4, usize::MAX / 2).is_err());
            if n > 8 {
                assert!(m.floats(2, 1).is_err());
            }
        }
    }
    assert!(Map::read("/no/such/file").is_err());
    // SAFETY: there is no such file.
    assert!(unsafe { Map::open("/no/such/file") }.is_err());
    assert!(Map::read(std::env::temp_dir()).is_err());
}

#[test]
fn tensors_read_a_file_in_place() {
    let v: Vec<f32> = (0..1001u16).map(|i| f32::from(i) * 0.5).collect();
    let mut b: Vec<u8> = vec![9; 6];
    b.extend(v.iter().flat_map(|x| x.to_le_bytes()));
    let half: Vec<u8> = [0x3C00u16, 0x4000, 0x4200]
        .iter()
        .flat_map(|h| h.to_le_bytes())
        .collect();
    b.extend([0, 0]);
    let at_half = b.len();
    b.extend(&half);
    // Bytes 8.. hold floats 0.5 of the way: a second, aligned copy.
    while !b.len().is_multiple_of(4) {
        b.push(0);
    }
    let at = b.len();
    b.extend(v.iter().flat_map(|x| x.to_le_bytes()));
    for m in both("tensor", &b) {
        let mut g = Engine::new();
        let x = g.mapped(&m, at, DType::F32, &[7, 143]).unwrap();
        assert_eq!(g.memory(), 0);
        let u = g.mapped(&m, 6, DType::F32, &[1001]).unwrap();
        assert_eq!(g.memory(), 4004);
        assert_eq!((g.read(x).unwrap(), g.read(u).unwrap()), (&v[..], &v[..]));
        let h = g.mapped(&m, at_half, DType::F16, &[3]).unwrap();
        let mut o = [0.0; 3];
        g.read_floats(h, &mut o).unwrap();
        assert_eq!(o, [1.0, 2.0, 3.0]);
        assert!(g.mapped(&m, at + 4, DType::F32, &[1001]).is_err());
        assert!(g.mapped(&m, usize::MAX, DType::F32, &[1]).is_err());

        // A step reads it, and writes a copy.
        let k = g.mark();
        let y = g.mul_scalar(x, 2.0).unwrap();
        g.realize(&[y]).unwrap();
        assert!(g
            .read(y)
            .unwrap()
            .iter()
            .zip(&v)
            .all(|(a, b)| *a == b * 2.0));
        g.assign(x, y).unwrap();
        let z = g.add_scalar(x, 1.0).unwrap();
        g.realize(&[z]).unwrap();
        assert!(g
            .read(z)
            .unwrap()
            .iter()
            .zip(&v)
            .all(|(a, b)| *a == b + 1.0));
        assert!(g
            .read(x)
            .unwrap()
            .iter()
            .zip(&v)
            .all(|(a, b)| *a == b * 2.0));
        assert_eq!(m.floats(at, 1001).unwrap(), v);
        g.release(k).unwrap();
        g.set(x, &v).unwrap();
        assert_eq!(g.read(x).unwrap(), v);
    }
}

#[test]
fn a_released_mapping_is_unmapped() {
    let b: Vec<u8> = vec![0; 4096];
    let [m, ..] = both("release", &b);
    let mut g = Engine::new();
    for _ in 0..100 {
        let k = g.mark();
        let x = g.mapped(&m, 0, DType::BF16, &[2048]).unwrap();
        let y = g.exp(x).unwrap();
        let s = g.sum(y, &[]).unwrap();
        g.realize(&[s]).unwrap();
        assert_eq!(g.read(s).unwrap(), [2048.0]);
        g.release(k).unwrap();
    }
    assert_eq!(g.plans_made(), 1);
}

#[test]
fn what_is_kept_is_neither_copied_nor_dropped_too_soon() {
    let owner: std::sync::Arc<[u8]> = vec![7u8; 100].into();
    let m = Map::keep(std::sync::Arc::clone(&owner));
    let other = m.clone();
    drop(m);
    assert_eq!(other.bytes().as_ptr(), owner.as_ptr());
    assert_eq!(std::sync::Arc::strong_count(&owner), 2);
    drop(other);
    assert_eq!(std::sync::Arc::strong_count(&owner), 1);

    // Weights that don't start where floats may are copied.
    struct Later(Vec<u8>);
    impl AsRef<[u8]> for Later {
        fn as_ref(&self) -> &[u8] {
            &self.0[1..]
        }
    }
    let v: Vec<f32> = (0..50u16).map(f32::from).collect();
    let mut b = vec![0u8];
    b.extend(v.iter().flat_map(|x| x.to_le_bytes()));
    let mut g = Engine::new();
    let x = g
        .mapped(&Map::keep(Later(b)), 0, DType::F32, &[50])
        .unwrap();
    assert_eq!(g.read(x).unwrap(), v);
}
