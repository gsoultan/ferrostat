//! Decompressors against files made by zlib, libsnappy and libzstd.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrostat::codec::{gunzip, snappy, zstd, Gunzip};
use ferrostat::random::Rng;
use ferrostat::Result;
use std::fmt::Write as _;
use std::io::Read;

const GZ: &[u8] = include_bytes!("fixtures/lines.gz");
const SNAPPY: &[u8] = include_bytes!("fixtures/lines.snappy");
const ZST: &[u8] = include_bytes!("fixtures/lines.zst");

type Codec = fn(&[u8], &mut Vec<u8>, usize) -> Result<()>;
const ALL: [(&[u8], Codec); 3] = [(GZ, gunzip), (SNAPPY, snappy), (ZST, zstd)];

fn lines() -> Vec<u8> {
    let mut s = String::new();
    for i in 0..3000 {
        writeln!(s, "{i} squared is {}", i * i).unwrap();
    }
    s.into_bytes()
}

#[test]
fn files_of_the_reference_libraries_are_read() {
    let want = lines();
    for (src, f) in ALL {
        let mut out = b"before".to_vec();
        f(src, &mut out, want.len()).unwrap();
        assert_eq!(&out[..6], b"before");
        assert!(out[6..] == want);
        // One byte too many is an error.
        assert!(f(src, &mut Vec::new(), want.len() - 1).is_err());
    }
    let mut out = Vec::new();
    // A stream that gives a few bytes at a time, read a few at a time.
    let mut r = Gunzip::new(
        GZ.chunks(7)
            .fold(Box::new(std::io::empty()) as Box<dyn Read>, |a, b| {
                Box::new(a.chain(b))
            }),
    );
    let mut buf = [0; 1000];
    loop {
        let n = r.read(&mut buf).unwrap();
        if n == 0 {
            break;
        }
        out.extend_from_slice(&buf[..n]);
    }
    assert!(out == want);
}

#[test]
fn damaged_data_is_an_error_or_other_data() {
    let want = lines();
    let mut rng = Rng::seed_from_u64(3);
    let mut out = Vec::new();
    for (k, (src, f)) in ALL.into_iter().enumerate() {
        for _ in 0..if cfg!(debug_assertions) { 150 } else { 1500 } {
            let mut b = src.to_vec();
            let at = (rng.next_u64() % b.len() as u64) as usize;
            match rng.next_u64() % 3 {
                0 => b.truncate(at),
                1 => b[at] ^= 1 << (rng.next_u64() % 8),
                _ => b.insert(at, rng.next_u64() as u8),
            }
            out.clear();
            let r = f(&b, &mut out, 1 << 20);
            assert!(out.len() <= 1 << 20);
            // Its checksum finds what a member's data has wrong.
            if k == 0 && r.is_ok() && out != want {
                assert!(want.starts_with(&out));
            }
        }
    }
}

#[test]
fn small_streams_that_claim_much_take_little() {
    // Snappy: a size of 4 GiB, and nothing after it.
    assert!(snappy(&[0xff, 0xff, 0xff, 0xff, 0x0f], &mut Vec::new(), usize::MAX).is_err());
    // Zstandard: a frame of 2⁶⁰ bytes whose only block has one.
    let mut b = vec![0x28, 0xb5, 0x2f, 0xfd, 0xe0];
    b.extend_from_slice(&(1u64 << 60).to_le_bytes());
    b.extend_from_slice(&[0x09, 0, 0, b'x']);
    let mut out = Vec::new();
    assert!(zstd(&b, &mut out, usize::MAX).is_err());
    assert!(out.capacity() < 1 << 20);
    for (_, f) in ALL {
        assert!(f(&[1, 2, 3], &mut out, 100).is_err());
    }
    assert!(zstd(&[], &mut out, 100).is_ok());
}
