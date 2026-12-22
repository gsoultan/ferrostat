/// Powers of ten that `f64` holds exactly.
const TENS: [f64; 23] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
    1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
];

/// Eight digits at once, or `None` if `w` holds anything else.
#[inline(always)]
fn eight(w: u64) -> Option<u64> {
    const ZEROS: u64 = 0x3030_3030_3030_3030;
    let d = w.wrapping_sub(ZEROS);
    if (w.wrapping_add(0x4646_4646_4646_4646) | d) & 0x8080_8080_8080_8080 != 0 {
        return None;
    }
    let d = d.wrapping_mul(10).wrapping_add(d >> 8);
    const MASK: u64 = 0x0000_00ff_0000_00ff;
    let a = (d & MASK).wrapping_mul(0x000f_4240_0000_0064);
    let b = (d >> 16 & MASK).wrapping_mul(0x0000_2710_0000_0001);
    Some(a.wrapping_add(b) >> 32)
}

/// Adds the digits at `b[at..]` to `m`; returns where they end.
#[inline(always)]
fn digits(b: &[u8], mut at: usize, m: &mut u64) -> usize {
    while let Some(w) = b.get(at..).and_then(|b| b.first_chunk::<8>()) {
        let Some(v) = eight(u64::from_le_bytes(*w)) else {
            break;
        };
        *m = m.wrapping_mul(100_000_000).wrapping_add(v);
        at += 8;
    }
    while let Some(d) = b.get(at).map(|c| c.wrapping_sub(b'0')).filter(|&d| d < 10) {
        *m = m.wrapping_mul(10).wrapping_add(d.into());
        at += 1;
    }
    at
}

/// The number at the start of `b`, rounded to the nearest `f32`, and where
/// it ends, if it is one that is quickly read. Then no digit follows.
#[inline]
pub(super) fn quick(b: &[u8]) -> Option<(f32, usize)> {
    let neg = b.first() == Some(&b'-');
    let from = usize::from(neg);
    let mut m = 0;
    let mut at = digits(b, from, &mut m);
    let mut count = at - from;
    let mut exp = 0;
    if b.get(at) == Some(&b'.') {
        let end = digits(b, at + 1, &mut m);
        exp = at + 1 - end;
        count += end - at - 1;
        at = end;
        exp = exp.wrapping_neg();
    }
    // More digits might not fit, and an exponent is for the slow path.
    if count == 0 || count > 19 || m > 1 << 53 || exp > 22 {
        return None;
    }
    if matches!(b.get(at), Some(b'e' | b'E')) {
        return None;
    }
    // Both are exact, so the quotient is the nearest f64 to the number.
    let v = m as f64 / TENS[exp];
    // Rounded again, it is the nearest f32, but where it is halfway between
    // two: the number may lie on either side.
    if v.to_bits() & 0x1fff_ffff == 0x1000_0000 || (v < 1e-30 && m != 0) {
        return None;
    }
    let v = v as f32;
    Some((if neg { -v } else { v }, at))
}

/// The number that is all of `b`.
pub(super) fn parse(b: &[u8]) -> Option<f32> {
    match quick(b) {
        Some((v, n)) if n == b.len() => Some(v),
        _ => std::str::from_utf8(b).ok()?.parse().ok(),
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::parse;
    use crate::random::Rng;

    #[test]
    fn numbers_are_those_of_the_standard_library() {
        let mut rng = Rng::seed_from_u64(9);
        let check = |s: String| {
            let want = s.parse::<f32>().ok().map(f32::to_bits);
            assert_eq!(parse(s.as_bytes()).map(f32::to_bits), want, "{s}");
        };
        for s in [
            "",
            "-",
            ".",
            "-.",
            "1.",
            ".5",
            "-0",
            "0.0",
            "1e5",
            "1e-50",
            "+3",
            "1e",
            "nan",
            "inf",
            "1.5x",
            "--1",
            "1.2.3",
            "16777217",
            "16777219.0",
            "9007199254740993",
            " 1",
            "123456789012345678901234567890",
            "0.000000000000000000000000000001",
            "1,2",
            "0.1234567890123456789",
            "340282356779733661637539395458142568448",
        ] {
            check(s.into());
        }
        for _ in 0..200_000 {
            let v = rng.next_u64();
            check(match v % 6 {
                0 => format!("{}", f32::from_bits((v >> 32) as u32)),
                1 => format!(
                    "{:.*}",
                    (v >> 8 & 15) as usize,
                    (v >> 32) as f64 / 65_536.0 - 9e3
                ),
                2 => format!("{}", (v >> 20).cast_signed() - (1 << 43)),
                3 => format!("{}.{}", v >> 40, v >> 8 & 0xffff_ffff),
                // Halfway between two of them, or nearly.
                4 => format!("{}.5", (v >> 40) + (1 << 23)),
                _ => format!("{}.4999999{}", (v >> 40) + (1 << 23), v >> 56),
            });
        }
    }
}
