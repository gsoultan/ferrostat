use super::Tensors;
use crate::codec::gunzip;
use crate::error::{Result, StatError};
use crate::tensor::Tensor;
use std::path::Path;

const BAD: StatError = StatError::InvalidParameter("not an IDX file of bytes, or a damaged one");

/// Reads an IDX file of bytes, as MNIST's are, compressed with gzip or not:
/// its dimensions and its values. If there is no file at `path`, the one
/// with `.gz` added is read.
///
/// # Errors
///
/// [`StatError::Io`] if the file cannot be read,
/// [`StatError::InvalidParameter`] if it is not such a file.
pub fn read_idx(path: impl AsRef<Path>) -> Result<(Vec<usize>, Vec<u8>)> {
    let path = path.as_ref();
    let mut b = match std::fs::read(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            let mut gz = path.as_os_str().to_owned();
            gz.push(".gz");
            std::fs::read(gz)
        }
        r => r,
    }?;
    if b.starts_with(&[0x1f, 0x8b]) {
        let mut out = Vec::new();
        gunzip(&b, &mut out, 1 << 30)?;
        b = out;
    }
    let (&[0, 0, 8, rank], rest) = b.split_first_chunk::<4>().ok_or(BAD)? else {
        return Err(BAD);
    };
    let rank = usize::from(rank);
    let (dims, _) = rest.as_chunks::<4>();
    let dims = dims.get(..rank).ok_or(BAD)?;
    let dims: Vec<usize> = dims
        .iter()
        .map(|d| u32::from_be_bytes(*d) as usize)
        .collect();
    let n = dims.iter().try_fold(1usize, |a, &d| a.checked_mul(d));
    let from = 4 + 4 * rank;
    if n != Some(b.len() - from) {
        return Err(BAD);
    }
    b.drain(..from);
    Ok((dims, b))
}

/// The handwritten digits of MNIST, from its four files in `dir`, which
/// have their usual names (`train-images-idx3-ubyte` and so on), with `.gz`
/// or without. Returns those to train with and those to test with: images
/// `[n, 1, 28, 28]` in `[0, 1]`, and the digits.
///
/// The files are at <https://ossci-datasets.s3.amazonaws.com/mnist/>.
///
/// # Errors
///
/// As [`read_idx`], and [`StatError::DimensionMismatch`] if there are not as
/// many digits as images.
pub fn mnist(dir: impl AsRef<Path>) -> Result<(Tensors, Tensors)> {
    let load = |name: &str| {
        let file = |part: &str| dir.as_ref().join(format!("{name}-{part}-ubyte"));
        let (dims, pixels) = read_idx(file("images-idx3"))?;
        let &[n, h, w] = &dims[..] else {
            return Err(BAD);
        };
        let x = pixels.iter().map(|&p| f32::from(p) / 255.0).collect();
        let (dims, digits) = read_idx(file("labels-idx1"))?;
        if dims.len() != 1 {
            return Err(BAD);
        }
        let y: Vec<usize> = digits.iter().map(|&d| d.into()).collect();
        Tensors::new(Tensor::from_vec(&[n, 1, h, w], x)?, y)
    };
    Ok((load("train")?, load("t10k")?))
}
