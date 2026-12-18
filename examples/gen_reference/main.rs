//! Generates ferrostat's reference test tables in pure Rust, using the
//! crate's own 512-bit [`BigFloat`](ferrostat::bigfloat) arithmetic as the
//! oracle. No Python, no third-party crates.
//!
//! ```text
//! cargo run --release --features bigfloat --example gen_reference -- data \
//!     > tests/reference/data.rs
//! cargo run --release --features bigfloat --example gen_reference -- distributions \
//!     > tests/reference/distributions.rs
//! cargo run --release --features bigfloat --example gen_reference -- resampling \
//!     > tests/reference/resampling.rs
//! cargo run --release --features bigfloat --example gen_reference -- hypothesis \
//!     > tests/reference/hypothesis.rs
//! cargo run --release --features bigfloat --example gen_reference -- hypothesis_extra \
//!     > tests/reference/hypothesis_extra.rs
//! cargo run --release --features bigfloat --example gen_reference -- hypothesis_more \
//!     > tests/reference/hypothesis_more.rs
//! rustfmt --edition 2021 tests/reference/*.rs
//! ```
//!
//! Every expected value is computed at 512 bits and rounded once to `f64`,
//! so the tables hold the correctly rounded answers. Where a table
//! reproduces another library's *definition* (NumPy's quantile methods and
//! histogram bin rules, Python's `statistics` module), the definition is
//! followed exactly, including its `f64` index arithmetic, and only the
//! interpolation is done in high precision.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::too_many_lines,
    clippy::cast_possible_wrap,
    clippy::unreachable
)]

mod data;
mod dist;
mod hyp_inputs;
mod hypothesis;
mod hypothesis_extra;
mod hypothesis_more;
mod inputs;
mod mp;
mod resampling;

fn main() {
    let which = std::env::args().nth(1).unwrap_or_default();
    match which.as_str() {
        "data" => data::run(),
        "distributions" => dist::run(),
        "resampling" => resampling::run(),
        "hypothesis" => hypothesis::run(),
        "hypothesis_extra" => hypothesis_extra::run(),
        "hypothesis_more" => hypothesis_more::run(),
        _ => {
            eprintln!("usage: gen_reference data|distributions|resampling|hypothesis|hypothesis_extra|hypothesis_more");
            std::process::exit(2);
        }
    }
}
