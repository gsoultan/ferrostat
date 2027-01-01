use std::path::{Path, PathBuf};

/// Compiles the library that stands in for a GPU's into `dir`, and makes
/// the drivers load it. Without a C++ compiler there is none.
pub fn build(dir: &Path) -> Option<PathBuf> {
    std::fs::create_dir_all(dir).unwrap();
    let lib = dir.join(format!("device.{}.so", std::process::id()));
    let source = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fake_gpu/device.cpp");
    let status = std::process::Command::new("c++")
        .args(["-O3", "-march=native", "-ffp-contract=off"])
        .args(["-shared", "-fPIC", "-U_FORTIFY_SOURCE"])
        // Its functions call each other even where the driver that they stand
        // in for is loaded too.
        .args(["-Wl,-Bsymbolic", "-o"])
        .args([&lib, Path::new(source)])
        .status()
        .ok()?;
    assert!(status.success(), "the stand-in for a GPU does not compile");
    std::env::set_var("FAKE_GPU_DIR", dir);
    for l in ["CUDA", "NVRTC", "HIP", "HIPRTC", "CUBLAS", "HIPBLAS"] {
        std::env::set_var(format!("FERROSTAT_{l}"), &lib);
    }
    Some(lib)
}
