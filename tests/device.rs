//! Engines and models on a GPU: the one of `tests/fake_gpu/device.cpp`,
//! which compiles kernels for the CPU.
#![cfg(target_os = "linux")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrostat::engine::{default_device, set_default_device, Device, Engine};
use ferrostat::llm::Pretrained;
use ferrostat::StatError;
use std::path::Path;

#[path = "fake_gpu/build.rs"]
mod build;

fn logits() -> Vec<f32> {
    let file = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/llm/qwen3-exact.mim"
    );
    let mut m = Pretrained::open(file).unwrap();
    m.dequantize().unwrap();
    m.start(16).unwrap();
    let mut out = m.feed(&[1, 5, 9, 2]).unwrap().to_vec();
    for t in [3, 8] {
        out.extend(m.feed(&[t]).unwrap());
    }
    out
}

/// One test: the default device is the whole program's.
#[test]
fn a_device_is_chosen() {
    if !Path::new("/dev/nvidiactl").exists() {
        let r = Engine::on(Device::Cuda(0));
        assert!(matches!(r, Err(StatError::Unsupported(_))));
    }
    assert!(Engine::on(Device::Metal).is_err());
    let want = logits();

    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("fake_gpu");
    let Some(lib) = build::build(&dir) else {
        eprintln!("no C++ compiler to make a device");
        return;
    };
    for d in [Device::Cuda(0), Device::Rocm(1)] {
        assert!(matches!(
            Engine::on(Device::Rocm(9)),
            Err(StatError::Unsupported(_))
        ));
        assert_eq!(set_default_device(d).unwrap(), Device::Cpu);
        assert!(set_default_device(Device::Metal).is_err());
        assert_eq!(default_device(), d);
        assert_eq!(Engine::new().device(), d);
        let got = logits();
        assert_eq!(set_default_device(Device::Cpu).unwrap(), d);
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() < 2e-5, "{d:?}: {g}, not {w}");
        }
    }
    std::fs::remove_file(lib).unwrap();
}
