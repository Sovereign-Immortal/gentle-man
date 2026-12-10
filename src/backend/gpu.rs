//! NVIDIA CUDA GPU backend.
//!
//! Compile with the `cuda` feature and pass `--device gpu`:
//!
//! ```text
//! cargo run --release --features cuda -- bert --device gpu
//! ```
//!
//! Requires a working CUDA toolkit matching your Candle / driver setup.

use anyhow::{bail, Result};
use candle_core::Device;

/// Build a CUDA device (GPU 0).
pub fn create_device() -> Result<Device> {
    #[cfg(feature = "cuda")]
    {
        println!("backend: CUDA GPU 0");
        // `new_cuda(0)` picks the first NVIDIA GPU. Change the index if needed.
        let device = Device::new_cuda(0)?;
        Ok(device)
    }

    #[cfg(not(feature = "cuda"))]
    {
        bail!(
            "GPU requested, but this binary was built without the `cuda` feature.\n\
             Rebuild with: cargo run --release --features cuda -- <subcommand> --device gpu"
        );
    }
}