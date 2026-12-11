//! NVIDIA CUDA GPU backend.
//!
//! Build with:
//!
//! ```text
//! cargo run --release --features cuda -- bert --device gpu
//! ```

use anyhow::Result;
#[cfg(not(feature = "cuda"))]
use anyhow::bail;

/// Run a closure with the CUDA training backend when the `cuda` feature is on.
pub fn run_train<R>(f: impl FnOnce() -> R) -> Result<R> {
    #[cfg(feature = "cuda")]
    {
        println!("backend: CUDA GPU (burn Cuda + Autodiff)");
        Ok(f())
    }

    #[cfg(not(feature = "cuda"))]
    {
        let _ = f;
        bail!(
            "GPU requested, but this binary was built without the `cuda` feature.\n\
             Rebuild with: cargo run --release --features cuda -- <cmd> --device gpu"
        );
    }
}

#[cfg(feature = "cuda")]
pub mod cuda_types {
    use burn::backend::{Autodiff, Cuda};
    use burn::prelude::Backend;

    pub type TrainBackend = Autodiff<Cuda<f32, i32>>;
    pub type InferBackend = Cuda<f32, i32>;

    pub fn device() -> <TrainBackend as Backend>::Device {
        Default::default()
    }

    pub fn infer_device() -> <InferBackend as Backend>::Device {
        Default::default()
    }
}