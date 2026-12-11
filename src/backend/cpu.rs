//! CPU backend using Burn's `NdArray`.
//!
//! Good for learning and debugging. Slower than CUDA for large models, but our
//! tiny from-scratch nets are meant to run here.

use burn::backend::{Autodiff, NdArray};
use burn::prelude::Backend;

/// Autodiff-enabled CPU backend used for training.
pub type TrainBackend = Autodiff<NdArray>;
/// Inference / eval backend (no grad graph).
pub type InferBackend = NdArray;

pub fn device() -> <TrainBackend as Backend>::Device {
    println!("backend: CPU (burn NdArray)");
    Default::default()
}

pub fn infer_device() -> <InferBackend as Backend>::Device {
    println!("backend: CPU (burn NdArray, inference)");
    Default::default()
}