//! Device selection: CPU vs NVIDIA GPU.
//!
//! Training code in `bert` / `slm` never hard-codes a device. It calls
//! [`select_device`] and receives a Candle [`Device`]. That keeps the learning
//! material focused on ML while still showing how backends are swapped.
//!
//! - [`cpu`] — always available
//! - [`gpu`] — CUDA, compiled only with `--features cuda`

pub mod cpu;
pub mod gpu;

use anyhow::Result;
use candle_core::Device;

/// CLI / API choice for where tensors live and kernels run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceKind {
    Cpu,
    Gpu,
}

/// Create a Candle device for the requested kind.
pub fn select_device(kind: DeviceKind) -> Result<Device> {
    match kind {
        DeviceKind::Cpu => cpu::create_device(),
        DeviceKind::Gpu => gpu::create_device(),
    }
}