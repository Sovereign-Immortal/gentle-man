//! CPU backend.
//!
//! Use this while learning, debugging, or when you do not have an NVIDIA GPU.
//! Candle runs tensor math on the CPU. It is slower than CUDA for large models,
//! but DistilBERT on a small parquet often finishes in minutes.

use anyhow::Result;
use candle_core::Device;

/// Build a CPU device.
pub fn create_device() -> Result<Device> {
    println!("backend: CPU");
    Ok(Device::Cpu)
}