//! Device selection: CPU (NdArray) vs NVIDIA GPU (CUDA).
//!
//! Training code is generic over Burn's `Backend`. These modules only choose
//! which concrete backend to launch.
//!
//! - [`cpu`] — always available
//! - [`gpu`] — CUDA, compiled with `--features cuda`

pub mod cpu;
pub mod gpu;

/// CLI / API choice for where tensors live.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceKind {
    Cpu,
    Gpu,
}

impl DeviceKind {
    pub fn from_str_arg(s: &str) -> anyhow::Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "cpu" => Ok(Self::Cpu),
            "gpu" | "cuda" => Ok(Self::Gpu),
            other => anyhow::bail!("unknown device `{other}` (use cpu or gpu)"),
        }
    }
}