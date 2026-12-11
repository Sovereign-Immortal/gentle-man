//! Save / load Burn model records plus a small JSON sidecar.
//!
//! Burn stores weights via a [`Recorder`]. We also write metadata so you know
//! which track / hyperparams produced a checkpoint.

use anyhow::{Context, Result};
use burn::module::Module;
use burn::prelude::*;
use burn::record::{CompactRecorder, Recorder};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointMeta {
    pub track: String,
    pub notes: String,
    pub epoch: usize,
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub max_seq_length: usize,
}

pub fn ensure_dir(dir: impl AsRef<Path>) -> Result<PathBuf> {
    let dir = dir.as_ref().to_path_buf();
    fs::create_dir_all(&dir)
        .with_context(|| format!("could not create {}", dir.display()))?;
    Ok(dir)
}

pub fn meta_path(dir: impl AsRef<Path>) -> PathBuf {
    dir.as_ref().join("meta.json")
}

pub fn model_path(dir: impl AsRef<Path>) -> PathBuf {
    // CompactRecorder appends its own extension; we pass a stem path.
    dir.as_ref().join("model")
}

pub fn save_meta(dir: impl AsRef<Path>, meta: &CheckpointMeta) -> Result<()> {
    let path = meta_path(dir);
    let json = serde_json::to_string_pretty(meta)?;
    fs::write(&path, json).with_context(|| format!("write {}", path.display()))?;
    println!("saved meta → {}", path.display());
    Ok(())
}

pub fn load_meta(dir: impl AsRef<Path>) -> Result<CheckpointMeta> {
    let path = meta_path(dir);
    let text = fs::read_to_string(&path)
        .with_context(|| format!("missing checkpoint meta {}", path.display()))?;
    Ok(serde_json::from_str(&text)?)
}

/// Save a Burn module with CompactRecorder.
pub fn save_model<B: Backend, M: Module<B>>(dir: impl AsRef<Path>, model: M) -> Result<()> {
    let dir = ensure_dir(dir)?;
    let path = model_path(&dir);
    CompactRecorder::new()
        .record(model.into_record(), path.clone())
        .map_err(|e| anyhow::anyhow!("failed to save model to {}: {e}", path.display()))?;
    println!("saved model → {}", path.display());
    Ok(())
}

/// Load weights into an already-constructed model (same architecture).
pub fn load_model_record<B: Backend, M>(
    dir: impl AsRef<Path>,
    model: M,
    device: &B::Device,
) -> Result<M>
where
    M: Module<B>,
{
    let path = model_path(dir);
    let record = CompactRecorder::new()
        .load(path.clone(), device)
        .map_err(|e| anyhow::anyhow!("failed to load model from {}: {e}", path.display()))?;
    Ok(model.load_record(record))
}