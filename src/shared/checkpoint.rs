//! Save and load model weights plus a small JSON sidecar of metadata.
//!
//! Candle's `VarMap` can dump all trainable tensors to a `.safetensors` file.
//! We also write a `.json` next to it so later runs know which model id / task
//! produced the checkpoint.

use anyhow::{Context, Result};
use candle_nn::VarMap;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointMeta {
    pub track: String,
    pub model_id: String,
    pub epoch: usize,
    pub notes: String,
}

/// Ensure `dir` exists and return `dir/name.safetensors` + `dir/name.json`.
pub fn checkpoint_paths(dir: impl AsRef<Path>, name: &str) -> Result<(PathBuf, PathBuf)> {
    let dir = dir.as_ref();
    fs::create_dir_all(dir)
        .with_context(|| format!("could not create checkpoint dir {}", dir.display()))?;
    Ok((dir.join(format!("{name}.safetensors")), dir.join(format!("{name}.json"))))
}

pub fn save_checkpoint(varmap: &VarMap, weights_path: &Path, meta: &CheckpointMeta, meta_path: &Path) -> Result<()> {
    varmap
        .save(weights_path)
        .with_context(|| format!("failed to save weights to {}", weights_path.display()))?;
    let json = serde_json::to_string_pretty(meta)?;
    fs::write(meta_path, json)
        .with_context(|| format!("failed to write meta {}", meta_path.display()))?;
    println!("saved checkpoint → {}", weights_path.display());
    Ok(())
}

pub fn load_meta(meta_path: &Path) -> Result<CheckpointMeta> {
    let text = fs::read_to_string(meta_path)
        .with_context(|| format!("missing checkpoint meta {}", meta_path.display()))?;
    Ok(serde_json::from_str(&text)?)
}

pub fn load_weights_into(varmap: &mut VarMap, weights_path: &Path) -> Result<()> {
    varmap
        .load(weights_path)
        .with_context(|| format!("failed to load weights from {}", weights_path.display()))?;
    println!("loaded weights ← {}", weights_path.display());
    Ok(())
}