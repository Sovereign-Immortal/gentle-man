//! Hyperparameters for tiny from-scratch models.
//!
//! Everything is intentionally small so CPU training on `data.parquet` is realistic.
//! Bump `d_model` / `n_layers` later once the pipeline works.

use std::path::PathBuf;

/// CLI device choice (mapped to Burn backends in `crate::backend`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceArg {
    Cpu,
    Gpu,
}

impl DeviceArg {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Gpu => "gpu",
        }
    }
}

#[derive(Debug, Clone)]
pub struct CommonConfig {
    pub data_path: PathBuf,
    pub checkpoint_dir: PathBuf,
    pub tokenizer_dir: PathBuf,
    pub seed: u64,
    /// Reserved for future BPE size; the current character tokenizer builds
    /// vocab from the corpus (+ specials) and ignores this as a hard cap.
    pub vocab_size: usize,
}

impl Default for CommonConfig {
    fn default() -> Self {
        Self {
            data_path: PathBuf::from("data.parquet"),
            checkpoint_dir: PathBuf::from("checkpoints"),
            tokenizer_dir: PathBuf::from("checkpoints/tokenizer"),
            seed: 42,
            vocab_size: 3000,
        }
    }
}

/// Tiny BERT-style encoder + binary classifier.
#[derive(Debug, Clone)]
pub struct BertConfig {
    pub common: CommonConfig,
    pub d_model: usize,
    pub d_ff: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    pub max_seq_length: usize,
    pub batch_size: usize,
    pub epochs: usize,
    pub learning_rate: f64,
    pub val_ratio: f64,
}

impl Default for BertConfig {
    fn default() -> Self {
        Self {
            common: CommonConfig::default(),
            d_model: 128,
            d_ff: 256,
            n_heads: 4,
            n_layers: 2,
            max_seq_length: 128,
            batch_size: 8,
            epochs: 3,
            learning_rate: 1e-3,
            val_ratio: 0.2,
        }
    }
}

/// Tiny GPT-style causal language model.
#[derive(Debug, Clone)]
pub struct SlmConfig {
    pub common: CommonConfig,
    pub d_model: usize,
    pub d_ff: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    pub max_seq_length: usize,
    pub batch_size: usize,
    pub epochs: usize,
    pub learning_rate: f64,
    pub val_ratio: f64,
    pub max_new_tokens: usize,
}

impl Default for SlmConfig {
    fn default() -> Self {
        Self {
            common: CommonConfig::default(),
            d_model: 128,
            d_ff: 256,
            n_heads: 4,
            n_layers: 2,
            max_seq_length: 256,
            batch_size: 2,
            epochs: 2,
            learning_rate: 1e-3,
            val_ratio: 0.1,
            max_new_tokens: 64,
        }
    }
}