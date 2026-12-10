//! Training hyperparameters and default paths.
//!
//! Defaults are intentionally small so you can run on CPU with a tiny dataset
//! and still finish in a reasonable time. Bump them when you have a GPU or
//! more data.

use std::path::PathBuf;

/// How to select the compute device from the CLI.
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

/// Shared paths / seed used by both tracks.
#[derive(Debug, Clone)]
pub struct CommonConfig {
    /// Path to the Hugging Face-style chat parquet file.
    pub data_path: PathBuf,
    /// Directory where checkpoints are written.
    pub checkpoint_dir: PathBuf,
    /// Random seed for reproducible train/val splits and negative sampling.
    pub seed: u64,
}

impl Default for CommonConfig {
    fn default() -> Self {
        Self {
            data_path: PathBuf::from("data.parquet"),
            checkpoint_dir: PathBuf::from("checkpoints"),
            seed: 42,
        }
    }
}

/// Hyperparameters for DistilBERT reply-matching fine-tuning.
#[derive(Debug, Clone)]
pub struct BertConfig {
    pub common: CommonConfig,
    /// Hugging Face model id for the encoder backbone.
    pub model_id: String,
    /// Max token length for a (user, reply) pair.
    pub max_length: usize,
    pub batch_size: usize,
    pub epochs: usize,
    pub learning_rate: f64,
    /// Fraction of examples held out for validation (0.0–1.0).
    pub val_ratio: f64,
}

impl Default for BertConfig {
    fn default() -> Self {
        Self {
            common: CommonConfig::default(),
            model_id: "distilbert-base-uncased".to_string(),
            max_length: 128,
            batch_size: 4,
            epochs: 2,
            learning_rate: 2e-5,
            val_ratio: 0.2,
        }
    }
}

/// Hyperparameters for SmolLM2 causal LM fine-tuning.
#[derive(Debug, Clone)]
pub struct SlmConfig {
    pub common: CommonConfig,
    /// Hugging Face model id for the small causal LM.
    pub model_id: String,
    /// Max tokens per training sequence (keep short for CPU).
    pub max_length: usize,
    pub batch_size: usize,
    pub epochs: usize,
    pub learning_rate: f64,
    /// Fraction of conversations held out for validation.
    pub val_ratio: f64,
    /// Max new tokens to generate at inference time.
    pub max_new_tokens: usize,
}

impl Default for SlmConfig {
    fn default() -> Self {
        Self {
            common: CommonConfig::default(),
            // SmolLM2-135M uses the Llama architecture inside candle-transformers.
            model_id: "HuggingFaceTB/SmolLM2-135M".to_string(),
            max_length: 256,
            batch_size: 1,
            epochs: 1,
            learning_rate: 5e-5,
            val_ratio: 0.1,
            max_new_tokens: 64,
        }
    }
}