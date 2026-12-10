//! DistilBERT encoder + a small classification head.
//!
//! # Mental model
//!
//! 1. Token ids go into DistilBERT → contextual vectors for every token `[B, T, H]`
//! 2. We take the first token position (the `[CLS]` embedding) → `[B, H]`
//! 3. A linear layer maps that to 2 logits → `[B, 2]` (not a match / match)
//!
//! The head starts randomly; the encoder starts from Hugging Face pretrained
//! weights loaded into a [`candle_nn::VarMap`] so they can be updated by AdamW.

use anyhow::{Context, Result};
use candle_core::{DType, Device, Module, Tensor};
use candle_nn::{linear, Linear, VarBuilder, VarMap};
use candle_transformers::models::distilbert::{Config as DistilConfig, DistilBertModel, DTYPE};
use hf_hub::api::sync::Api;
use std::path::PathBuf;
use tokenizers::Tokenizer;

/// Trainable DistilBERT classifier kept together with its `VarMap`.
pub struct BertClassifier {
    pub bert: DistilBertModel,
    pub classifier: Linear,
    pub varmap: VarMap,
    pub hidden_size: usize,
    pub tokenizer: Tokenizer,
    pub model_id: String,
}

impl BertClassifier {
    /// Download config / tokenizer / weights, build a trainable model on `device`.
    pub fn from_pretrained(model_id: &str, device: &Device) -> Result<Self> {
        let (config_path, tokenizer_path, weights_path) = download_distilbert(model_id)?;

        let config: DistilConfig = serde_json::from_str(
            &std::fs::read_to_string(&config_path).context("reading DistilBERT config.json")?,
        )
        .context("parsing DistilBERT config.json")?;

        let tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| anyhow::anyhow!("failed to load tokenizer: {e}"))?;

        // VarMap holds *trainable* tensors. Creating the model through a
        // VarBuilder backed by VarMap allocates parameters; then we overwrite
        // them with the pretrained safetensors file.
        let mut varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DTYPE, device);

        // HF checkpoints nest weights under `distilbert.*`.
        let bert = DistilBertModel::load(vb.pp("distilbert"), &config)
            .context("building DistilBertModel")?;

        // Fresh 2-class head (not present in the base checkpoint).
        let classifier = linear(config.dim, 2, vb.pp("classifier"))
            .context("building classification head")?;

        // Copy pretrained encoder weights into the VarMap variables.
        // Keys that do not exist yet (the classifier) are left as initialized.
        varmap
            .load(&weights_path)
            .context("loading DistilBERT pretrained weights into VarMap")?;

        Ok(Self {
            bert,
            classifier,
            varmap,
            hidden_size: config.dim,
            tokenizer,
            model_id: model_id.to_string(),
        })
    }

    /// Forward pass → logits `[batch, 2]`.
    pub fn forward(&self, input_ids: &Tensor, distilbert_mask: &Tensor) -> Result<Tensor> {
        // sequence_output: [batch, seq_len, hidden]
        let sequence_output = self.bert.forward(input_ids, distilbert_mask)?;
        // CLS vector = position 0 for every row in the batch.
        let cls = sequence_output.i((.., 0, ..))?; // [batch, hidden]
        let logits = self.classifier.forward(&cls)?; // [batch, 2]
        Ok(logits)
    }
}

fn download_distilbert(model_id: &str) -> Result<(PathBuf, PathBuf, PathBuf)> {
    println!("downloading / caching Hugging Face files for {model_id} …");
    let api = Api::new()?;
    let repo = api.model(model_id.to_string());
    let config = repo.get("config.json")?;
    let tokenizer = repo.get("tokenizer.json")?;
    let weights = repo
        .get("model.safetensors")
        .or_else(|_| repo.get("pytorch_model.bin"))
        .context("need model.safetensors (or pytorch_model.bin) on the Hub")?;
    Ok((config, tokenizer, weights))
}

/// Convenience re-export so callers can talk about dtype without digging.
pub fn model_dtype() -> DType {
    DTYPE
}