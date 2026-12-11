//! Generate a short assistant continuation from a user prompt.

use crate::shared::chat_format::format_user_prompt;
use crate::shared::checkpoint::{self, load_meta};
use crate::shared::config::SlmConfig;
use crate::shared::tokenizer::CorpusTokenizer;
use crate::slm::model::SlmModelConfig;
use anyhow::{bail, Result};
use burn::{nn::transformer::TransformerEncoderConfig, prelude::*};

pub fn run_infer<B: Backend>(device: B::Device, cfg: SlmConfig, prompt: &str) -> Result<()> {
    let ckpt_dir = cfg.common.checkpoint_dir.join("slm");
    if !ckpt_dir.join("meta.json").exists() {
        bail!(
            "no SLM checkpoint at {}. Train first: cargo run --release -- slm --device cpu",
            ckpt_dir.display()
        );
    }
    let _meta = load_meta(&ckpt_dir)?;
    let tokenizer = CorpusTokenizer::from_file(CorpusTokenizer::path_in(
        &cfg.common.tokenizer_dir,
    ))?;

    let model_cfg = SlmModelConfig {
        transformer: TransformerEncoderConfig::new(cfg.d_model, cfg.d_ff, cfg.n_heads, cfg.n_layers)
            .with_norm_first(true)
            .with_quiet_softmax(true),
        vocab_size: tokenizer.vocab_size(),
        pad_token: tokenizer.pad_id() as usize,
        max_seq_length: cfg.max_seq_length,
    };

    let model = model_cfg.init::<B>(&device);
    let model = checkpoint::load_model_record(&ckpt_dir, model, &device)?;

    let text = format_user_prompt(prompt);
    let mut ids = tokenizer.encode(&text)?;
    if ids.len() >= cfg.max_seq_length {
        ids.truncate(cfg.max_seq_length - 1);
    }

    let generated = model.generate(ids, cfg.max_new_tokens, &device);
    let decoded = tokenizer.decode(&generated)?;

    println!("prompt: {prompt}");
    println!("--- model output ---");
    println!("{decoded}");
    Ok(())
}