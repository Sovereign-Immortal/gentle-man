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
    // Leave room for generation (same idea as RAG pack budget).
    let max_prefix = cfg.max_seq_length.saturating_sub(cfg.max_new_tokens.max(1)).max(32);
    if ids.len() > max_prefix {
        ids.truncate(max_prefix);
    }
    let input_tokens = ids.len();
    let input_preview: Vec<u32> = ids.iter().copied().take(24).collect();

    let biases = tokenizer.common_char_logit_biases(cfg.gen_common_char_penalty);
    let generated = model.generate_penalized(
        ids,
        cfg.max_new_tokens,
        &device,
        cfg.gen_repetition_penalty,
        cfg.gen_frequency_penalty,
        &biases,
        cfg.gen_temperature,
        cfg.gen_top_k,
    );
    let output_tokens = generated.len().saturating_sub(input_tokens);
    let new_ids = &generated[input_tokens..];
    let continuation = tokenizer.decode(new_ids)?;
    let full = tokenizer.decode(&generated)?;
    let out_preview: Vec<u32> = new_ids.iter().copied().take(24).collect();

    println!("prompt: {prompt}");
    println!("input_tokens: {input_tokens}  (ids preview: {input_preview:?}…)");
    println!("output_tokens: {output_tokens}  (ids preview: {out_preview:?}…)");
    println!("--- model output (continuation) ---");
    println!("{continuation}");
    println!("--- full decode (prompt + continuation) ---");
    println!("{full}");
    Ok(())
}