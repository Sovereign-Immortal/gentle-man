//! Score whether a reply matches a user message.

use crate::bert::model::{build_batch, BertClassifierConfig};
use crate::shared::checkpoint::{self, load_meta};
use crate::shared::config::BertConfig;
use crate::shared::tokenizer::CorpusTokenizer;
use anyhow::{bail, Result};
use burn::{nn::transformer::TransformerEncoderConfig, prelude::*};

pub fn run_infer<B: Backend>(
    device: B::Device,
    cfg: BertConfig,
    user: &str,
    reply: &str,
) -> Result<()> {
    let ckpt_dir = cfg.common.checkpoint_dir.join("bert");
    if !ckpt_dir.join("meta.json").exists() {
        bail!(
            "no BERT checkpoint at {}. Train first: cargo run --release -- bert --device cpu",
            ckpt_dir.display()
        );
    }
    let _meta = load_meta(&ckpt_dir)?;
    let tokenizer = CorpusTokenizer::from_file(CorpusTokenizer::path_in(
        &cfg.common.tokenizer_dir,
    ))?;

    // Architecture must match training defaults in BertConfig.
    let model_cfg = BertClassifierConfig {
        transformer: TransformerEncoderConfig::new(cfg.d_model, cfg.d_ff, cfg.n_heads, cfg.n_layers)
            .with_norm_first(true)
            .with_quiet_softmax(true),
        n_classes: 2,
        vocab_size: tokenizer.vocab_size(),
        max_seq_length: cfg.max_seq_length,
    };

    let model = model_cfg.init::<B>(&device);
    let model = checkpoint::load_model_record(&ckpt_dir, model, &device)?;

    let ids = tokenizer.encode_pair(user, reply, cfg.max_seq_length)?;
    let input_tokens = ids.len();
    let preview: Vec<u32> = ids.iter().copied().take(24).collect();
    let (tokens, mask_pad, _) = build_batch::<B>(
        vec![ids],
        None,
        tokenizer.pad_id(),
        cfg.max_seq_length,
        &device,
    );

    let probs = model.predict_proba(tokens, mask_pad);
    let data = probs.into_data();
    let values: Vec<f32> = data
        .as_slice::<f32>()
        .map(|s| s.to_vec())
        .map_err(|e| anyhow::anyhow!("proba data: {e:?}"))?;

    let p_match = values.get(1).copied().unwrap_or(0.0);
    let p_not = values.first().copied().unwrap_or(0.0);
    println!("user : {user}");
    println!("reply: {reply}");
    println!("input_tokens: {input_tokens}  (ids preview: {preview:?}…)");
    println!("output: P(match)={p_match:.3}  P(not match)={p_not:.3}");
    Ok(())
}