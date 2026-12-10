//! Tokenization helpers that turn text into Candle tensors.
//!
//! Tokenizers convert strings → integer token ids. Models only understand those
//! ids (plus attention masks that mark real tokens vs padding).

use anyhow::{Context, Result};
use candle_core::{Device, Tensor};
use tokenizers::{Encoding, PaddingParams, PaddingStrategy, Tokenizer, TruncationParams};

/// Configure truncate + pad so every sequence in a batch has the same length.
pub fn prepare_tokenizer(tokenizer: &mut Tokenizer, max_length: usize) -> Result<()> {
    let truncation = TruncationParams {
        max_length,
        ..Default::default()
    };
    tokenizer
        .with_truncation(Some(truncation))
        .map_err(|e| anyhow::anyhow!("truncation setup failed: {e}"))?;

    let padding = PaddingParams {
        strategy: PaddingStrategy::Fixed(max_length),
        ..Default::default()
    };
    tokenizer.with_padding(Some(padding));
    Ok(())
}

/// Encode sentence pairs for DistilBERT: `[CLS] user [SEP] reply [SEP]`.
pub fn encode_pairs(
    tokenizer: &Tokenizer,
    users: &[&str],
    replies: &[&str],
) -> Result<Vec<Encoding>> {
    let inputs: Vec<_> = users
        .iter()
        .zip(replies.iter())
        .map(|(u, r)| (*u, *r))
        .collect();
    tokenizer
        .encode_batch(inputs, true)
        .map_err(|e| anyhow::anyhow!("pair tokenization failed: {e}"))
}

/// Encode single strings (SLM training / prompts).
pub fn encode_texts(tokenizer: &Tokenizer, texts: &[&str]) -> Result<Vec<Encoding>> {
    tokenizer
        .encode_batch(texts.to_vec(), true)
        .map_err(|e| anyhow::anyhow!("text tokenization failed: {e}"))
}

/// Stack encodings into `(input_ids [B, T], attention_mask [B, T])` on `device`.
///
/// `attention_mask` follows Hugging Face convention: `1` = real token, `0` = pad.
pub fn encodings_to_tensors(
    encodings: &[Encoding],
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let batch_ids: Vec<Vec<u32>> = encodings.iter().map(|e| e.get_ids().to_vec()).collect();
    let batch_mask: Vec<Vec<u32>> = encodings
        .iter()
        .map(|e| e.get_attention_mask().to_vec())
        .collect();

    let id_tensors = batch_ids
        .iter()
        .map(|ids| Tensor::new(ids.as_slice(), device))
        .collect::<candle_core::Result<Vec<_>>>()
        .context("building input_ids tensors")?;
    let mask_tensors = batch_mask
        .iter()
        .map(|m| Tensor::new(m.as_slice(), device))
        .collect::<candle_core::Result<Vec<_>>>()
        .context("building attention_mask tensors")?;

    Ok((Tensor::stack(&id_tensors, 0)?, Tensor::stack(&mask_tensors, 0)?))
}

/// DistilBERT in Candle treats **non-zero** mask entries as positions to
/// *suppress* (fill attention scores with -inf). Hugging Face masks use the
/// opposite convention, so we invert: pad → 1, real token → 0.
pub fn hf_mask_to_distilbert_mask(hf_attention_mask: &Tensor) -> Result<Tensor> {
    // hf: 1 real / 0 pad  →  candle distilbert: 0 keep / 1 mask-out
    let inverted = hf_attention_mask.eq(0.0)?;
    // Shape [B, T] → [B, 1, 1, T] so it broadcasts over heads and query positions.
    Ok(inverted.to_dtype(candle_core::DType::U8)?.unsqueeze(1)?.unsqueeze(1)?)
}