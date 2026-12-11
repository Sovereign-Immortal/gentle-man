//! Turn token id lists into Burn tensors + padding masks.
//!
//! Burn's transformer expects:
//! - `tokens`: Int tensor `[batch, seq]`
//! - `mask_pad`: Bool tensor `[batch, seq]` where **true means PAD** (positions to ignore)

use burn::nn::attention::generate_padding_mask;
use burn::prelude::*;
use burn::tensor::backend::Backend;

/// Pad a list of variable-length id sequences to `max_seq_length`.
pub fn pad_token_batch<B: Backend>(
    sequences: Vec<Vec<u32>>,
    pad_id: u32,
    max_seq_length: usize,
    device: &B::Device,
) -> (Tensor<B, 2, Int>, Tensor<B, 2, Bool>) {
    let sequences: Vec<Vec<usize>> = sequences
        .into_iter()
        .map(|s| s.into_iter().map(|x| x as usize).collect())
        .collect();

    let mask = generate_padding_mask::<B>(pad_id as usize, sequences, Some(max_seq_length), device);
    (mask.tensor, mask.mask)
}

/// Labels `[batch]` as Int.
pub fn labels_tensor<B: Backend>(labels: &[u32], device: &B::Device) -> Tensor<B, 1, Int> {
    let data: Vec<i32> = labels.iter().map(|&l| l as i32).collect();
    Tensor::<B, 1, Int>::from_ints(data.as_slice(), device)
}