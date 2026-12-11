//! Tiny GPT-style causal LM using Burn's Transformer encoder + causal mask.
//!
//! # Mental model
//!
//! - Same stack as an encoder, but an **autoregressive attention mask** stops
//!   each position from looking at future tokens.
//! - Training: predict token `t+1` from tokens `0..=t` (teacher forcing).
//! - Inference: append predicted tokens one by one (temperature / top-k, or greedy).

use burn::{
    nn::{
        attention::generate_autoregressive_mask,
        loss::CrossEntropyLossConfig,
        transformer::{TransformerEncoder, TransformerEncoderConfig, TransformerEncoderInput},
        Embedding, EmbeddingConfig, Linear, LinearConfig,
    },
    prelude::*,
    tensor::backend::AutodiffBackend,
    train::{ClassificationOutput, TrainOutput, TrainStep, ValidStep},
};
use rand::Rng;

#[derive(Config)]
pub struct SlmModelConfig {
    pub transformer: TransformerEncoderConfig,
    pub vocab_size: usize,
    pub pad_token: usize,
    pub max_seq_length: usize,
}

#[derive(Module, Debug)]
pub struct SlmModel<B: Backend> {
    transformer: TransformerEncoder<B>,
    embedding_token: Embedding<B>,
    embedding_pos: Embedding<B>,
    output: Linear<B>,
    vocab_size: usize,
    pad_token: usize,
    max_seq_length: usize,
}

#[derive(Clone, Debug)]
pub struct SlmBatch<B: Backend> {
    /// Input tokens `[B, T]`.
    pub tokens_inputs: Tensor<B, 2, Int>,
    /// Next-token targets `[B, T]` (usually inputs shifted by 1).
    pub targets: Tensor<B, 2, Int>,
    pub mask_pad: Tensor<B, 2, Bool>,
}

impl SlmModelConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> SlmModel<B> {
        SlmModel {
            transformer: self.transformer.init(device),
            embedding_token: EmbeddingConfig::new(self.vocab_size, self.transformer.d_model)
                .init(device),
            embedding_pos: EmbeddingConfig::new(self.max_seq_length, self.transformer.d_model)
                .init(device),
            output: LinearConfig::new(self.transformer.d_model, self.vocab_size).init(device),
            vocab_size: self.vocab_size,
            pad_token: self.pad_token,
            max_seq_length: self.max_seq_length,
        }
    }
}

impl<B: Backend> SlmModel<B> {
    pub fn forward_training(&self, batch: SlmBatch<B>) -> ClassificationOutput<B> {
        let [batch_size, seq_length] = batch.tokens_inputs.dims();
        let device = &self.devices()[0];

        let inputs = batch.tokens_inputs.to_device(device);
        let targets = batch.targets.to_device(device);
        let mask_pad = batch.mask_pad.to_device(device);

        let index_positions = Tensor::arange(0..seq_length as i64, device)
            .reshape([1, seq_length])
            .repeat_dim(0, batch_size);
        let embedding =
            (self.embedding_pos.forward(index_positions) + self.embedding_token.forward(inputs))
                / 2;

        // Causal mask = "do not attend to the future".
        let mask_attn = generate_autoregressive_mask::<B>(batch_size, seq_length, device);
        let encoded = self.transformer.forward(
            TransformerEncoderInput::new(embedding)
                .mask_pad(mask_pad)
                .mask_attn(mask_attn),
        );

        let logits = self.output.forward(encoded); // [B, T, V]
        let logits_flat = logits.reshape([batch_size * seq_length, self.vocab_size]);
        let targets_flat = targets.reshape([batch_size * seq_length]);

        let loss = CrossEntropyLossConfig::new()
            .with_pad_tokens(Some(vec![self.pad_token]))
            .init(&logits_flat.device())
            .forward(logits_flat.clone(), targets_flat.clone());

        ClassificationOutput {
            loss,
            output: logits_flat,
            targets: targets_flat,
        }
    }

    /// Deterministic greedy decode (used by benches).
    pub fn generate(
        &self,
        token_ids: Vec<u32>,
        max_new_tokens: usize,
        device: &B::Device,
    ) -> Vec<u32> {
        self.generate_penalized(token_ids, max_new_tokens, device, 1.0, 0.0, &[], 0.0, 1)
    }

    /// Decode with penalties + optional **temperature / top-k sampling**.
    ///
    /// - `temperature <= 0` or `top_k <= 1` → greedy argmax after penalties
    /// - otherwise → sample from the top-k softmax (more natural diversity than pure greedy)
    pub fn generate_penalized(
        &self,
        mut token_ids: Vec<u32>,
        max_new_tokens: usize,
        device: &B::Device,
        repetition_penalty: f32,
        frequency_penalty: f32,
        logit_bias: &[(u32, f32)],
        temperature: f32,
        top_k: usize,
    ) -> Vec<u32> {
        let prompt_len = token_ids.len();
        let mut counts = vec![0u32; self.vocab_size];
        let mut rng = rand::thread_rng();

        for _ in 0..max_new_tokens {
            if token_ids.len() >= self.max_seq_length {
                break;
            }
            let seq_len = token_ids.len();
            let ids_i32: Vec<i32> = token_ids.iter().map(|&t| t as i32).collect();
            let input = Tensor::<B, 1, Int>::from_ints(ids_i32.as_slice(), device)
                .reshape([1, seq_len]);

            let index_positions = Tensor::arange(0..seq_len as i64, device)
                .reshape([1, seq_len]);
            let embedding = (self.embedding_pos.forward(index_positions)
                + self.embedding_token.forward(input.clone()))
                / 2;

            let mask_attn = generate_autoregressive_mask::<B>(1, seq_len, device);
            let mask_pad = Tensor::<B, 2, Bool>::from_data(
                TensorData::new(vec![false; seq_len], [1, seq_len]),
                device,
            );

            let encoded = self.transformer.forward(
                TransformerEncoderInput::new(embedding)
                    .mask_pad(mask_pad)
                    .mask_attn(mask_attn),
            );
            let logits = self.output.forward(encoded); // [1, T, V]
            let last = logits.slice([0..1, seq_len - 1..seq_len]).reshape([self.vocab_size]);

            let data = last.into_data();
            let mut scores: Vec<f32> = data
                .convert::<f32>()
                .into_vec::<f32>()
                .unwrap_or_else(|_| vec![0.0; self.vocab_size]);
            if scores.len() < self.vocab_size {
                scores.resize(self.vocab_size, f32::NEG_INFINITY);
            }

            counts.fill(0);
            for &t in &token_ids[prompt_len..] {
                let i = t as usize;
                if i < counts.len() {
                    counts[i] += 1;
                }
            }

            for (id, score) in scores.iter_mut().enumerate() {
                let c = counts[id] as f32;
                if c > 0.0 && repetition_penalty > 1.0 {
                    if *score > 0.0 {
                        *score /= repetition_penalty.powf(c.min(8.0));
                    } else {
                        *score *= repetition_penalty.powf(c.min(8.0));
                    }
                }
                if frequency_penalty != 0.0 {
                    *score -= frequency_penalty * c;
                }
            }
            for &(id, bias) in logit_bias {
                let i = id as usize;
                if i < scores.len() {
                    scores[i] += bias;
                }
            }
            if self.pad_token < scores.len() {
                scores[self.pad_token] = f32::NEG_INFINITY;
            }

            let next = sample_next_token(&scores, temperature, top_k, &mut rng);
            token_ids.push(next);
        }
        token_ids
    }
}

fn sample_next_token(
    scores: &[f32],
    temperature: f32,
    top_k: usize,
    rng: &mut impl Rng,
) -> u32 {
    let greedy = temperature <= 0.0 || top_k <= 1;
    if greedy {
        return scores
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i as u32)
            .unwrap_or(0);
    }

    let k = top_k.min(scores.len()).max(1);
    let mut indexed: Vec<(usize, f32)> = scores
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, s)| s.is_finite())
        .collect();
    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    indexed.truncate(k);
    if indexed.is_empty() {
        return 0;
    }

    let temp = temperature.max(1e-4);
    let max_logit = indexed
        .iter()
        .map(|(_, s)| *s)
        .fold(f32::NEG_INFINITY, f32::max);
    let mut weights: Vec<f32> = indexed
        .iter()
        .map(|(_, s)| ((*s - max_logit) / temp).exp())
        .collect();
    let sum: f32 = weights.iter().sum();
    if sum <= 0.0 || !sum.is_finite() {
        return indexed[0].0 as u32;
    }
    for w in &mut weights {
        *w /= sum;
    }

    let mut r: f32 = rng.gen();
    for ((id, _), w) in indexed.iter().zip(weights.iter()) {
        r -= *w;
        if r <= 0.0 {
            return *id as u32;
        }
    }
    indexed.last().map(|(id, _)| *id as u32).unwrap_or(0)
}

impl<B: AutodiffBackend> TrainStep<SlmBatch<B>, ClassificationOutput<B>> for SlmModel<B> {
    fn step(&self, item: SlmBatch<B>) -> TrainOutput<ClassificationOutput<B>> {
        let item = self.forward_training(item);
        let grads = item.loss.backward();
        TrainOutput::new(self, grads, item)
    }
}

impl<B: Backend> ValidStep<SlmBatch<B>, ClassificationOutput<B>> for SlmModel<B> {
    fn step(&self, item: SlmBatch<B>) -> ClassificationOutput<B> {
        self.forward_training(item)
    }
}
