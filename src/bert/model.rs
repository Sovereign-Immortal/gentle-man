//! Tiny BERT-style text classifier built with Burn's `TransformerEncoder`.
//!
//! # Mental model
//!
//! 1. Token ids → token embedding + position embedding
//! 2. Bidirectional Transformer encoder (every token can see every other token)
//! 3. Take the first position (our `[CLS]` token) → linear layer → 2 logits
//!
//! All weights start **random**. Training teaches reply matching from scratch.

use burn::{
    nn::{
        attention::generate_padding_mask,
        loss::CrossEntropyLossConfig,
        transformer::{TransformerEncoder, TransformerEncoderConfig, TransformerEncoderInput},
        Embedding, EmbeddingConfig, Linear, LinearConfig,
    },
    prelude::*,
    tensor::activation::softmax,
    tensor::backend::AutodiffBackend,
    train::{ClassificationOutput, TrainOutput, TrainStep, ValidStep},
};

#[derive(Config)]
pub struct BertClassifierConfig {
    pub transformer: TransformerEncoderConfig,
    pub n_classes: usize,
    pub vocab_size: usize,
    pub max_seq_length: usize,
}

#[derive(Module, Debug)]
pub struct BertClassifier<B: Backend> {
    transformer: TransformerEncoder<B>,
    embedding_token: Embedding<B>,
    embedding_pos: Embedding<B>,
    output: Linear<B>,
    n_classes: usize,
    max_seq_length: usize,
}

impl BertClassifierConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> BertClassifier<B> {
        BertClassifier {
            transformer: self.transformer.init(device),
            embedding_token: EmbeddingConfig::new(self.vocab_size, self.transformer.d_model)
                .init(device),
            embedding_pos: EmbeddingConfig::new(self.max_seq_length, self.transformer.d_model)
                .init(device),
            output: LinearConfig::new(self.transformer.d_model, self.n_classes).init(device),
            n_classes: self.n_classes,
            max_seq_length: self.max_seq_length,
        }
    }
}

/// One training / eval batch for the classifier.
#[derive(Clone, Debug)]
pub struct BertBatch<B: Backend> {
    pub tokens: Tensor<B, 2, Int>,
    pub labels: Tensor<B, 1, Int>,
    pub mask_pad: Tensor<B, 2, Bool>,
}

impl<B: Backend> BertClassifier<B> {
    fn embed(&self, tokens: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        let [batch_size, seq_length] = tokens.dims();
        let device = tokens.device();
        let positions = Tensor::arange(0..seq_length as i64, &device)
            .reshape([1, seq_length])
            .repeat_dim(0, batch_size);
        let pos = self.embedding_pos.forward(positions);
        let tok = self.embedding_token.forward(tokens);
        // Average is a simple way to combine (Burn text-classification example does this).
        (pos + tok) / 2
    }

    /// Forward → cross-entropy loss + logits.
    pub fn forward(&self, batch: BertBatch<B>) -> ClassificationOutput<B> {
        let [batch_size, _] = batch.tokens.dims();
        let device = &self.embedding_token.devices()[0];

        let tokens = batch.tokens.to_device(device);
        let labels = batch.labels.to_device(device);
        let mask_pad = batch.mask_pad.to_device(device);

        let embedding = self.embed(tokens);
        let encoded = self
            .transformer
            .forward(TransformerEncoderInput::new(embedding).mask_pad(mask_pad));

        // Linear over all positions, then keep the [CLS] position (index 0).
        let logits_all = self.output.forward(encoded); // [B, T, C]
        let logits = logits_all
            .slice([0..batch_size, 0..1])
            .reshape([batch_size, self.n_classes]);

        let loss = CrossEntropyLossConfig::new()
            .init(&logits.device())
            .forward(logits.clone(), labels.clone());

        ClassificationOutput {
            loss,
            output: logits,
            targets: labels,
        }
    }

    /// Softmax probabilities `[batch, n_classes]` for inference.
    pub fn predict_proba(&self, tokens: Tensor<B, 2, Int>, mask_pad: Tensor<B, 2, Bool>) -> Tensor<B, 2> {
        let [batch_size, _] = tokens.dims();
        let device = &self.embedding_token.devices()[0];
        let tokens = tokens.to_device(device);
        let mask_pad = mask_pad.to_device(device);

        let embedding = self.embed(tokens);
        let encoded = self
            .transformer
            .forward(TransformerEncoderInput::new(embedding).mask_pad(mask_pad));
        let logits_all = self.output.forward(encoded);
        let logits = logits_all
            .slice([0..batch_size, 0..1])
            .reshape([batch_size, self.n_classes]);
        softmax(logits, 1)
    }

    /// CLS embedding `[batch, d_model]` — used by RAG retrieval (semantic search).
    pub fn encode_cls(&self, tokens: Tensor<B, 2, Int>, mask_pad: Tensor<B, 2, Bool>) -> Tensor<B, 2> {
        let [batch_size, _] = tokens.dims();
        let device = &self.embedding_token.devices()[0];
        let tokens = tokens.to_device(device);
        let mask_pad = mask_pad.to_device(device);
        let embedding = self.embed(tokens);
        let encoded = self
            .transformer
            .forward(TransformerEncoderInput::new(embedding).mask_pad(mask_pad));
        let hidden = encoded.dims()[2];
        encoded
            .slice([0..batch_size, 0..1])
            .reshape([batch_size, hidden])
    }
}

impl<B: AutodiffBackend> TrainStep<BertBatch<B>, ClassificationOutput<B>> for BertClassifier<B> {
    fn step(&self, batch: BertBatch<B>) -> TrainOutput<ClassificationOutput<B>> {
        let item = self.forward(batch);
        let grads = item.loss.backward();
        TrainOutput::new(self, grads, item)
    }
}

impl<B: Backend> ValidStep<BertBatch<B>, ClassificationOutput<B>> for BertClassifier<B> {
    fn step(&self, batch: BertBatch<B>) -> ClassificationOutput<B> {
        self.forward(batch)
    }
}

/// Helper used by train/infer to build a batch from raw id lists.
pub fn build_batch<B: Backend>(
    sequences: Vec<Vec<u32>>,
    labels: Option<&[u32]>,
    pad_id: u32,
    max_seq_length: usize,
    device: &B::Device,
) -> (Tensor<B, 2, Int>, Tensor<B, 2, Bool>, Option<Tensor<B, 1, Int>>) {
    let sequences: Vec<Vec<usize>> = sequences
        .into_iter()
        .map(|s| s.into_iter().map(|x| x as usize).collect())
        .collect();
    let mask = generate_padding_mask::<B>(pad_id as usize, sequences, Some(max_seq_length), device);
    let labels_t = labels.map(|l| {
        let data: Vec<i32> = l.iter().map(|&x| x as i32).collect();
        Tensor::<B, 1, Int>::from_ints(data.as_slice(), device)
    });
    (mask.tensor, mask.mask, labels_t)
}