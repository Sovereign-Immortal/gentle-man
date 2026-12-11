//! Train the from-scratch GPT-style SLM with next-token prediction.

use crate::shared::chat_format::format_all;
use crate::shared::checkpoint::{self, CheckpointMeta};
use crate::shared::config::SlmConfig;
use crate::shared::data::load_conversations;
use crate::shared::metrics::{log_lm_epoch, AverageMeter};
use crate::shared::tokenizer::CorpusTokenizer;
use crate::slm::model::{SlmBatch, SlmModel, SlmModelConfig};
use anyhow::Result;
use burn::{
    nn::{attention::generate_padding_mask, transformer::TransformerEncoderConfig},
    optim::{AdamConfig, GradientsParams, Optimizer},
    prelude::*,
    tensor::backend::AutodiffBackend,
    tensor::cast::ToElement,
};
use rand::seq::SliceRandom;
use rand::{rngs::StdRng, SeedableRng};

pub fn run_train<B: AutodiffBackend>(device: B::Device, cfg: SlmConfig) -> Result<()> {
    let conversations = load_conversations(&cfg.common.data_path)?;
    let formatted = format_all(&conversations);
    let corpus: Vec<String> = conversations.iter().map(|c| c.all_text()).collect();

    let tokenizer = CorpusTokenizer::load_or_train(
        &corpus,
        cfg.common.vocab_size,
        &cfg.common.tokenizer_dir,
    )?;

    // Tokenize each conversation; keep sequences that have at least 2 tokens.
    let mut sequences: Vec<Vec<u32>> = Vec::new();
    for text in &formatted {
        let mut ids = tokenizer.encode(text)?;
        if ids.len() < 2 {
            continue;
        }
        // Truncate to max length.
        if ids.len() > cfg.max_seq_length {
            ids.truncate(cfg.max_seq_length);
        }
        sequences.push(ids);
    }
    if sequences.len() < 2 {
        anyhow::bail!("need at least 2 tokenized conversations to train/val split");
    }

    let mut rng = StdRng::seed_from_u64(cfg.common.seed);
    sequences.shuffle(&mut rng);

    let val_count = ((sequences.len() as f64) * cfg.val_ratio).round() as usize;
    let val_count = val_count.clamp(1, sequences.len().saturating_sub(1));
    let val = sequences[..val_count].to_vec();
    let train = sequences[val_count..].to_vec();
    println!("SLM sequences: {} train, {} val", train.len(), val.len());

    let model_cfg = SlmModelConfig {
        transformer: TransformerEncoderConfig::new(cfg.d_model, cfg.d_ff, cfg.n_heads, cfg.n_layers)
            .with_norm_first(true)
            .with_quiet_softmax(true),
        vocab_size: tokenizer.vocab_size(),
        pad_token: tokenizer.pad_id() as usize,
        max_seq_length: cfg.max_seq_length,
    };

    let mut model: SlmModel<B> = model_cfg.init(&device);
    let mut optimizer = AdamConfig::new().init();
    let lr = cfg.learning_rate;

    let ckpt_dir = cfg.common.checkpoint_dir.join("slm");
    checkpoint::ensure_dir(&ckpt_dir)?;

    for epoch in 0..cfg.epochs {
        let train_loss = run_epoch(
            &mut model,
            &mut optimizer,
            lr,
            &tokenizer,
            &train,
            cfg.batch_size,
            cfg.max_seq_length,
            &device,
            true,
        )?;
        let val_loss = run_epoch(
            &mut model,
            &mut optimizer,
            lr,
            &tokenizer,
            &val,
            cfg.batch_size,
            cfg.max_seq_length,
            &device,
            false,
        )?;
        log_lm_epoch(epoch, cfg.epochs, train_loss, val_loss);
    }

    checkpoint::save_model(&ckpt_dir, model)?;
    checkpoint::save_meta(
        &ckpt_dir,
        &CheckpointMeta {
            track: "slm".into(),
            notes: "from-scratch GPT-style causal LM (full-sequence CE; assistant-only masking is a follow-up)".into(),
            epoch: cfg.epochs,
            vocab_size: tokenizer.vocab_size(),
            d_model: cfg.d_model,
            n_layers: cfg.n_layers,
            max_seq_length: cfg.max_seq_length,
        },
    )?;

    println!("SLM training done. Checkpoint: {}", ckpt_dir.display());
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_epoch<B: AutodiffBackend>(
    model: &mut SlmModel<B>,
    optimizer: &mut impl Optimizer<SlmModel<B>, B>,
    lr: f64,
    tokenizer: &CorpusTokenizer,
    sequences: &[Vec<u32>],
    batch_size: usize,
    max_seq_length: usize,
    device: &B::Device,
    train: bool,
) -> Result<f64> {
    let mut loss_meter = AverageMeter::default();
    let pad = tokenizer.pad_id();

    for chunk in sequences.chunks(batch_size) {
        // Causal LM: input = tokens[..T-1] effectively handled by shift targets.
        // We pack full sequences padded; targets are next token (last target = PAD).
        let mut inputs: Vec<Vec<usize>> = Vec::with_capacity(chunk.len());
        let mut targets: Vec<Vec<i32>> = Vec::with_capacity(chunk.len());

        for seq in chunk {
            let mut inp: Vec<usize> = seq.iter().map(|&t| t as usize).collect();
            let mut tgt: Vec<i32> = seq.iter().skip(1).map(|&t| t as i32).collect();
            tgt.push(pad as i32); // last position has no next token → pad (ignored in loss)

            if inp.len() > max_seq_length {
                inp.truncate(max_seq_length);
                tgt.truncate(max_seq_length);
            }
            inputs.push(inp);
            targets.push(tgt);
        }

        let mask = generate_padding_mask::<B>(pad as usize, inputs, Some(max_seq_length), device);

        // Stack targets to [B, T]
        let target_tensors: Vec<_> = targets
            .iter()
            .map(|t| {
                let mut row = t.clone();
                row.resize(max_seq_length, pad as i32);
                Tensor::<B, 1, Int>::from_ints(row.as_slice(), device)
            })
            .collect();
        let targets_t = Tensor::stack(target_tensors, 0);

        let batch = SoftBatch {
            tokens_inputs: mask.tensor,
            targets: targets_t,
            mask_pad: mask.mask,
        };

        // Convert to SlmBatch
        let batch = SlmBatch {
            tokens_inputs: batch.tokens_inputs,
            targets: batch.targets,
            mask_pad: batch.mask_pad,
        };

        if train {
            let output = model.forward_training(batch);
            let loss_v = output.loss.clone().into_scalar().to_f64();
            let grads = output.loss.backward();
            let grads = GradientsParams::from_grads(grads, model);
            *model = optimizer.step(lr, model.clone(), grads);
            loss_meter.update(loss_v, chunk.len());
        } else {
            let output = model.forward_training(batch);
            let loss_v = output.loss.into_scalar().to_f64();
            loss_meter.update(loss_v, chunk.len());
        }
    }

    Ok(loss_meter.average())
}

/// Local helper so the packing block stays readable.
struct SoftBatch<B: Backend> {
    tokens_inputs: Tensor<B, 2, Int>,
    targets: Tensor<B, 2, Int>,
    mask_pad: Tensor<B, 2, Bool>,
}