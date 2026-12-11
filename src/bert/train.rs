//! Train the from-scratch BERT-style classifier.
//!
//! The loop is written out by hand (instead of hiding it in `Learner`) so you
//! can see: batch → forward → loss → backward → optimizer step.

use crate::bert::model::{build_batch, BertBatch, BertClassifier, BertClassifierConfig};
use crate::shared::checkpoint::{self, CheckpointMeta};
use crate::shared::config::BertConfig;
use crate::shared::data::load_conversations;
use crate::shared::metrics::{log_class_epoch, AverageMeter};
use crate::shared::pairs::build_reply_matching_pairs;
use crate::shared::tokenizer::CorpusTokenizer;
use anyhow::Result;
use burn::{
    nn::transformer::TransformerEncoderConfig,
    optim::{AdamConfig, GradientsParams, Optimizer},
    prelude::*,
    tensor::backend::AutodiffBackend,
    tensor::cast::ToElement,
};

pub fn run_train<B: AutodiffBackend>(device: B::Device, cfg: BertConfig) -> Result<()> {
    let conversations = load_conversations(&cfg.common.data_path)?;

    // Corpus for tokenizer = all chat text.
    let corpus: Vec<String> = conversations.iter().map(|c| c.all_text()).collect();
    let tokenizer = CorpusTokenizer::load_or_train(
        &corpus,
        cfg.common.vocab_size,
        &cfg.common.tokenizer_dir,
    )?;

    let split = build_reply_matching_pairs(&conversations, cfg.val_ratio, cfg.common.seed)?;

    let model_cfg = BertClassifierConfig {
        transformer: TransformerEncoderConfig::new(cfg.d_model, cfg.d_ff, cfg.n_heads, cfg.n_layers)
            .with_norm_first(true)
            .with_quiet_softmax(true),
        n_classes: 2,
        vocab_size: tokenizer.vocab_size(),
        max_seq_length: cfg.max_seq_length,
    };

    let mut model: BertClassifier<B> = model_cfg.init(&device);
    let mut optimizer = AdamConfig::new().init();
    let lr = cfg.learning_rate;

    let ckpt_dir = cfg.common.checkpoint_dir.join("bert");
    checkpoint::ensure_dir(&ckpt_dir)?;

    for epoch in 0..cfg.epochs {
        let (train_loss, train_acc) = run_epoch(
            &mut model,
            &mut optimizer,
            lr,
            &tokenizer,
            &split.train,
            cfg.batch_size,
            cfg.max_seq_length,
            &device,
            true,
        )?;
        let (val_loss, val_acc) = run_epoch(
            &mut model,
            &mut optimizer,
            lr,
            &tokenizer,
            &split.val,
            cfg.batch_size,
            cfg.max_seq_length,
            &device,
            false,
        )?;
        log_class_epoch(epoch, cfg.epochs, train_loss, train_acc, val_loss, val_acc);
    }

    checkpoint::save_model(&ckpt_dir, model)?;
    checkpoint::save_meta(
        &ckpt_dir,
        &CheckpointMeta {
            track: "bert".into(),
            notes: "from-scratch BERT-style reply matching".into(),
            epoch: cfg.epochs,
            vocab_size: tokenizer.vocab_size(),
            d_model: cfg.d_model,
            n_layers: cfg.n_layers,
            max_seq_length: cfg.max_seq_length,
        },
    )?;

    println!("BERT training done. Checkpoint: {}", ckpt_dir.display());
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_epoch<B: AutodiffBackend>(
    model: &mut BertClassifier<B>,
    optimizer: &mut impl Optimizer<BertClassifier<B>, B>,
    lr: f64,
    tokenizer: &CorpusTokenizer,
    examples: &[crate::shared::pairs::BertPairExample],
    batch_size: usize,
    max_seq_length: usize,
    device: &B::Device,
    train: bool,
) -> Result<(f64, f64)> {
    let mut loss_meter = AverageMeter::default();
    let mut acc_meter = AverageMeter::default();

    for chunk in examples.chunks(batch_size) {
        let mut sequences = Vec::with_capacity(chunk.len());
        let mut labels = Vec::with_capacity(chunk.len());
        for ex in chunk {
            sequences.push(tokenizer.encode_pair(&ex.user_text, &ex.reply_text, max_seq_length)?);
            labels.push(ex.label);
        }

        let (tokens, mask_pad, labels_t) = build_batch::<B>(
            sequences,
            Some(&labels),
            tokenizer.pad_id(),
            max_seq_length,
            device,
        );
        let batch = BertBatch {
            tokens,
            labels: labels_t.expect("labels"),
            mask_pad,
        };

        if train {
            let output = model.forward(batch);
            let loss_v = output.loss.clone().into_scalar().to_f64();
            let acc_v = accuracy(&output.output, &output.targets);
            let grads = output.loss.backward();
            let grads = GradientsParams::from_grads(grads, model);
            *model = optimizer.step(lr, model.clone(), grads);
            loss_meter.update(loss_v, chunk.len());
            acc_meter.update(acc_v, chunk.len());
        } else {
            // ValidStep path: no optimizer update.
            let output = model.forward(batch);
            let loss_v = output.loss.into_scalar().to_f64();
            let acc_v = accuracy(&output.output, &output.targets);
            loss_meter.update(loss_v, chunk.len());
            acc_meter.update(acc_v, chunk.len());
        }
    }

    Ok((loss_meter.average(), acc_meter.average()))
}

fn accuracy<B: Backend>(logits: &Tensor<B, 2>, targets: &Tensor<B, 1, Int>) -> f64 {
    let preds = logits.clone().argmax(1).reshape([logits.dims()[0]]);
    let correct = preds.equal(targets.clone()).float().sum().into_scalar().to_f64();
    correct / logits.dims()[0] as f64
}