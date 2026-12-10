//! Tiny helpers for printing training progress.
//!
//! Machine learning training is mostly: repeat (forward → loss → backward →
//! optimizer step) and watch the loss go down. Accuracy is only meaningful for
//! classification (BERT track).

use candle_core::{Result as CandleResult, Tensor};

/// Running average of a scalar metric within an epoch.
#[derive(Debug, Default)]
pub struct AverageMeter {
    sum: f64,
    count: usize,
}

impl AverageMeter {
    pub fn update(&mut self, value: f64, n: usize) {
        self.sum += value * n as f64;
        self.count += n;
    }

    pub fn average(&self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            self.sum / self.count as f64
        }
    }
}

/// Classification accuracy: fraction of argmax(logits) matching labels.
pub fn classification_accuracy(logits: &Tensor, labels: &Tensor) -> CandleResult<f64> {
    // logits: [B, num_classes], labels: [B]
    let preds = logits.argmax(candle_core::D::Minus1)?;
    let correct = preds.eq(labels)?.to_dtype(candle_core::DType::F32)?.sum_all()?;
    let total = labels.dims1()? as f64;
    Ok(correct.to_scalar::<f32>()? as f64 / total)
}

/// Pretty epoch line for classification.
pub fn log_class_epoch(epoch: usize, epochs: usize, train_loss: f64, train_acc: f64, val_loss: f64, val_acc: f64) {
    println!(
        "epoch {:>2}/{:<2} | train loss {:.4} acc {:.3} | val loss {:.4} acc {:.3}",
        epoch + 1,
        epochs,
        train_loss,
        train_acc,
        val_loss,
        val_acc
    );
}

/// Pretty epoch line for language modeling (no accuracy).
pub fn log_lm_epoch(epoch: usize, epochs: usize, train_loss: f64, val_loss: f64) {
    println!(
        "epoch {:>2}/{:<2} | train loss {:.4} | val loss {:.4}",
        epoch + 1,
        epochs,
        train_loss,
        val_loss
    );
}