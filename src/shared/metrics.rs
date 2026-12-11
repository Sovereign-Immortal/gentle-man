//! Tiny helpers for printing training progress.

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

pub fn log_class_epoch(
    epoch: usize,
    epochs: usize,
    train_loss: f64,
    train_acc: f64,
    val_loss: f64,
    val_acc: f64,
) {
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

pub fn log_lm_epoch(epoch: usize, epochs: usize, train_loss: f64, val_loss: f64) {
    println!(
        "epoch {:>2}/{:<2} | train loss {:.4} | val loss {:.4}",
        epoch + 1,
        epochs,
        train_loss,
        val_loss
    );
}