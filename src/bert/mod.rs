//! Tiny **from-scratch** BERT-style encoder for reply matching.
//!
//! No DistilBERT download — we build a small Transformer encoder and train it
//! on pairs from your parquet.

pub mod infer;
pub mod model;
pub mod train;

pub use infer::run_infer;
pub use train::run_train;