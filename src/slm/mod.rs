//! Tiny **from-scratch** GPT-style language model (SLM track).
//!
//! No SmolLM download — we define a small causal Transformer and train next-token
//! prediction on ChatML-formatted conversations from your parquet.

pub mod infer;
pub mod model;
pub mod train;

pub use infer::run_infer;
pub use train::run_train;