//! # gentleman
//!
//! A readable, modular Rust learning project that fine-tunes two kinds of models
//! on the same chat parquet dataset:
//!
//! 1. **BERT track** ([`bert`]) — DistilBERT encoder for reply-matching classification
//! 2. **SLM track** ([`slm`]) — SmolLM2-135M causal LM for chat-style generation
//!
//! Shared utilities live in [`shared`]. Device selection (CPU vs CUDA GPU) lives in
//! [`backend`], with CPU and GPU implementations in separate files.

pub mod backend;
pub mod bert;
pub mod shared;
pub mod slm;

pub use backend::{select_device, DeviceKind};