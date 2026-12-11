//! # gentleman
//!
//! Beginner-friendly Rust project that **trains models from scratch** (no Hugging Face
//! weight downloads) on a chat parquet dataset, using the [Burn](https://burn.dev) ML
//! framework.
//!
//! ## Two learning tracks
//!
//! 1. [`bert`] — tiny **encoder** (BERT-style) for reply-matching classification
//! 2. [`slm`] — tiny **decoder** (GPT-style) for next-token chat generation
//!
//! Shared data / tokenizer / config live in [`shared`]. CPU vs GPU backends live in
//! [`backend`] as separate files.

pub mod backend;
pub mod bench;
pub mod bert;
pub mod dump;
pub mod rag;
pub mod shared;
pub mod slm;

pub use backend::DeviceKind;