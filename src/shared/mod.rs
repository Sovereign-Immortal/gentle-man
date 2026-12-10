//! Shared building blocks used by both the BERT and SLM tracks.
//!
//! Start here if you are new to ML: data loading and config are the easiest
//! modules to read before diving into model code.

pub mod batch;
pub mod chat_format;
pub mod checkpoint;
pub mod config;
pub mod data;
pub mod metrics;
pub mod pairs;