//! Shared building blocks for both tracks.
//!
//! Read these first if you are new to ML:
//! [`data`] → [`tokenizer`] → [`pairs`] / [`chat_format`] → [`config`].

pub mod batch;
pub mod chat_format;
pub mod checkpoint;
pub mod config;
pub mod data;
pub mod metrics;
pub mod pairs;
pub mod tokenizer;