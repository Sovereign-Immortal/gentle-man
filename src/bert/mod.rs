//! DistilBERT reply-matching track.
//!
//! Flow:
//! 1. [`crate::shared::data`] loads chats
//! 2. [`crate::shared::pairs`] builds positive/negative (user, reply) pairs
//! 3. [`model`] loads DistilBERT + a 2-class head
//! 4. [`train`] fine-tunes with cross-entropy
//! 5. [`infer`] scores a new pair

pub mod infer;
pub mod model;
pub mod train;

pub use infer::run_infer;
pub use train::run_train;