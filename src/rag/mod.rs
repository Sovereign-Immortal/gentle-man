//! RAG + “boss briefing” pipeline (not MoE routing).
//!
//! Mental model:
//!
//! 1. **Retrieve** similar past user/assistant pairs with BERT CLS embeddings (RAG)
//! 2. **Boss** writes system instructions + a **Thought:** seed in the assistant turn
//! 3. **SLM** continues from that Thought (models stay hot in a REPL session)
//!
//! BERT is a manager who prepares notes — not a switch that picks a different SLM.

pub mod index;
pub mod pipeline;

pub use pipeline::{run_rag, run_rag_repl, RagSession};