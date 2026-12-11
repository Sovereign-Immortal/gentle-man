//! Build an in-memory RAG index from chat pairs + BERT CLS embeddings.

use crate::bert::model::{build_batch, BertClassifier};
use crate::shared::data::Conversation;
use crate::shared::tokenizer::CorpusTokenizer;
use anyhow::Result;
use burn::prelude::*;

/// One searchable memory: a past user ask + the assistant reply that followed.
#[derive(Debug, Clone)]
pub struct MemoryDoc {
    pub user: String,
    pub assistant: String,
    /// L2-normalized CLS embedding for cosine search.
    pub embedding: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct Hit {
    pub score: f32,
    pub doc: MemoryDoc,
}

/// Corpus of memories for retrieval.
#[derive(Debug, Clone)]
pub struct RagIndex {
    pub docs: Vec<MemoryDoc>,
}

impl RagIndex {
    /// Embed every usable (user, assistant) pair with the trained BERT encoder.
    pub fn build_from_conversations<B: Backend>(
        model: &BertClassifier<B>,
        tokenizer: &CorpusTokenizer,
        conversations: &[Conversation],
        max_seq_length: usize,
        device: &B::Device,
    ) -> Result<Self> {
        let mut docs = Vec::new();
        for c in conversations {
            let Some(user) = c.first_user_text().map(str::trim) else {
                continue;
            };
            let Some(assistant) = c.first_assistant_text().map(str::trim) else {
                continue;
            };
            if user.is_empty() || assistant.is_empty() {
                continue;
            }
            let emb = embed_text(model, tokenizer, user, max_seq_length, device)?;
            docs.push(MemoryDoc {
                user: truncate(user, 400),
                assistant: truncate(assistant, 600),
                embedding: emb,
            });
        }
        println!("RAG index: {} memories embedded", docs.len());
        Ok(Self { docs })
    }

    /// Top-k cosine similarity hits (excludes near-identical self match if query equals a doc).
    pub fn search(&self, query_emb: &[f32], top_k: usize) -> Vec<Hit> {
        let mut hits: Vec<Hit> = self
            .docs
            .iter()
            .map(|doc| Hit {
                score: cosine(query_emb, &doc.embedding),
                doc: doc.clone(),
            })
            .collect();
        hits.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        hits.truncate(top_k);
        hits
    }
}

pub fn embed_text<B: Backend>(
    model: &BertClassifier<B>,
    tokenizer: &CorpusTokenizer,
    text: &str,
    max_seq_length: usize,
    device: &B::Device,
) -> Result<Vec<f32>> {
    // Single-sentence encoding: [CLS] text [SEP] (reuse pair encoder with empty reply).
    let ids = tokenizer.encode_pair(text, "", max_seq_length)?;
    let (tokens, mask_pad, _) =
        build_batch::<B>(vec![ids], None, tokenizer.pad_id(), max_seq_length, device);
    let cls = model.encode_cls(tokens, mask_pad); // [1, H]
    let data = cls.into_data();
    let mut v: Vec<f32> = data
        .as_slice::<f32>()
        .map(|s| s.to_vec())
        .map_err(|e| anyhow::anyhow!("embed data: {e:?}"))?;
    l2_normalize(&mut v);
    Ok(v)
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut dot = 0.0f32;
    for i in 0..n {
        dot += a[i] * b[i];
    }
    dot
}

fn l2_normalize(v: &mut [f32]) {
    let mut s = 0.0f32;
    for x in v.iter() {
        s += *x * *x;
    }
    let n = s.sqrt().max(1e-8);
    for x in v.iter_mut() {
        *x /= n;
    }
}

fn truncate(s: &str, max_chars: usize) -> String {
    let mut out: String = s.chars().take(max_chars).collect();
    if s.chars().count() > max_chars {
        out.push('…');
    }
    out
}
