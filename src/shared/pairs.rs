//! Build labeled sentence-pair examples for the BERT track.
//!
//! # Task idea (reply matching)
//!
//! BERT cannot generate chat replies. Instead we teach it a related skill:
//!
//! - **Positive (label = 1):** (user message, the real assistant reply)
//! - **Negative (label = 0):** (user message, a reply stolen from another conversation)
//!
//! After training, the model scores how well a candidate reply matches a user
//! message. This is a classic encoder fine-tuning pattern and a good first ML
//! project.

use crate::shared::data::Conversation;
use anyhow::{bail, Result};
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand::rngs::StdRng;

/// One training example for DistilBERT sequence-pair classification.
#[derive(Debug, Clone)]
pub struct BertPairExample {
    pub user_text: String,
    pub reply_text: String,
    /// `1` = real reply, `0` = random reply from another conversation.
    pub label: u32,
}

/// Train / validation split of pair examples.
#[derive(Debug, Clone)]
pub struct PairSplit {
    pub train: Vec<BertPairExample>,
    pub val: Vec<BertPairExample>,
}

/// Create balanced positive/negative pairs and shuffle + split them.
pub fn build_reply_matching_pairs(
    conversations: &[Conversation],
    val_ratio: f64,
    seed: u64,
) -> Result<PairSplit> {
    if !(0.0..1.0).contains(&val_ratio) {
        bail!("val_ratio must be in [0, 1), got {val_ratio}");
    }

    // Collect (user, real_assistant) pairs we can supervise on.
    let mut usable: Vec<(String, String)> = conversations
        .iter()
        .filter_map(|c| {
            let user = c.first_user_text()?.trim();
            let assistant = c.first_assistant_text()?.trim();
            if user.is_empty() || assistant.is_empty() {
                return None;
            }
            Some((user.to_string(), assistant.to_string()))
        })
        .collect();

    if usable.len() < 2 {
        bail!(
            "need at least 2 user/assistant pairs to build positives and negatives (found {})",
            usable.len()
        );
    }

    let mut rng = StdRng::seed_from_u64(seed);
    let mut examples = Vec::with_capacity(usable.len() * 2);

    // Positives: real replies.
    for (user, reply) in &usable {
        examples.push(BertPairExample {
            user_text: user.clone(),
            reply_text: reply.clone(),
            label: 1,
        });
    }

    // Negatives: same user, reply from a different conversation.
    for (idx, (user, _)) in usable.iter().enumerate() {
        let mut neg_idx = rng.gen_range(0..usable.len());
        // Avoid accidentally sampling the true reply when possible.
        if usable.len() > 1 {
            while neg_idx == idx {
                neg_idx = rng.gen_range(0..usable.len());
            }
        }
        examples.push(BertPairExample {
            user_text: user.clone(),
            reply_text: usable[neg_idx].1.clone(),
            label: 0,
        });
    }

    examples.shuffle(&mut rng);

    let val_count = ((examples.len() as f64) * val_ratio).round() as usize;
    let val_count = val_count.clamp(1, examples.len().saturating_sub(1));
    let train = examples[val_count..].to_vec();
    let val = examples[..val_count].to_vec();

    println!(
        "BERT pairs: {} train, {} val (positives+negatives)",
        train.len(),
        val.len()
    );

    // Silence unused mut warning if compiler is picky about usable after loops.
    let _ = &mut usable;

    Ok(PairSplit { train, val })
}