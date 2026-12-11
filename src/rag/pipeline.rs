//! End-to-end: retrieve → boss Briefing seed → SLM continue.
//!
//! Models and the RAG index stay loaded in a [`RagSession`] for an interactive REPL.

use crate::bert::model::{build_batch, BertClassifier, BertClassifierConfig};
use crate::rag::index::{embed_text, RagIndex};
use crate::shared::chat_format::format_user_prompt_with_boss_and_thought;
use crate::shared::checkpoint::{self, load_meta};
use crate::shared::config::{BertConfig, SlmConfig};
use crate::shared::data::load_conversations;
use crate::shared::tokenizer::CorpusTokenizer;
use crate::slm::model::{SlmModel, SlmModelConfig};
use anyhow::{bail, Result};
use burn::{nn::transformer::TransformerEncoderConfig, prelude::*};
use std::io::{self, Write};
use std::time::Instant;

/// Loaded BERT + SLM + RAG index kept hot for many prompts.
pub struct RagSession<B: Backend> {
    device: B::Device,
    bert_cfg: BertConfig,
    slm_cfg: SlmConfig,
    tokenizer: CorpusTokenizer,
    bert: BertClassifier<B>,
    slm: SlmModel<B>,
    index: RagIndex,
}

impl<B: Backend> RagSession<B> {
    /// Load tokenizer, both checkpoints, and build the RAG index once.
    pub fn load(device: B::Device, bert_cfg: BertConfig, slm_cfg: SlmConfig) -> Result<Self> {
        let tok_path = CorpusTokenizer::path_in(&bert_cfg.common.tokenizer_dir);
        let bert_dir = bert_cfg.common.checkpoint_dir.join("bert");
        let slm_dir = slm_cfg.common.checkpoint_dir.join("slm");

        if !tok_path.exists()
            || !bert_dir.join("meta.json").exists()
            || !slm_dir.join("meta.json").exists()
        {
            bail!(
                "need trained tokenizer + BERT + SLM checkpoints.\n\
                 Run: cargo run --release -- bert --device cpu\n\
                      cargo run --release -- slm --device cpu"
            );
        }

        let _ = load_meta(&bert_dir)?;
        let _ = load_meta(&slm_dir)?;
        let tokenizer = CorpusTokenizer::from_file(&tok_path)?;

        let bert_model_cfg = BertClassifierConfig {
            transformer: TransformerEncoderConfig::new(
                bert_cfg.d_model,
                bert_cfg.d_ff,
                bert_cfg.n_heads,
                bert_cfg.n_layers,
            )
            .with_norm_first(true)
            .with_quiet_softmax(true),
            n_classes: 2,
            vocab_size: tokenizer.vocab_size(),
            max_seq_length: bert_cfg.max_seq_length,
        };
        let bert = bert_model_cfg.init::<B>(&device);
        let bert = checkpoint::load_model_record(&bert_dir, bert, &device)?;

        let slm_model_cfg = SlmModelConfig {
            transformer: TransformerEncoderConfig::new(
                slm_cfg.d_model,
                slm_cfg.d_ff,
                slm_cfg.n_heads,
                slm_cfg.n_layers,
            )
            .with_norm_first(true)
            .with_quiet_softmax(true),
            vocab_size: tokenizer.vocab_size(),
            pad_token: tokenizer.pad_id() as usize,
            max_seq_length: slm_cfg.max_seq_length,
        };
        let slm = slm_model_cfg.init::<B>(&device);
        let slm = checkpoint::load_model_record(&slm_dir, slm, &device)?;

        println!("loading conversations for RAG memory…");
        let conversations = load_conversations(&bert_cfg.common.data_path)?;

        let t_index = Instant::now();
        let index = RagIndex::build_from_conversations(
            &bert,
            &tokenizer,
            &conversations,
            bert_cfg.max_seq_length,
            &device,
        )?;
        println!(
            "index built in {:.1} ms ({} memories)",
            t_index.elapsed().as_secs_f64() * 1000.0,
            index.docs.len()
        );
        println!("RAG session hot: BERT + SLM + index stay loaded until you quit.\n");

        Ok(Self {
            device,
            bert_cfg,
            slm_cfg,
            tokenizer,
            bert,
            slm,
            index,
        })
    }

    /// One retrieve → boss Briefing seed → SLM continue cycle.
    pub fn answer(&self, prompt: &str, top_k: usize) -> Result<()> {
        let prompt = prompt.trim();
        if prompt.is_empty() {
            bail!("empty prompt");
        }

        let t_ret = Instant::now();
        let query_emb = embed_text(
            &self.bert,
            &self.tokenizer,
            prompt,
            self.bert_cfg.max_seq_length,
            &self.device,
        )?;
        let hits = self.index.search(&query_emb, top_k.max(1));
        println!(
            "retrieved top-{} in {:.1} ms",
            hits.len(),
            t_ret.elapsed().as_secs_f64() * 1000.0
        );

        for (i, h) in hits.iter().enumerate() {
            println!(
                "  hit {}: score={:.3} user[:80]={:?}",
                i + 1,
                h.score,
                h.doc.user.chars().take(80).collect::<String>()
            );
        }

        let mut match_notes = Vec::new();
        for h in &hits {
            let ids = self.tokenizer.encode_pair(
                prompt,
                &h.doc.assistant,
                self.bert_cfg.max_seq_length,
            )?;
            let (tokens, mask_pad, _) = build_batch::<B>(
                vec![ids],
                None,
                self.tokenizer.pad_id(),
                self.bert_cfg.max_seq_length,
                &self.device,
            );
            let probs = self.bert.predict_proba(tokens, mask_pad);
            let values: Vec<f32> = probs
                .into_data()
                .as_slice::<f32>()
                .map(|s| s.to_vec())
                .map_err(|e| anyhow::anyhow!("{e:?}"))?;
            let p_match = values.get(1).copied().unwrap_or(0.0);
            match_notes.push(p_match);
        }

        let (briefing, briefing_seed) = write_boss_briefing(prompt, &hits, &match_notes);
        println!("\n=== boss briefing (system) ===\n{briefing}\n");
        println!("=== boss Briefing seed (assistant prefix) ===\n{briefing_seed}\n");

        // Prefer a shorter packed context so the automatic SLM step still has
        // room to generate (reserve `max_new_tokens` in the sequence window).
        let gen_budget = self.slm_cfg.max_new_tokens.max(1);
        let max_prefix = self
            .slm_cfg
            .max_seq_length
            .saturating_sub(gen_budget)
            .max(32);

        let mut briefing_for_slm = briefing.clone();
        let mut seed_for_slm = briefing_seed.clone();
        let mut full_prompt = format_user_prompt_with_boss_and_thought(
            prompt,
            Some(&briefing_for_slm),
            Some(&seed_for_slm),
        );
        let mut ids = self.tokenizer.encode(&full_prompt)?;

        // If the full boss pack is too long, shrink system then Briefing seed until it fits.
        if ids.len() > max_prefix {
            let shrink = |s: &str, keep: usize| -> String {
                let chars: Vec<char> = s.chars().collect();
                if chars.len() <= keep {
                    s.to_string()
                } else {
                    chars[..keep].iter().collect::<String>() + "…"
                }
            };
            for keep_brief in [900usize, 500, 280, 120] {
                briefing_for_slm = shrink(&briefing, keep_brief);
                for keep_seed in [220usize, 140, 80] {
                    seed_for_slm = shrink(&briefing_seed, keep_seed);
                    full_prompt = format_user_prompt_with_boss_and_thought(
                        prompt,
                        Some(&briefing_for_slm),
                        Some(&seed_for_slm),
                    );
                    ids = self.tokenizer.encode(&full_prompt)?;
                    if ids.len() <= max_prefix {
                        break;
                    }
                }
                if ids.len() <= max_prefix {
                    break;
                }
            }
            if ids.len() > max_prefix {
                // Last resort: Briefing seed only (no long system briefing).
                full_prompt = format_user_prompt_with_boss_and_thought(
                    prompt,
                    None,
                    Some(&seed_for_slm),
                );
                ids = self.tokenizer.encode(&full_prompt)?;
            }
            if ids.len() > max_prefix {
                ids.truncate(max_prefix);
            }
            println!(
                "note: shortened boss pack for SLM (prefix ≤ {max_prefix} tokens so ~{gen_budget} can be generated automatically)"
            );
        }

        let prefix_len = ids.len();

        let input_preview: Vec<u32> = ids.iter().copied().take(24).collect();
        println!(
            "input_tokens: {prefix_len}  (ids preview: {input_preview:?}…)  reserved_for_gen={gen_budget}"
        );

        let t_gen = Instant::now();
        let biases = self
            .tokenizer
            .common_char_logit_biases(self.slm_cfg.gen_common_char_penalty);
        let generated = self.slm.generate_penalized(
            ids,
            self.slm_cfg.max_new_tokens,
            &self.device,
            self.slm_cfg.gen_repetition_penalty,
            self.slm_cfg.gen_frequency_penalty,
            &biases,
            self.slm_cfg.gen_temperature,
            self.slm_cfg.gen_top_k,
        );
        let gen_ms = t_gen.elapsed().as_secs_f64() * 1000.0;
        let new_ids = &generated[prefix_len..];
        let output_tokens = new_ids.len();
        let out_preview: Vec<u32> = new_ids.iter().copied().take(24).collect();
        let continuation = self.tokenizer.decode(new_ids)?;

        println!(
            "output_tokens: {output_tokens}  (ids preview: {out_preview:?}…)  gen={gen_ms:.1} ms"
        );
        println!("=== SLM output (automatic — no separate `slm` command) ===");
        println!("{seed_for_slm}");
        if continuation.trim().is_empty() {
            println!("(no new tokens)");
        } else {
            println!("{}", continuation.trim_end());
        }
        println!();
        Ok(())
    }
}

/// Load once, optionally answer `--prompt`, then keep both models hot in a REPL.
pub fn run_rag_repl<B: Backend>(
    device: B::Device,
    bert_cfg: BertConfig,
    slm_cfg: SlmConfig,
    first_prompt: Option<&str>,
    top_k: usize,
) -> Result<()> {
    let session = RagSession::<B>::load(device, bert_cfg, slm_cfg)?;
    let mut top_k = top_k.max(1);

    if let Some(p) = first_prompt {
        let p = p.trim();
        if !p.is_empty() {
            session.answer(p, top_k)?;
        }
    }

    println!("Interactive RAG (models hot). Commands:");
    println!("  <text>     answer a prompt");
    println!("  :k N       set top_k (currently {top_k})");
    println!("  quit/exit  leave\n");

    let stdin = io::stdin();
    loop {
        print!("rag> ");
        io::stdout().flush()?;
        let mut line = String::new();
        let n = stdin.read_line(&mut line)?;
        if n == 0 {
            // EOF
            println!();
            break;
        }
        let line = line.trim().trim_start_matches('\u{feff}');
        if line.is_empty() {
            continue;
        }
        let lower = line.to_ascii_lowercase();
        if lower == "quit" || lower == "exit" || lower == ":q" {
            break;
        }
        if let Some(rest) = line.strip_prefix(":k") {
            let rest = rest.trim();
            match rest.parse::<usize>() {
                Ok(k) if k >= 1 => {
                    top_k = k;
                    println!("top_k = {top_k}");
                }
                _ => println!("usage: :k N   (N >= 1)"),
            }
            continue;
        }
        if let Err(e) = session.answer(line, top_k) {
            eprintln!("error: {e:#}");
        }
    }

    println!("RAG session ended (models unloaded with process).");
    Ok(())
}

/// Boss writes system instructions + a closing **Briefing** seed for the assistant turn.
fn write_boss_briefing(
    user_prompt: &str,
    hits: &[crate::rag::index::Hit],
    match_probs: &[f32],
) -> (String, String) {
    let mut s = String::new();
    s.push_str("You are the writer. Follow these boss instructions carefully.\n");
    s.push_str(
        "Goal: answer the user's request in a style consistent with similar past examples.\n",
    );
    s.push_str(&format!(
        "User request (summary): {}\n",
        truncate(user_prompt, 220)
    ));
    s.push_str("\nRetrieved examples (RAG):\n");
    for (i, (hit, p)) in hits.iter().zip(match_probs.iter()).enumerate() {
        s.push_str(&format!(
            "{}. similarity={:.2}, reply_match_p={:.2}\n   past_user: {}\n   past_assistant: {}\n",
            i + 1,
            hit.score,
            p,
            truncate(&hit.doc.user, 160),
            truncate(&hit.doc.assistant, 220),
        ));
    }
    s.push_str("\nInstructions:\n");
    s.push_str("- Prefer patterns from the highest-similarity examples.\n");
    s.push_str("- If reply_match_p is low, do not copy that assistant text blindly.\n");
    s.push_str("- Stay on-topic for the current user request.\n");
    s.push_str("- Write the assistant reply only (no meta commentary).\n");

    let seed = write_briefing_seed(hits, match_probs);
    (s, seed)
}

fn write_briefing_seed(hits: &[crate::rag::index::Hit], match_probs: &[f32]) -> String {
    let (best_sim, best_style) = hits
        .first()
        .map(|h| {
            let style = truncate(&h.doc.assistant, 100);
            (h.score, style)
        })
        .unwrap_or((0.0, "no retrieved style".into()));
    let best_p = match_probs.first().copied().unwrap_or(0.0);
    format!("Briefing\n(sim={best_sim:.2}, reply_match_p={best_p:.2}) {best_style}")
}

fn truncate(s: &str, max_chars: usize) -> String {
    let mut out: String = s.chars().take(max_chars).collect();
    if s.chars().count() > max_chars {
        out.push('…');
    }
    out
}
