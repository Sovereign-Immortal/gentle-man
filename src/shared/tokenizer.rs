//! A tiny **from-scratch** character-level tokenizer.
//!
//! Building your own vocab (instead of downloading DistilBERT/GPT tokenizers) is
//! part of the learning path. Characters keep the code short and readable; you can
//! later swap this for BPE without touching the model code much.

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

pub const PAD: &str = "[PAD]";
pub const UNK: &str = "[UNK]";
pub const CLS: &str = "[CLS]";
pub const SEP: &str = "[SEP]";
pub const BOS: &str = "[BOS]";
pub const EOS: &str = "[EOS]";
pub const IM_START: &str = "<|im_start|>";
pub const IM_END: &str = "<|im_end|>";

const SPECIAL_TOKENS: &[&str] = &[PAD, UNK, CLS, SEP, BOS, EOS, IM_START, IM_END];

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TokenizerJson {
    token_to_id: HashMap<String, u32>,
    id_to_token: Vec<String>,
}

/// Character + special-token vocabulary trained on this corpus only.
#[derive(Debug, Clone)]
pub struct CorpusTokenizer {
    token_to_id: HashMap<String, u32>,
    id_to_token: Vec<String>,
    pad_id: u32,
    unk_id: u32,
    cls_id: u32,
    sep_id: u32,
    bos_id: u32,
    eos_id: u32,
}

impl CorpusTokenizer {
    pub fn train_and_save(texts: &[String], _vocab_size: usize, dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        fs::create_dir_all(dir)
            .with_context(|| format!("could not create tokenizer dir {}", dir.display()))?;
        if texts.is_empty() {
            bail!("cannot train tokenizer on empty corpus");
        }

        let mut chars = HashSet::new();
        for text in texts {
            for ch in text.chars() {
                chars.insert(ch);
            }
        }
        // Also include ChatML markers' characters (already covered if present in text).

        let mut id_to_token: Vec<String> = SPECIAL_TOKENS.iter().map(|s| (*s).to_string()).collect();
        let mut sorted_chars: Vec<char> = chars.into_iter().collect();
        sorted_chars.sort_unstable();
        for ch in sorted_chars {
            let s = ch.to_string();
            if !SPECIAL_TOKENS.contains(&s.as_str()) {
                id_to_token.push(s);
            }
        }

        let token_to_id: HashMap<String, u32> = id_to_token
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();

        let tok = Self::from_maps(token_to_id, id_to_token)?;
        let path = Self::path_in(dir);
        let json = TokenizerJson {
            token_to_id: tok.token_to_id.clone(),
            id_to_token: tok.id_to_token.clone(),
        };
        fs::write(&path, serde_json::to_string_pretty(&json)?)
            .with_context(|| format!("saving tokenizer {}", path.display()))?;
        println!(
            "saved character tokenizer ({} tokens) → {}",
            tok.vocab_size(),
            path.display()
        );
        Ok(tok)
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = fs::read_to_string(path)
            .with_context(|| format!("load tokenizer {}", path.display()))?;
        let json: TokenizerJson = serde_json::from_str(&text)?;
        Self::from_maps(json.token_to_id, json.id_to_token)
    }

    pub fn load_or_train(texts: &[String], vocab_size: usize, dir: impl AsRef<Path>) -> Result<Self> {
        let tok_path = Self::path_in(dir.as_ref());
        if tok_path.exists() {
            println!("reusing tokenizer ← {}", tok_path.display());
            Self::from_file(tok_path)
        } else {
            Self::train_and_save(texts, vocab_size, dir)
        }
    }

    fn from_maps(token_to_id: HashMap<String, u32>, id_to_token: Vec<String>) -> Result<Self> {
        let require = |map: &HashMap<String, u32>, name: &str| -> Result<u32> {
            map.get(name)
                .copied()
                .with_context(|| format!("special token `{name}` missing from vocab"))
        };
        Ok(Self {
            pad_id: require(&token_to_id, PAD)?,
            unk_id: require(&token_to_id, UNK)?,
            cls_id: require(&token_to_id, CLS)?,
            sep_id: require(&token_to_id, SEP)?,
            bos_id: require(&token_to_id, BOS)?,
            eos_id: require(&token_to_id, EOS)?,
            token_to_id,
            id_to_token,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    pub fn pad_id(&self) -> u32 {
        self.pad_id
    }
    pub fn cls_id(&self) -> u32 {
        self.cls_id
    }
    pub fn sep_id(&self) -> u32 {
        self.sep_id
    }
    pub fn bos_id(&self) -> u32 {
        self.bos_id
    }
    pub fn eos_id(&self) -> u32 {
        self.eos_id
    }

    /// Encode text. Multi-char specials (`<|im_start|>`, …) are matched greedily.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        let mut i = 0;
        let chars: Vec<char> = text.chars().collect();
        while i < chars.len() {
            if let Some((len, id)) = self.match_special(&chars[i..]) {
                ids.push(id);
                i += len;
                continue;
            }
            let ch = chars[i].to_string();
            ids.push(*self.token_to_id.get(&ch).unwrap_or(&self.unk_id));
            i += 1;
        }
        Ok(ids)
    }

    fn match_special(&self, rest: &[char]) -> Option<(usize, u32)> {
        // Longest-first so `<|im_start|>` wins over `<`.
        let mut best: Option<(usize, u32)> = None;
        for special in SPECIAL_TOKENS {
            let s_chars: Vec<char> = special.chars().collect();
            if rest.starts_with(&s_chars) {
                let id = *self.token_to_id.get(*special)?;
                if best.map(|(l, _)| s_chars.len() > l).unwrap_or(true) {
                    best = Some((s_chars.len(), id));
                }
            }
        }
        best
    }

    /// BERT-style pair: `[CLS] user [SEP] reply [SEP]`.
    pub fn encode_pair(&self, user: &str, reply: &str, max_len: usize) -> Result<Vec<u32>> {
        let mut user_ids = self.encode(user)?;
        let mut reply_ids = self.encode(reply)?;
        let budget = max_len.saturating_sub(3);
        truncate_pair(&mut user_ids, &mut reply_ids, budget);

        let mut ids = Vec::with_capacity(max_len);
        ids.push(self.cls_id);
        ids.extend(user_ids);
        ids.push(self.sep_id);
        ids.extend(reply_ids);
        ids.push(self.sep_id);
        Ok(ids)
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        let mut out = String::new();
        for &id in ids {
            let tok = self
                .id_to_token
                .get(id as usize)
                .map(|s| s.as_str())
                .unwrap_or(UNK);
            if SPECIAL_TOKENS.contains(&tok) {
                // Keep ChatML markers visible; skip pure structural tokens.
                if matches!(tok, IM_START | IM_END) {
                    out.push_str(tok);
                }
                continue;
            }
            out.push_str(tok);
        }
        Ok(out)
    }

    /// Look up a single-character token id (if present in the vocab).
    pub fn id_of_char(&self, ch: char) -> Option<u32> {
        self.token_to_id.get(&ch.to_string()).copied()
    }

    /// Logit biases that down-weight ultra-common English characters/space.
    /// Helps greedy decoding avoid endless `and` / `an` / `are` loops on this tiny LM.
    pub fn common_char_logit_biases(&self, penalty: f32) -> Vec<(u32, f32)> {
        if penalty <= 0.0 {
            return Vec::new();
        }
        // Heavier penalty on letters that dominate "and/an/are/the/a/e".
        let weighted = [
            (' ', 1.00),
            ('a', 0.95),
            ('e', 0.90),
            ('n', 0.85),
            ('d', 0.80),
            ('r', 0.55),
            ('t', 0.50),
            ('h', 0.45),
            ('i', 0.35),
            ('o', 0.35),
            ('s', 0.40),
        ];
        weighted
            .into_iter()
            .filter_map(|(ch, w)| self.id_of_char(ch).map(|id| (id, -penalty * w)))
            .collect()
    }

    pub fn path_in(dir: impl AsRef<Path>) -> PathBuf {
        dir.as_ref().join("tokenizer.json")
    }
}

fn truncate_pair(a: &mut Vec<u32>, b: &mut Vec<u32>, budget: usize) {
    while a.len() + b.len() > budget {
        if a.len() > b.len() {
            a.pop();
        } else if !b.is_empty() {
            b.pop();
        } else {
            break;
        }
    }
}