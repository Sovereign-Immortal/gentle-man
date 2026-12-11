//! From-scratch **BPE (subword)** tokenizer trained only on this corpus.
//!
//! Specials stay atomic. Text is split into whitespace-separated words; each word
//! is learned as character merges (classic BPE). Target size defaults to 3000.

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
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
const KIND_BPE: &str = "bpe";

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TokenizerJson {
    /// `"bpe"` for subword; missing/other → retrain.
    #[serde(default)]
    kind: String,
    token_to_id: HashMap<String, u32>,
    id_to_token: Vec<String>,
    /// Ordered BPE merges: each pair `(left, right)` → `left + right`.
    #[serde(default)]
    merges: Vec<(String, String)>,
}

/// Subword vocabulary (BPE) + specials, trained on this corpus only.
#[derive(Debug, Clone)]
pub struct CorpusTokenizer {
    token_to_id: HashMap<String, u32>,
    id_to_token: Vec<String>,
    merges: Vec<(String, String)>,
    /// merge string `"a b"` → rank for fast encode
    merge_ranks: HashMap<(String, String), usize>,
    pad_id: u32,
    unk_id: u32,
    cls_id: u32,
    sep_id: u32,
    bos_id: u32,
    eos_id: u32,
}

impl CorpusTokenizer {
    pub fn train_and_save(texts: &[String], vocab_size: usize, dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        fs::create_dir_all(dir)
            .with_context(|| format!("could not create tokenizer dir {}", dir.display()))?;
        if texts.is_empty() {
            bail!("cannot train tokenizer on empty corpus");
        }
        if vocab_size < SPECIAL_TOKENS.len() + 16 {
            bail!("vocab_size {vocab_size} too small for BPE (need room for specials + chars)");
        }

        println!("training BPE tokenizer (target vocab {vocab_size})…");

        // Word → frequency. Words keep leading space as a separate first char when
        // they follow whitespace in the original (GPT-style: space is part of token).
        let mut word_freq: HashMap<Vec<String>, usize> = HashMap::new();
        let mut alphabet: HashMap<String, ()> = HashMap::new();

        for text in texts {
            for word in extract_bpe_words(text) {
                for p in &word {
                    alphabet.insert(p.clone(), ());
                }
                *word_freq.entry(word).or_insert(0) += 1;
            }
        }

        let mut id_to_token: Vec<String> = SPECIAL_TOKENS.iter().map(|s| (*s).to_string()).collect();
        let mut chars: Vec<String> = alphabet.into_keys().collect();
        chars.sort();
        for ch in chars {
            if !id_to_token.iter().any(|t| t == &ch) {
                id_to_token.push(ch);
            }
        }

        let mut merges: Vec<(String, String)> = Vec::new();
        let mut words: Vec<(Vec<String>, usize)> = word_freq.into_iter().collect();

        while id_to_token.len() < vocab_size {
            let Some((left, right)) = most_frequent_pair_weighted(&words) else {
                break;
            };
            let merged = format!("{left}{right}");
            if !id_to_token.iter().any(|t| t == &merged) {
                id_to_token.push(merged);
            }
            merges.push((left.clone(), right.clone()));
            apply_merge_weighted(&mut words, &left, &right);

            if merges.len() % 250 == 0 {
                println!(
                    "  BPE merges={} vocab={}",
                    merges.len(),
                    id_to_token.len()
                );
            }
        }

        let token_to_id: HashMap<String, u32> = id_to_token
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();

        let tok = Self::from_parts(token_to_id, id_to_token, merges)?;
        let path = Self::path_in(dir);
        let json = TokenizerJson {
            kind: KIND_BPE.to_string(),
            token_to_id: tok.token_to_id.clone(),
            id_to_token: tok.id_to_token.clone(),
            merges: tok.merges.clone(),
        };
        fs::write(&path, serde_json::to_string_pretty(&json)?)
            .with_context(|| format!("saving tokenizer {}", path.display()))?;
        println!(
            "saved BPE tokenizer ({} tokens, {} merges) → {}",
            tok.vocab_size(),
            tok.merges.len(),
            path.display()
        );
        Ok(tok)
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = fs::read_to_string(path)
            .with_context(|| format!("load tokenizer {}", path.display()))?;
        let json: TokenizerJson = serde_json::from_str(&text)?;
        if json.kind != KIND_BPE {
            bail!(
                "tokenizer at {} is kind=`{}` (expected `{KIND_BPE}`); delete it or retrain",
                path.display(),
                json.kind
            );
        }
        Self::from_parts(json.token_to_id, json.id_to_token, json.merges)
    }

    pub fn load_or_train(texts: &[String], vocab_size: usize, dir: impl AsRef<Path>) -> Result<Self> {
        let tok_path = Self::path_in(dir.as_ref());
        if tok_path.exists() {
            match Self::from_file(&tok_path) {
                Ok(tok) => {
                    println!("reusing BPE tokenizer ← {}", tok_path.display());
                    return Ok(tok);
                }
                Err(e) => {
                    println!(
                        "existing tokenizer unusable ({e}); retraining BPE → {}",
                        tok_path.display()
                    );
                }
            }
        }
        Self::train_and_save(texts, vocab_size, dir)
    }

    fn from_parts(
        token_to_id: HashMap<String, u32>,
        id_to_token: Vec<String>,
        merges: Vec<(String, String)>,
    ) -> Result<Self> {
        let require = |map: &HashMap<String, u32>, name: &str| -> Result<u32> {
            map.get(name)
                .copied()
                .with_context(|| format!("special token `{name}` missing from vocab"))
        };
        let merge_ranks: HashMap<(String, String), usize> = merges
            .iter()
            .enumerate()
            .map(|(i, (a, b))| ((a.clone(), b.clone()), i))
            .collect();
        Ok(Self {
            pad_id: require(&token_to_id, PAD)?,
            unk_id: require(&token_to_id, UNK)?,
            cls_id: require(&token_to_id, CLS)?,
            sep_id: require(&token_to_id, SEP)?,
            bos_id: require(&token_to_id, BOS)?,
            eos_id: require(&token_to_id, EOS)?,
            token_to_id,
            id_to_token,
            merges,
            merge_ranks,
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

    /// Encode text: specials first, then BPE on each whitespace word.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let pieces = self.tokenize_pieces(text);
        let mut ids = Vec::with_capacity(pieces.len());
        for p in pieces {
            ids.push(*self.token_to_id.get(&p).unwrap_or(&self.unk_id));
        }
        Ok(ids)
    }

    fn tokenize_pieces(&self, text: &str) -> Vec<String> {
        let mut out = Vec::new();
        let chars: Vec<char> = text.chars().collect();
        let mut i = 0;
        while i < chars.len() {
            if let Some((len, special)) = self.match_special_str(&chars[i..]) {
                out.push(special);
                i += len;
                continue;
            }
            // Take one BPE word (optional leading space + non-space run), or a lone space/newline.
            let start = i;
            if chars[i].is_whitespace() {
                // Prefer attaching a single leading space to the following word when possible.
                if i + 1 < chars.len()
                    && !chars[i + 1].is_whitespace()
                    && self.match_special_str(&chars[i + 1..]).is_none()
                {
                    i += 1;
                    while i < chars.len()
                        && !chars[i].is_whitespace()
                        && self.match_special_str(&chars[i..]).is_none()
                    {
                        i += 1;
                    }
                } else {
                    i += 1;
                }
            } else {
                while i < chars.len()
                    && !chars[i].is_whitespace()
                    && self.match_special_str(&chars[i..]).is_none()
                {
                    i += 1;
                }
            }
            let run: String = chars[start..i].iter().collect();
            out.extend(self.bpe_encode_word(&run));
        }
        out
    }

    fn match_special_str(&self, rest: &[char]) -> Option<(usize, String)> {
        let mut best: Option<(usize, String)> = None;
        for special in SPECIAL_TOKENS {
            let s_chars: Vec<char> = special.chars().collect();
            if rest.starts_with(&s_chars)
                && best
                    .as_ref()
                    .map(|(l, _)| s_chars.len() > *l)
                    .unwrap_or(true)
            {
                best = Some((s_chars.len(), (*special).to_string()));
            }
        }
        best
    }

    /// Encode one word with ranked merges (min-rank pair repeatedly).
    fn bpe_encode_word(&self, word: &str) -> Vec<String> {
        if word.is_empty() {
            return Vec::new();
        }
        if self.token_to_id.contains_key(word) && word.chars().count() == 1 {
            return vec![word.to_string()];
        }
        let mut symbols: Vec<String> = word.chars().map(|c| c.to_string()).collect();
        if symbols.len() == 1 {
            return symbols;
        }

        loop {
            let mut best_i: Option<usize> = None;
            let mut best_rank = usize::MAX;
            for i in 0..symbols.len().saturating_sub(1) {
                if let Some(&rank) = self
                    .merge_ranks
                    .get(&(symbols[i].clone(), symbols[i + 1].clone()))
                {
                    if rank < best_rank {
                        best_rank = rank;
                        best_i = Some(i);
                    }
                }
            }
            let Some(i) = best_i else {
                break;
            };
            let merged = format!("{}{}", symbols[i], symbols[i + 1]);
            symbols[i] = merged;
            symbols.remove(i + 1);
            if symbols.len() == 1 {
                break;
            }
        }
        symbols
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
                if matches!(tok, IM_START | IM_END) {
                    out.push_str(tok);
                }
                continue;
            }
            out.push_str(tok);
        }
        Ok(out)
    }

    /// Logit biases for ultra-common short pieces (subword-aware).
    pub fn common_char_logit_biases(&self, penalty: f32) -> Vec<(u32, f32)> {
        if penalty <= 0.0 {
            return Vec::new();
        }
        let weighted: &[(&str, f32)] = &[
            (" ", 1.00),
            ("a", 0.95),
            ("e", 0.90),
            ("n", 0.85),
            ("d", 0.80),
            (" the", 0.75),
            (" and", 0.75),
            ("the", 0.70),
            ("and", 0.70),
            (" an", 0.65),
            ("an", 0.65),
            ("er", 0.50),
            ("in", 0.45),
            ("on", 0.40),
            ("re", 0.40),
            ("th", 0.45),
            ("t", 0.40),
            ("h", 0.35),
            ("i", 0.30),
            ("o", 0.30),
            ("s", 0.35),
        ];
        weighted
            .iter()
            .filter_map(|(piece, w)| {
                self.token_to_id
                    .get(*piece)
                    .copied()
                    .map(|id| (id, -penalty * *w))
            })
            .collect()
    }

    pub fn path_in(dir: impl AsRef<Path>) -> PathBuf {
        dir.as_ref().join("tokenizer.json")
    }
}

/// Split text into BPE training words: optional leading space + non-space run,
/// or a lone whitespace char. Specials are skipped (not used as merge material).
fn extract_bpe_words(text: &str) -> Vec<Vec<String>> {
    let chars: Vec<char> = text.chars().collect();
    let mut words = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        if let Some(len) = match_special_len(&chars[i..]) {
            i += len;
            continue;
        }
        let start = i;
        if chars[i].is_whitespace() {
            if i + 1 < chars.len()
                && !chars[i + 1].is_whitespace()
                && match_special_len(&chars[i + 1..]).is_none()
            {
                i += 1;
                while i < chars.len()
                    && !chars[i].is_whitespace()
                    && match_special_len(&chars[i..]).is_none()
                {
                    i += 1;
                }
            } else {
                i += 1;
            }
        } else {
            while i < chars.len()
                && !chars[i].is_whitespace()
                && match_special_len(&chars[i..]).is_none()
            {
                i += 1;
            }
        }
        let run: String = chars[start..i].iter().collect();
        if !run.is_empty() {
            words.push(run.chars().map(|c| c.to_string()).collect());
        }
    }
    words
}

fn match_special_len(rest: &[char]) -> Option<usize> {
    let mut best = 0usize;
    for special in SPECIAL_TOKENS {
        let s_chars: Vec<char> = special.chars().collect();
        if rest.starts_with(&s_chars) && s_chars.len() > best {
            best = s_chars.len();
        }
    }
    if best > 0 {
        Some(best)
    } else {
        None
    }
}

fn most_frequent_pair_weighted(words: &[(Vec<String>, usize)]) -> Option<(String, String)> {
    let mut counts: HashMap<(String, String), usize> = HashMap::new();
    for (symbols, freq) in words {
        for w in symbols.windows(2) {
            *counts
                .entry((w[0].clone(), w[1].clone()))
                .or_insert(0) += *freq;
        }
    }
    counts
        .into_iter()
        .max_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)))
        .map(|(pair, _)| pair)
}

fn apply_merge_weighted(words: &mut [(Vec<String>, usize)], left: &str, right: &str) {
    for (symbols, _) in words.iter_mut() {
        let mut i = 0;
        let mut next = Vec::with_capacity(symbols.len());
        while i < symbols.len() {
            if i + 1 < symbols.len() && symbols[i] == left && symbols[i + 1] == right {
                next.push(format!("{left}{right}"));
                i += 2;
            } else {
                next.push(symbols[i].clone());
                i += 1;
            }
        }
        *symbols = next;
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
