//! Load the chat parquet dataset into plain Rust structs.
//!
//! # Dataset shape
//!
//! `data.parquet` follows the Hugging Face "messages" chat format:
//!
//! ```text
//! messages: list of { role: "user" | "assistant" | ..., content: string }
//! ```
//!
//! Each row is one conversation. Labels for BERT are built later in [`super::pairs`].

use anyhow::{anyhow, bail, Context, Result};
use polars::prelude::*;
use serde::Deserialize;
use std::path::Path;

/// One turn inside a conversation.
#[derive(Debug, Clone, Deserialize)]
pub struct ChatTurn {
    pub role: String,
    pub content: String,
}

/// One full conversation (one parquet row).
#[derive(Debug, Clone)]
pub struct Conversation {
    pub messages: Vec<ChatTurn>,
}

impl Conversation {
    pub fn first_user_text(&self) -> Option<&str> {
        self.messages
            .iter()
            .find(|m| m.role.eq_ignore_ascii_case("user"))
            .map(|m| m.content.as_str())
    }

    pub fn first_assistant_text(&self) -> Option<&str> {
        self.messages
            .iter()
            .find(|m| m.role.eq_ignore_ascii_case("assistant"))
            .map(|m| m.content.as_str())
    }

    /// All text joined — useful when training a tokenizer on the corpus.
    pub fn all_text(&self) -> String {
        self.messages
            .iter()
            .map(|m| m.content.as_str())
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// Read all conversations from a parquet file.
pub fn load_conversations(path: impl AsRef<Path>) -> Result<Vec<Conversation>> {
    let path = path.as_ref();
    let df = LazyFrame::scan_parquet(
        path.to_string_lossy().as_ref(),
        ScanArgsParquet::default(),
    )
    .with_context(|| format!("failed to open parquet: {}", path.display()))?
    .collect()
    .context("failed to read parquet into a DataFrame")?;

    if df.height() == 0 {
        bail!("parquet file is empty: {}", path.display());
    }

    let messages_col = df
        .column("messages")
        .context("expected a `messages` column (Hugging Face chat format)")?;

    let mut conversations = Vec::with_capacity(df.height());
    for row_idx in 0..df.height() {
        let any = messages_col.get(row_idx)?;
        let turns = parse_messages_anyvalue(&any)
            .with_context(|| format!("could not parse messages at row {row_idx}"))?;
        if turns.is_empty() {
            continue;
        }
        conversations.push(Conversation { messages: turns });
    }

    if conversations.is_empty() {
        bail!("no non-empty conversations found in {}", path.display());
    }

    println!(
        "loaded {} conversations from {}",
        conversations.len(),
        path.display()
    );
    Ok(conversations)
}

fn parse_messages_anyvalue(value: &AnyValue<'_>) -> Result<Vec<ChatTurn>> {
    match value {
        AnyValue::List(series) => parse_messages_list(series),
        AnyValue::String(s) => serde_json::from_str(s).context("messages string was not JSON"),
        AnyValue::StringOwned(s) => {
            serde_json::from_str(s).context("messages string was not JSON")
        }
        other => {
            let json = serde_json::to_value(other)
                .map_err(|e| anyhow!("cannot serialize messages cell: {e}"))?;
            serde_json::from_value(json).context("messages JSON did not match ChatTurn list")
        }
    }
}

fn parse_messages_list(series: &Series) -> Result<Vec<ChatTurn>> {
    let mut turns = Vec::with_capacity(series.len());
    let ca = series
        .struct_()
        .context("messages list elements are not structs")?;

    for i in 0..ca.len() {
        let row = ca.get(i).context("broken struct row inside messages")?;
        let mut role = None;
        let mut content = None;
        for (name, field_value) in row.iter() {
            match name {
                "role" => role = Some(any_to_string(field_value)?),
                "content" => content = Some(any_to_string(field_value)?),
                _ => {}
            }
        }
        turns.push(ChatTurn {
            role: role.ok_or_else(|| anyhow!("message struct missing `role`"))?,
            content: content.ok_or_else(|| anyhow!("message struct missing `content`"))?,
        });
    }
    Ok(turns)
}

fn any_to_string(value: &AnyValue<'_>) -> Result<String> {
    match value {
        AnyValue::String(s) => Ok((*s).to_string()),
        AnyValue::StringOwned(s) => Ok(s.to_string()),
        AnyValue::Null => Ok(String::new()),
        other => Ok(other.to_string()),
    }
}