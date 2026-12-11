//! Load the chat parquet dataset into plain Rust structs.
//!
//! # Dataset shape
//!
//! `data.parquet` follows the Hugging Face "messages" chat format:
//!
//! ```text
//! messages: list of { role: "user" | "assistant" | ..., content: string }
//! ```

use anyhow::{anyhow, bail, Context, Result};
use polars::prelude::*;
use serde::Deserialize;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct ChatTurn {
    pub role: String,
    pub content: String,
}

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

    pub fn all_text(&self) -> String {
        self.messages
            .iter()
            .map(|m| m.content.as_str())
            .collect::<Vec<_>>()
            .join("\n")
    }
}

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
        .context("expected a `messages` column (Hugging Face chat format)")?
        .as_materialized_series()
        .clone();

    let mut conversations = Vec::with_capacity(df.height());
    for row_idx in 0..df.height() {
        let turns = parse_messages_row(&messages_col, row_idx)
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

fn parse_messages_row(messages_col: &Series, row_idx: usize) -> Result<Vec<ChatTurn>> {
    let any = messages_col.get(row_idx)?;
    match any {
        AnyValue::List(series) => parse_struct_list(&series),
        AnyValue::String(s) => Ok(serde_json::from_str(s)?),
        AnyValue::StringOwned(s) => Ok(serde_json::from_str(&s)?),
        other => bail!("unsupported messages cell type: {other:?}"),
    }
}

fn parse_struct_list(series: &Series) -> Result<Vec<ChatTurn>> {
    let ca = series
        .struct_()
        .context("messages list elements are not structs")?;

    // Polars 0.46: pull fields by name, then zip row-wise.
    let roles = ca
        .field_by_name("role")
        .context("struct missing `role` field")?;
    let contents = ca
        .field_by_name("content")
        .context("struct missing `content` field")?;

    if roles.len() != contents.len() {
        bail!("role/content length mismatch inside messages");
    }

    let mut turns = Vec::with_capacity(roles.len());
    for i in 0..roles.len() {
        turns.push(ChatTurn {
            role: any_to_string(&roles.get(i)?)?,
            content: any_to_string(&contents.get(i)?)?,
        });
    }
    Ok(turns)
}

fn any_to_string(value: &AnyValue<'_>) -> Result<String> {
    match value {
        AnyValue::String(s) => Ok((*s).to_string()),
        AnyValue::StringOwned(s) => Ok(s.to_string()),
        AnyValue::Null => Ok(String::new()),
        other => Err(anyhow!("expected string field, got {other:?}")),
    }
}