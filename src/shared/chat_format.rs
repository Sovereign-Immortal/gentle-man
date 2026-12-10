//! Turn conversations into text strings for the generative SLM.
//!
//! We use a simple ChatML-like format (also used by many small instruct models):
//!
//! ```text
//! <|im_start|>user
//! Hello!
//! <|im_end|>
//! <|im_start|>assistant
//! Hi there.
//! <|im_end|>
//! ```
//!
//! Keeping formatting in one module means train and infer stay consistent.

use crate::shared::data::Conversation;

pub const IM_START: &str = "<|im_start|>";
pub const IM_END: &str = "<|im_end|>";

/// Format a full conversation for supervised fine-tuning (SFT).
pub fn format_conversation(conversation: &Conversation) -> String {
    let mut out = String::new();
    for turn in &conversation.messages {
        let role = normalize_role(&turn.role);
        out.push_str(IM_START);
        out.push_str(role);
        out.push('\n');
        out.push_str(turn.content.trim());
        out.push('\n');
        out.push_str(IM_END);
        out.push('\n');
    }
    out
}

/// Build a prompt that ends ready for the assistant to continue.
///
/// Used at inference time: we feed this prefix and let the model generate.
pub fn format_user_prompt(user_text: &str) -> String {
    let mut out = String::new();
    out.push_str(IM_START);
    out.push_str("user\n");
    out.push_str(user_text.trim());
    out.push('\n');
    out.push_str(IM_END);
    out.push('\n');
    out.push_str(IM_START);
    out.push_str("assistant\n");
    out
}

fn normalize_role(role: &str) -> &str {
    let r = role.trim().to_ascii_lowercase();
    match r.as_str() {
        "user" | "human" => "user",
        "assistant" | "bot" | "gpt" | "model" => "assistant",
        "system" => "system",
        _ => "user",
    }
}

/// Format every conversation; skip empties.
pub fn format_all(conversations: &[Conversation]) -> Vec<String> {
    conversations
        .iter()
        .map(format_conversation)
        .filter(|s| !s.trim().is_empty())
        .collect()
}