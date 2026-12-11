//! Turn conversations into text for the generative SLM.
//!
//! ChatML-like format (easy to read, common in small instruct models):
//!
//! ```text
//! <|im_start|>user
//! Hello!
//! <|im_end|>
//! <|im_start|>assistant
//! Hi there.
//! <|im_end|>
//! ```

use crate::shared::data::Conversation;

pub const IM_START: &str = "<|im_start|>";
pub const IM_END: &str = "<|im_end|>";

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

/// Prompt that ends ready for the assistant to continue (inference).
pub fn format_user_prompt(user_text: &str) -> String {
    format_user_prompt_with_boss(user_text, None)
}

/// Same as [`format_user_prompt`], but the **boss** (BERT+RAG) can prepend a
/// `system` briefing the SLM should follow — like a manager handing notes to a writer.
pub fn format_user_prompt_with_boss(user_text: &str, boss_instructions: Option<&str>) -> String {
    format_user_prompt_with_boss_and_thought(user_text, boss_instructions, None)
}

/// Pack system briefing + user turn, then open the assistant turn with an optional
/// boss **Thought:** seed so the SLM continues from that text (not a blank assistant).
pub fn format_user_prompt_with_boss_and_thought(
    user_text: &str,
    boss_instructions: Option<&str>,
    thought_seed: Option<&str>,
) -> String {
    let mut out = String::new();
    if let Some(brief) = boss_instructions {
        let brief = brief.trim();
        if !brief.is_empty() {
            out.push_str(IM_START);
            out.push_str("system\n");
            out.push_str(brief);
            out.push('\n');
            out.push_str(IM_END);
            out.push('\n');
        }
    }
    out.push_str(IM_START);
    out.push_str("user\n");
    out.push_str(user_text.trim());
    out.push('\n');
    out.push_str(IM_END);
    out.push('\n');
    out.push_str(IM_START);
    out.push_str("assistant\n");
    if let Some(thought) = thought_seed {
        let thought = thought.trim();
        if !thought.is_empty() {
            if thought.to_ascii_lowercase().starts_with("thought:") {
                out.push_str(thought);
            } else {
                out.push_str("Thought: ");
                out.push_str(thought);
            }
            // Leave a newline so the model continues after the seed.
            out.push('\n');
        }
    }
    out
}

fn normalize_role(role: &str) -> &str {
    match role.trim().to_ascii_lowercase().as_str() {
        "user" | "human" => "user",
        "assistant" | "bot" | "gpt" | "model" => "assistant",
        "system" => "system",
        _ => "user",
    }
}

pub fn format_all(conversations: &[Conversation]) -> Vec<String> {
    conversations
        .iter()
        .map(format_conversation)
        .filter(|s| !s.trim().is_empty())
        .collect()
}