//! Exact Muse Glimmer 1.5 chat template renderer and multi-recipient response parser.
//!
//! Matches `meta-models/Muse-Glimmer-1.5-30B/chat_template.jinja`:
//! - Special tokens:
//!   - `<|begin_of_text|>` (200000), `<|end_of_text|>` (200001)
//!   - `<|eom|>` (200007), `<|eot|>` (200008), `<|start|>` (200022), `<|message|>` (200023)
//! - Recipients: `to=self` (reasoning), `to=commentary`, `to=<tool_name>`, `to=user` (final answer)
//! - Reasoning effort map: `low -> 8`, `medium -> 32`, `high -> 256`, `xhigh -> 512`

use serde::{Deserialize, Serialize};

pub const TOK_BOS: u32 = 200000;
pub const TOK_EOS: u32 = 200001;
pub const TOK_EOM: u32 = 200007;
pub const TOK_EOT: u32 = 200008;
pub const TOK_PAD: u32 = 200018;
pub const TOK_START: u32 = 200022;
pub const TOK_MESSAGE: u32 = 200023;
pub const TOK_VIDEO: u32 = 200091;
pub const TOK_IMAGE: u32 = 200092;
pub const TOK_MASK: u32 = 201818;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    Low,
    Medium,
    High,
    XHigh,
}

impl ReasoningEffort {
    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "low" | "minimal" | "none" | "off" => Some(Self::Low),
            "medium" | "med" => Some(Self::Medium),
            "high" => Some(Self::High),
            "xhigh" | "max" => Some(Self::XHigh),
            _ => None,
        }
    }

    pub fn strength(self) -> u32 {
        match self {
            Self::Low => 8,
            Self::Medium => 32,
            Self::High => 256,
            Self::XHigh => 512,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    #[serde(default)]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
}

fn esc(s: &str) -> String {
    s.replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

fn esc_header(s: &str) -> String {
    esc(s).replace('\r', " ").replace('\n', " ")
}

fn esc_attr(s: &str) -> String {
    esc_header(s)
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// Render chat messages using Muse Glimmer 1.5's exact Jinja template rules.
/// If `force_user_recipient` is true (e.g. `reasoning_effort == "none"`), pre-fills
/// `<|start|>assistant to=user<|message|>` to skip `to=self` reasoning.
pub fn render_chat_prompt(
    messages: &[ChatMessage],
    effort: ReasoningEffort,
    force_user_recipient: bool,
) -> String {
    let mut out = String::with_capacity(2048);
    out.push_str("<|begin_of_text|>");

    let (instructions, rest) = if let Some(first) = messages.first() {
        if first.role == "system" || first.role == "developer" {
            let inst = esc(&first.content)
                .replace("Reasoning effort", "Reasoning strength")
                .replace("Reasoning Effort", "Reasoning Strength")
                .replace("reasoning effort", "reasoning strength")
                .replace("REASONING EFFORT", "REASONING STRENGTH");
            (Some(inst), &messages[1..])
        } else {
            (None, messages)
        }
    } else {
        (None, messages)
    };

    let mut sys_parts: Vec<String> = vec![
        "You are an open source large language model trained by Meta Superintelligence Labs".into(),
        "Knowledge cutoff: 2026-02-28.".into(),
    ];
    if let Some(ref inst) = instructions {
        if !inst.is_empty() {
            sys_parts.push(inst.clone());
        }
    }
    let has_strength = instructions
        .as_deref()
        .map(|s| s.to_ascii_lowercase().contains("reasoning strength:"))
        .unwrap_or(false);
    if !has_strength {
        sys_parts.push(format!("Reasoning strength: {}.", effort.strength()));
    }
    sys_parts.push(
        "Use the appropriate recipient for each message:\n\n\
- \"self\": private reasoning and tool planning.\n\
- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n\
- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n\
# Valid recipients: \"self\", \"commentary\", \"user\"."
            .into(),
    );

    out.push_str("<|start|>system<|message|>");
    out.push_str(&sys_parts.join("\n\n"));
    out.push_str("<|eot|>");

    for m in rest {
        match m.role.as_str() {
            "system" | "developer" => {
                out.push_str("<|start|>");
                out.push_str(&m.role);
                out.push_str("<|message|>");
                out.push_str(&esc(&m.content));
                out.push_str("<|eot|>");
            }
            "user" => {
                out.push_str("<|start|>user<|message|>");
                out.push_str(&esc(&m.content));
                out.push_str("<|eot|>");
            }
            "tool" => {
                let tname = m.name.as_deref().unwrap_or("tool");
                out.push_str("<|start|>tool ");
                out.push_str(&esc_header(tname));
                out.push_str("<|message|><tool_output name=\"");
                out.push_str(&esc_attr(tname));
                out.push_str("\">\n");
                out.push_str(&esc(&m.content));
                out.push_str("\n</tool_output><|eot|>");
            }
            "assistant" => {
                if let Some(ref r) = m.reasoning_content {
                    if !r.is_empty() {
                        out.push_str("<|start|>assistant to=self<|message|>");
                        out.push_str(&esc(r));
                        out.push_str("<|eom|>");
                    }
                }
                if !m.content.is_empty() || m.reasoning_content.as_deref().unwrap_or("").is_empty()
                {
                    out.push_str("<|start|>assistant to=user<|message|>");
                    out.push_str(&esc(&m.content));
                    out.push_str("<|eot|>");
                }
            }
            _ => {}
        }
    }

    if force_user_recipient {
        out.push_str("<|start|>assistant to=user<|message|>");
    } else {
        out.push_str("<|start|>assistant");
    }
    out
}

/// Incremental parser splitting generated Muse Glimmer 1.5 tokens into
/// `reasoning_content` (`to=self`) vs `content` (`to=user` / `to=commentary`).
#[derive(Debug, Default)]
pub struct StreamSegmentParser {
    in_header: bool,
    header_buf: String,
    current_recipient: String,
    #[allow(dead_code)]
    started_in_user: bool,
}

#[derive(Debug, Default)]
pub struct ParsedDelta {
    pub reasoning: String,
    pub content: String,
}

impl StreamSegmentParser {
    pub fn new(force_user_recipient: bool) -> Self {
        Self {
            in_header: !force_user_recipient,
            header_buf: String::new(),
            current_recipient: if force_user_recipient {
                "user".into()
            } else {
                String::new()
            },
            started_in_user: force_user_recipient,
        }
    }

    pub fn push(&mut self, token_id: u32, piece: &str) -> ParsedDelta {
        let mut delta = ParsedDelta::default();
        if token_id == TOK_EOT || token_id == TOK_EOS {
            return delta;
        }
        if token_id == TOK_START {
            self.in_header = true;
            self.header_buf.clear();
            self.current_recipient.clear();
            return delta;
        }
        if token_id == TOK_EOM {
            self.in_header = true;
            self.header_buf.clear();
            return delta;
        }
        if token_id == TOK_MESSAGE {
            self.in_header = false;
            // Parse recipient from header_buf: e.g. " to=self" or "assistant to=user"
            if let Some(pos) = self.header_buf.rfind("to=") {
                self.current_recipient = self.header_buf[pos + 3..].trim().to_string();
            } else if self.current_recipient.is_empty() {
                self.current_recipient = "user".into();
            }
            self.header_buf.clear();
            return delta;
        }

        if self.in_header {
            self.header_buf.push_str(piece);
            return delta;
        }

        if self.current_recipient == "self" {
            delta.reasoning.push_str(piece);
        } else {
            delta.content.push_str(piece);
        }
        delta
    }
}
