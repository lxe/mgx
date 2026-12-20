//! Exact Muse Glimmer 1.5 chat template renderer and multi-recipient response parser.
//!
//! Matches `meta-models/Muse-Glimmer-1.5-30B/chat_template.jinja`:
//! - Special tokens:
//!   - `<|begin_of_text|>` (200000), `<|end_of_text|>` (200001)
//!   - `<|eom|>` (200007), `<|eot|>` (200008), `<|start|>` (200022), `<|message|>` (200023)
//! - Recipients: `to=self` (reasoning), `to=commentary`, `to=<tool_name>`, `to=user` (final answer)
//! - Native tool calls: `<atem:function_calls><atem:invoke name="..."><atem:parameter name="...">...</atem:parameter></atem:invoke></atem:function_calls>`
//! - Reasoning effort map: `low -> 8`, `medium -> 32`, `high -> 256`, `xhigh -> 512`

use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

static GLOBAL_TOOL_CALL_SEQ: AtomicU64 = AtomicU64::new(1);

fn next_unique_call_id() -> String {
    let seq = GLOBAL_TOOL_CALL_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("call_mgx_{seq}")
}

pub const TOK_BOS: u32 = 200000;
pub const TOK_EOS: u32 = 200001;
pub const TOK_EOM: u32 = 200007;
pub const TOK_EOT: u32 = 200008;
pub const TOK_PAD: u32 = 200018;
pub const TOK_START: u32 = 200022;
pub const TOK_MESSAGE: u32 = 200023;
pub const TOK_IMAGE_START: u32 = 200080;
pub const TOK_IMAGE_END: u32 = 200081;
pub const TOK_VIDEO: u32 = 200091;
pub const TOK_IMAGE: u32 = 200092;
pub const TOK_PATCH: u32 = 200092;
pub const TOK_MASK: u32 = 201818;

/// Internal sentinel placed in `ChatMessage::content` for each attached image part so
/// user/tool literal `<|patch|>` strings stay escaped while real images render as `<|patch|>`.
pub const IMG_SENTINEL: &str = "\u{E000}MGX_IMG_PLACEHOLDER\u{E001}";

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

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// JSON object string of tool arguments (e.g. `{"path":"src/main.rs"}`).
    pub arguments: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    #[serde(default)]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub tool_calls: Vec<ToolCall>,
}

fn esc(s: &str) -> String {
    s.replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

fn esc_with_images(s: &str) -> String {
    esc(s).replace(IMG_SENTINEL, "<|patch|>")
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

fn unesc_attr(s: &str) -> String {
    s.replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

fn to_json_compact(v: &Value) -> String {
    serde_json::to_string(v).unwrap_or_else(|_| "{}".into())
}

fn render_fn_line(name: &str, fn_obj: &Value, deferred: bool) -> String {
    let desc = fn_obj
        .get("description")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    if deferred {
        let d = if desc.is_empty() {
            "[deferred: use tool_search to load full schema]".to_string()
        } else {
            format!("{desc} [deferred: use tool_search to load full schema]")
        };
        return format!(
            "\n{{\"name\": {}, \"description\": {}, \"defer_loading\": true}}",
            esc(&to_json_compact(&Value::String(name.to_string()))),
            esc(&to_json_compact(&Value::String(d)))
        );
    }

    let p_json = match fn_obj.get("parameters") {
        Some(Value::Object(m)) if m.is_empty() => {
            "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}".to_string()
        }
        Some(Value::Object(m)) if !m.contains_key("additionalProperties") => {
            let mut cloned = m.clone();
            cloned.insert("additionalProperties".into(), Value::Bool(false));
            to_json_compact(&Value::Object(cloned))
        }
        Some(other) if !other.is_null() => to_json_compact(other),
        _ => {
            "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}".to_string()
        }
    };

    format!(
        "\n{{\"name\": {}, \"description\": {}, \"parameters\": {}}}",
        esc(&to_json_compact(&Value::String(name.to_string()))),
        esc(&to_json_compact(&Value::String(desc.to_string()))),
        esc(&p_json)
    )
}

fn render_tool_defs(tools: &[Value]) -> String {
    let mut out = String::with_capacity(2048);
    out.push_str(
        "In this environment you have access to a set of tools you can use to answer the user's question.\n\n\
You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n\
<atem:function_calls>\n\
<atem:invoke name=\"$FUNCTION_NAME\">\n\
<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n\
...\n\
</atem:invoke>\n\
</atem:function_calls>\n\n\
String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n\
Here are the functions available in JSONSchema format:\n",
    );

    let mut meta = String::new();
    let mut fns = String::new();
    let mut loose = false;

    for tool in tools {
        let is_ns = tool.get("type").and_then(|v| v.as_str()) == Some("namespace");
        if is_ns {
            let ns_name = tool.get("name").and_then(|v| v.as_str()).unwrap_or("");
            let ns_deferred = tool
                .get("defer_loading")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let mut ns_desc = tool
                .get("description")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            if ns_deferred {
                if !ns_desc.is_empty() {
                    ns_desc.push(' ');
                }
                ns_desc.push_str("[deferred: use tool_search to discover functions]");
            }
            if ns_deferred {
                meta.push_str(&format!(
                    "\n{{\"name\": {}, \"description\": {}, \"has_deferred_functions\": true}}",
                    esc(&to_json_compact(&Value::String(ns_name.to_string()))),
                    esc(&to_json_compact(&Value::String(ns_desc)))
                ));
            } else {
                meta.push_str(&format!(
                    "\n{{\"name\": {}, \"description\": {}}}",
                    esc(&to_json_compact(&Value::String(ns_name.to_string()))),
                    esc(&to_json_compact(&Value::String(ns_desc)))
                ));
            }
            if let Some(members) = tool.get("tools").and_then(|v| v.as_array()) {
                let mut any_t = false;
                let mut any_f = false;
                for m in members {
                    let f = m.get("function").unwrap_or(m);
                    let d = f.get("defer_loading").and_then(|v| v.as_bool());
                    if d != Some(false) {
                        any_t = true;
                    }
                    if d == Some(false) {
                        any_f = true;
                    }
                }
                for m in members {
                    let f = m.get("function").unwrap_or(m);
                    let mname = f.get("name").and_then(|v| v.as_str()).unwrap_or("");
                    let explicit_eager =
                        any_t && any_f && f.get("defer_loading").and_then(|v| v.as_bool()) == Some(false);
                    if !ns_deferred || explicit_eager {
                        let def = if ns_deferred {
                            !explicit_eager
                        } else {
                            f.get("defer_loading").and_then(|v| v.as_bool()).unwrap_or(false)
                        };
                        fns.push_str(&render_fn_line(&format!("{ns_name}.{mname}"), f, def));
                    }
                }
            }
        } else {
            let f = tool.get("function").unwrap_or(tool);
            let name = f.get("name").and_then(|v| v.as_str()).unwrap_or("");
            if !loose {
                meta.push_str("\n{\"name\": \"\", \"description\": \"\"}");
                loose = true;
            }
            let def = f
                .get("defer_loading")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            fns.push_str(&render_fn_line(name, f, def));
        }
    }

    out.push_str("// Tool metadata");
    out.push_str(&meta);
    out.push_str("\n// Function schemas");
    out.push_str(&fns);
    out.push_str(
        "\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n\
(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n\
to=example_tool_name_1.example_function_name_1\n\n\
<atem:function_calls>\n\
<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n\
<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n\
</atem:invoke>\n\
</atem:function_calls>\n\n\
to=example_tool_name_2.example_function_name_2\n\n\
<atem:function_calls>\n\
<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n\
<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\n\
that can span\n\
\"multiple\" lines\n\
</atem:parameter>\n\
<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n\
</atem:invoke>\n\
</atem:function_calls>\n\n\
Tool Use Constraints:\n\
You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.",
    );
    out
}

fn render_valid_recipients(tools: Option<&[Value]>) -> String {
    let mut recipients: Vec<String> = vec!["\"self\"".into(), "\"commentary\"".into()];
    let mut out = String::from(
        "Use the appropriate recipient for each message:\n\n\
- \"self\": private reasoning and tool planning.\n\
- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n",
    );

    if let Some(ts) = tools {
        if !ts.is_empty() {
            let mut names: BTreeSet<String> = BTreeSet::new();
            let mut first_loose: Option<String> = None;
            for t in ts {
                if t.get("type").and_then(|v| v.as_str()) == Some("namespace") {
                    if let Some(ns) = t.get("name").and_then(|v| v.as_str()) {
                        names.insert(format!("{ns}.*"));
                    }
                } else if first_loose.is_none() {
                    let f = t.get("function").unwrap_or(t);
                    if let Some(n) = f.get("name").and_then(|v| v.as_str()) {
                        first_loose = Some(n.to_string());
                        names.insert(format!("[func_name] (e.g., {n})"));
                    }
                }
            }
            for n in names {
                recipients.push(format!("\"{}\"", esc_header(&n)));
            }
            out.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
        }
    }

    recipients.push("\"user\"".into());
    out.push_str(
        "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n# Valid recipients: ",
    );
    out.push_str(&recipients.join(", "));
    out.push('.');
    out
}

fn render_atem(tc: &ToolCall) -> String {
    let mut out = String::with_capacity(tc.arguments.len() + 128);
    out.push_str("<atem:function_calls>\n<atem:invoke name=\"");
    out.push_str(&esc_attr(&tc.name));
    out.push_str("\">\n");

    if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&tc.arguments) {
        for (k, v) in map {
            out.push_str("<atem:parameter name=\"");
            out.push_str(&esc_attr(&k));
            out.push_str("\">");
            match v {
                Value::Bool(b) => out.push_str(if b { "true" } else { "false" }),
                Value::Null => out.push_str("null"),
                Value::String(s) => out.push_str(&esc(&s)),
                Value::Number(n) => out.push_str(&esc(&n.to_string())),
                other => out.push_str(&esc(&to_json_compact(&other))),
            }
            out.push_str("</atem:parameter>\n");
        }
    }

    out.push_str("</atem:invoke>\n</atem:function_calls>");
    out
}

/// Render chat messages using Muse Glimmer 1.5's exact Jinja template rules (no tools).
pub fn render_chat_prompt(
    messages: &[ChatMessage],
    effort: ReasoningEffort,
    force_user_recipient: bool,
) -> String {
    render_chat_prompt_with_tools(messages, None, effort, force_user_recipient)
}

/// Render chat messages + optional OpenAI `tools` definitions using Muse Glimmer 1.5's exact
/// `chat_template.jinja` rules (`<atem:function_calls>`, `to=<tool_name>`, `role="tool"`).
pub fn render_chat_prompt_with_tools(
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    effort: ReasoningEffort,
    force_user_recipient: bool,
) -> String {
    let has_tools = tools.map_or(false, |t| !t.is_empty());
    let mut out = String::with_capacity(4096);
    out.push_str("<|begin_of_text|>");

    // Track tool_call_id -> function name progressively while walking `messages` so even
    // if an external client reuses an ID across turns, each `role == "tool"` resolves to
    // the most recent preceding assistant tool call instead of mutating earlier turns!
    let mut tc_id_to_name: HashMap<&str, &str> = HashMap::new();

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
    if let Some(ts) = tools {
        if !ts.is_empty() {
            sys_parts.push(render_tool_defs(ts));
        }
    }
    let has_strength = instructions
        .as_deref()
        .map(|s| s.to_ascii_lowercase().contains("reasoning strength:"))
        .unwrap_or(false);
    if !has_strength {
        sys_parts.push(format!("Reasoning strength: {}.", effort.strength()));
    }
    sys_parts.push(render_valid_recipients(tools));

    out.push_str("<|start|>system<|message|>");
    out.push_str(&sys_parts.join("\n\n"));
    out.push_str("<|eot|>");

    for (idx, m) in rest.iter().enumerate() {
        let next_same_role = rest
            .get(idx + 1)
            .map_or(false, |nm| nm.role == m.role);
        let end_tok = if next_same_role { "<|eom|>" } else { "<|eot|>" };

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
                out.push_str(&esc_with_images(&m.content));
                out.push_str("<|eot|>");
            }
            "tool" => {
                let tname = m
                    .name
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .or_else(|| {
                        m.tool_call_id
                            .as_deref()
                            .and_then(|id| tc_id_to_name.get(id).copied())
                    })
                    .or(m.tool_call_id.as_deref())
                    .unwrap_or("tool");
                out.push_str("<|start|>tool ");
                out.push_str(&esc_header(tname));
                out.push_str("<|message|><tool_output name=\"");
                out.push_str(&esc_attr(tname));
                out.push_str("\">\n");
                out.push_str(&esc_with_images(&m.content));
                out.push_str("\n</tool_output><|eot|>");
            }
            "assistant" => {
                for tc in &m.tool_calls {
                    if !tc.id.is_empty() && !tc.name.is_empty() {
                        tc_id_to_name.insert(tc.id.as_str(), tc.name.as_str());
                    }
                }
                if let Some(ref r) = m.reasoning_content {
                    if !r.is_empty() {
                        out.push_str("<|start|>assistant to=self<|message|>");
                        out.push_str(&esc(r));
                        out.push_str("<|eom|>");
                    }
                }
                if !m.tool_calls.is_empty() {
                    if !m.content.is_empty() {
                        out.push_str("<|start|>assistant to=commentary<|message|>");
                        out.push_str(&esc(&m.content));
                        out.push_str("<|eom|>");
                    }
                    let n_tc = m.tool_calls.len();
                    for (j, tc) in m.tool_calls.iter().enumerate() {
                        out.push_str("<|start|>assistant to=");
                        out.push_str(&esc_header(&tc.name));
                        out.push_str("<|message|>");
                        out.push_str(&render_atem(tc));
                        out.push_str(if j + 1 == n_tc { end_tok } else { "<|eom|>" });
                    }
                } else if !m.content.is_empty()
                    || m.reasoning_content.as_deref().unwrap_or("").is_empty()
                {
                    out.push_str("<|start|>assistant to=user<|message|>");
                    out.push_str(&esc(&m.content));
                    out.push_str("<|eot|>");
                }
            }
            _ => {}
        }
    }

    if force_user_recipient && !has_tools {
        out.push_str("<|start|>assistant to=user<|message|>");
    } else {
        out.push_str("<|start|>assistant");
    }
    out
}

/// Extract parameter JSON-Schema types (`fn_name -> param_name -> "string"|"integer"|"number"|"boolean"|"array"|"object"`)
/// from OpenAI `tools` definitions for accurate `<atem:parameter>` coercion.
pub type ToolParamSchemas = HashMap<String, HashMap<String, String>>;

pub fn extract_tool_param_schemas(tools: Option<&[Value]>) -> ToolParamSchemas {
    let mut out = ToolParamSchemas::new();
    let Some(ts) = tools else {
        return out;
    };
    let mut add_fn = |full_name: String, fn_obj: &Value| {
        let mut pmap = HashMap::new();
        if let Some(props) = fn_obj
            .get("parameters")
            .and_then(|p| p.get("properties"))
            .and_then(|p| p.as_object())
        {
            for (k, v) in props {
                let ty = match v.get("type") {
                    Some(Value::String(s)) => Some(s.clone()),
                    Some(Value::Array(arr)) => arr
                        .iter()
                        .filter_map(|x| x.as_str())
                        .find(|&s| s != "null")
                        .map(|s| s.to_string()),
                    _ => None,
                };
                if let Some(t) = ty {
                    pmap.insert(k.clone(), t);
                }
            }
        }
        out.insert(full_name, pmap);
    };

    for t in ts {
        if t.get("type").and_then(|v| v.as_str()) == Some("namespace") {
            let ns = t.get("name").and_then(|v| v.as_str()).unwrap_or("");
            if let Some(members) = t.get("tools").and_then(|v| v.as_array()) {
                for m in members {
                    let f = m.get("function").unwrap_or(m);
                    if let Some(n) = f.get("name").and_then(|v| v.as_str()) {
                        add_fn(format!("{ns}.{n}"), f);
                    }
                }
            }
        } else {
            let f = t.get("function").unwrap_or(t);
            if let Some(n) = f.get("name").and_then(|v| v.as_str()) {
                add_fn(n.to_string(), f);
            }
        }
    }
    out
}

fn coerce_param_value(raw: &str, expected_type: Option<&str>) -> Value {
    match expected_type {
        Some("string") => Value::String(raw.to_string()),
        Some("integer") => {
            let t = raw.trim();
            if let Ok(i) = t.parse::<i64>() {
                Value::Number(i.into())
            } else if let Ok(v) = serde_json::from_str::<Value>(t) {
                v
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("number") => {
            let t = raw.trim();
            if let Ok(i) = t.parse::<i64>() {
                Value::Number(i.into())
            } else if let Ok(f) = t.parse::<f64>() {
                serde_json::Number::from_f64(f)
                    .map(Value::Number)
                    .unwrap_or_else(|| Value::String(raw.to_string()))
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("boolean") => match raw.trim() {
            "true" | "True" | "TRUE" => Value::Bool(true),
            "false" | "False" | "FALSE" => Value::Bool(false),
            _ => Value::String(raw.to_string()),
        },
        Some("array") | Some("object") => {
            serde_json::from_str::<Value>(raw.trim()).unwrap_or_else(|_| Value::String(raw.to_string()))
        }
        _ => {
            // Heuristic when schema type is unknown: only coerce JSON objects/arrays/bools/null/numbers if unambiguous.
            let t = raw.trim();
            if (t.starts_with('{') && t.ends_with('}')) || (t.starts_with('[') && t.ends_with(']')) {
                if let Ok(v) = serde_json::from_str::<Value>(t) {
                    return v;
                }
            }
            if t == "true" {
                return Value::Bool(true);
            }
            if t == "false" {
                return Value::Bool(false);
            }
            if t == "null" {
                return Value::Null;
            }
            Value::String(raw.to_string())
        }
    }
}

fn parse_attr_name(tag_open: &str) -> Option<String> {
    let key = "name=\"";
    let start = tag_open.find(key)? + key.len();
    let rest = &tag_open[start..];
    let end = rest.find('"')?;
    Some(unesc_attr(&rest[..end]))
}

/// Parse `<atem:invoke name="...">...</atem:invoke>` blocks from a tool segment body.
pub fn parse_atem_calls(
    body: &str,
    fallback_name: &str,
    schemas: &ToolParamSchemas,
    next_id: &mut usize,
) -> Vec<ToolCall> {
    let mut calls = Vec::new();
    let mut cursor = body;

    while let Some(inv_pos) = cursor.find("<atem:invoke") {
        let after_inv = &cursor[inv_pos..];
        let Some(tag_end) = after_inv.find('>') else {
            break;
        };
        let open_tag = &after_inv[..=tag_end];
        let fn_name = parse_attr_name(open_tag).unwrap_or_else(|| fallback_name.to_string());
        let inner_start = &after_inv[tag_end + 1..];
        let (inner, advance_after) = if let Some(close_pos) = inner_start.find("</atem:invoke>") {
            (
                &inner_start[..close_pos],
                &inner_start[close_pos + "</atem:invoke>".len()..],
            )
        } else {
            (inner_start, "")
        };

        let pschema = schemas.get(&fn_name);
        let mut args_map = Map::new();
        let mut pcur = inner;
        while let Some(p_pos) = pcur.find("<atem:parameter") {
            let after_p = &pcur[p_pos..];
            let Some(ptag_end) = after_p.find('>') else {
                break;
            };
            let p_open = &after_p[..=ptag_end];
            let pname = parse_attr_name(p_open).unwrap_or_default();
            let val_start = &after_p[ptag_end + 1..];
            let (raw_val, next_pcur) = if let Some(pclose) = val_start.find("</atem:parameter>") {
                (
                    &val_start[..pclose],
                    &val_start[pclose + "</atem:parameter>".len()..],
                )
            } else {
                (val_start, "")
            };
            if !pname.is_empty() {
                let expected = pschema.and_then(|m| m.get(&pname)).map(|s| s.as_str());
                args_map.insert(pname, coerce_param_value(raw_val, expected));
            }
            pcur = next_pcur;
        }

        let id = next_unique_call_id();
        *next_id += 1;
        calls.push(ToolCall {
            id,
            name: fn_name,
            arguments: to_json_compact(&Value::Object(args_map)),
        });

        cursor = advance_after;
    }

    // Fallback: if recipient was a tool name and body is raw JSON object (no `<atem:invoke>`),
    // still expose it as a valid tool call.
    if calls.is_empty() && !fallback_name.is_empty() {
        let trimmed = body.trim();
        if trimmed.starts_with('{') && trimmed.ends_with('}') {
            if let Ok(Value::Object(_)) = serde_json::from_str::<Value>(trimmed) {
                let id = next_unique_call_id();
                *next_id += 1;
                calls.push(ToolCall {
                    id,
                    name: fallback_name.to_string(),
                    arguments: trimmed.to_string(),
                });
            }
        }
    }

    calls
}

/// Incremental parser splitting generated Muse Glimmer 1.5 tokens into:
/// - `reasoning` (`to=self`)
/// - `content` (`to=user` / `to=commentary`)
/// - `tool_calls` (`to=<tool_name>` with `<atem:function_calls>`)
#[derive(Debug, Default)]
pub struct StreamSegmentParser {
    in_header: bool,
    header_buf: String,
    current_recipient: String,
    tool_buf: String,
    tool_schemas: ToolParamSchemas,
    next_call_id: usize,
    #[allow(dead_code)]
    started_in_user: bool,
}

#[derive(Debug, Default)]
pub struct ParsedDelta {
    pub reasoning: String,
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
}

impl StreamSegmentParser {
    pub fn new(force_user_recipient: bool) -> Self {
        Self::with_tool_schemas(force_user_recipient, ToolParamSchemas::new())
    }

    pub fn with_tool_schemas(force_user_recipient: bool, tool_schemas: ToolParamSchemas) -> Self {
        Self {
            in_header: !force_user_recipient,
            header_buf: String::new(),
            current_recipient: if force_user_recipient {
                "user".into()
            } else {
                String::new()
            },
            tool_buf: String::new(),
            tool_schemas,
            next_call_id: 1,
            started_in_user: force_user_recipient,
        }
    }

    fn is_tool_recipient(recipient: &str) -> bool {
        !recipient.is_empty()
            && recipient != "self"
            && recipient != "user"
            && recipient != "commentary"
    }

    fn flush_tool_buf(&mut self, delta: &mut ParsedDelta) {
        if self.tool_buf.is_empty() {
            return;
        }
        let body = std::mem::take(&mut self.tool_buf);
        let calls = parse_atem_calls(
            &body,
            &self.current_recipient,
            &self.tool_schemas,
            &mut self.next_call_id,
        );
        if !calls.is_empty() {
            delta.tool_calls.extend(calls);
        } else if !body.trim().is_empty() {
            // Unparseable non-tool text fallback -> surface to content so nothing is silently lost.
            delta.content.push_str(&body);
        }
    }

    pub fn push(&mut self, token_id: u32, piece: &str) -> ParsedDelta {
        let mut delta = ParsedDelta::default();
        if token_id == TOK_EOT || token_id == TOK_EOS {
            self.flush_tool_buf(&mut delta);
            return delta;
        }
        if token_id == TOK_START {
            self.flush_tool_buf(&mut delta);
            self.in_header = true;
            self.header_buf.clear();
            self.current_recipient.clear();
            return delta;
        }
        if token_id == TOK_EOM {
            self.flush_tool_buf(&mut delta);
            self.in_header = true;
            self.header_buf.clear();
            self.current_recipient.clear();
            return delta;
        }
        if token_id == TOK_MESSAGE {
            self.in_header = false;
            // Parse recipient from header_buf: e.g. " to=self", "assistant to=bash", " to=user"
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
        } else if Self::is_tool_recipient(&self.current_recipient) {
            self.tool_buf.push_str(piece);
        } else {
            delta.content.push_str(piece);
        }
        delta
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_render_tools_and_atem_roundtrip() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "read",
                "description": "Read a file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "limit": {"type": "integer"}
                    },
                    "required": ["path"]
                }
            }
        })];
        let msgs = vec![
            ChatMessage {
                role: "user".into(),
                content: "Read Cargo.toml".into(),
                ..Default::default()
            },
            ChatMessage {
                role: "assistant".into(),
                content: String::new(),
                reasoning_content: Some("Let's inspect Cargo.toml.".into()),
                tool_calls: vec![ToolCall {
                    id: "call_1".into(),
                    name: "read".into(),
                    arguments: "{\"path\":\"Cargo.toml\",\"limit\":20}".into(),
                }],
                ..Default::default()
            },
            ChatMessage {
                role: "tool".into(),
                content: "[workspace]\nmembers = []".into(),
                tool_call_id: Some("call_1".into()),
                ..Default::default()
            },
        ];

        let prompt = render_chat_prompt_with_tools(&msgs, Some(&tools), ReasoningEffort::Low, false);
        assert!(prompt.contains("<atem:function_calls>"));
        assert!(prompt.contains("\"additionalProperties\":false"));
        assert!(prompt.contains("[func_name] (e.g., read)"));
        assert!(prompt.contains("<|start|>assistant to=read<|message|><atem:function_calls>"));
        assert!(prompt.contains("<atem:parameter name=\"path\">Cargo.toml</atem:parameter>"));
        assert!(prompt.contains("<atem:parameter name=\"limit\">20</atem:parameter>"));
        assert!(prompt.contains("<|start|>tool read<|message|><tool_output name=\"read\">"));
        assert!(prompt.ends_with("<|start|>assistant"));
    }

    #[test]
    fn test_stream_parser_parallel_tool_calls_and_coercion() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "bash",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string"},
                        "timeout": {"type": "integer"},
                        "quiet": {"type": "boolean"}
                    }
                }
            }
        })];
        let schemas = extract_tool_param_schemas(Some(&tools));
        let mut p = StreamSegmentParser::with_tool_schemas(false, schemas);

        // Segment 1: reasoning
        p.push(1, " to=self");
        p.push(TOK_MESSAGE, "");
        let d1 = p.push(2, "Need to run ls.");
        assert_eq!(d1.reasoning, "Need to run ls.");
        p.push(TOK_EOM, "");

        // Segment 2: first tool call
        p.push(TOK_START, "");
        p.push(3, "assistant to=bash");
        p.push(TOK_MESSAGE, "");
        p.push(4, "<atem:function_calls>\n<atem:invoke name=\"bash\">\n");
        p.push(5, "<atem:parameter name=\"command\">  ls -la\n</atem:parameter>\n");
        p.push(6, "<atem:parameter name=\"timeout\">30</atem:parameter>\n");
        p.push(7, "<atem:parameter name=\"quiet\">true</atem:parameter>\n");
        p.push(8, "</atem:invoke>\n</atem:function_calls>");
        let d2 = p.push(TOK_EOM, "");
        assert_eq!(d2.tool_calls.len(), 1);
        assert_eq!(d2.tool_calls[0].name, "bash");
        let parsed: Value = serde_json::from_str(&d2.tool_calls[0].arguments).unwrap();
        assert_eq!(parsed["command"], json!("  ls -la\n")); // whitespace preserved!
        assert_eq!(parsed["timeout"], json!(30));
        assert_eq!(parsed["quiet"], json!(true));

        // Segment 3: second parallel tool call ending on TOK_EOT
        p.push(TOK_START, "");
        p.push(9, "assistant to=bash");
        p.push(TOK_MESSAGE, "");
        p.push(
            10,
            "<atem:function_calls>\n<atem:invoke name=\"bash\">\n<atem:parameter name=\"command\">pwd</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
        );
        let d3 = p.push(TOK_EOT, "");
        assert_eq!(d3.tool_calls.len(), 1);
        assert_eq!(d3.tool_calls[0].arguments, "{\"command\":\"pwd\"}");
    }
}
