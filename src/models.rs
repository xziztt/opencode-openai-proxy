use serde::{Deserialize, Serialize};
use serde_json::Value;

/// OpenAI Chat Completions request body.
#[derive(Debug, Deserialize)]
#[allow(dead_code)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub max_tokens: Option<u64>,
    #[serde(default)]
    pub user: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: MessageContent,
    #[serde(default)]
    pub name: Option<String>,
}

/// OpenAI allows `content` to be either a plain string, an array of content parts, or null.
#[derive(Debug, Deserialize, Default)]
#[serde(untagged)]
pub enum MessageContent {
    #[default]
    Null,
    Text(String),
    Parts(Vec<ContentPart>),
}

#[derive(Debug, Deserialize)]
pub struct ContentPart {
    #[serde(rename = "type")]
    pub part_type: String,
    #[serde(default)]
    pub text: Option<String>,
}

impl MessageContent {
    pub fn as_text(&self) -> String {
        match self {
            MessageContent::Null => String::new(),
            MessageContent::Text(s) => s.clone(),
            MessageContent::Parts(parts) => parts
                .iter()
                .filter_map(|p| {
                    if p.part_type == "text" || p.part_type == "input_text" {
                        p.text.as_deref()
                    } else {
                        None
                    }
                })
                .collect::<Vec<_>>()
                .join("\n"),
        }
    }
}

/// Non-streaming Chat Completions response.
#[derive(Debug, Serialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: &'static str,
    pub created: i64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    pub usage: Usage,
}

#[derive(Debug, Serialize)]
pub struct ChatChoice {
    pub index: u32,
    pub message: AssistantMessage,
    pub finish_reason: String,
}

#[derive(Debug, Serialize)]
pub struct AssistantMessage {
    pub role: &'static str,
    pub content: String,
}

#[derive(Debug, Serialize, Default, Clone)]
pub struct Usage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub total_tokens: u64,
}

/// Streaming Chat Completions SSE chunk.
#[derive(Debug, Serialize)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: &'static str,
    pub created: i64,
    pub model: String,
    pub choices: Vec<ChunkChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

#[derive(Debug, Serialize)]
pub struct ChunkChoice {
    pub index: u32,
    pub delta: ChunkDelta,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct ChunkDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
}

/// OpenAI Models list response.
#[derive(Debug, Serialize)]
pub struct ModelsResponse {
    pub object: &'static str,
    pub data: Vec<ModelObject>,
}

#[derive(Debug, Serialize, Clone)]
pub struct ModelObject {
    pub id: String,
    pub object: &'static str,
    pub created: i64,
    pub owned_by: String,
}

/// OpenAI-style error envelope.
#[derive(Debug, Serialize)]
pub struct ErrorResponse {
    pub error: ErrorBody,
}

#[derive(Debug, Serialize)]
pub struct ErrorBody {
    pub message: String,
    #[serde(rename = "type")]
    pub error_type: &'static str,
    pub param: Option<String>,
    pub code: Option<&'static str>,
}

/// Event emitted by `opencode run --format json`.
#[derive(Debug, Deserialize)]
pub struct OpenCodeEvent {
    #[serde(rename = "type")]
    pub event_type: String,
    #[serde(default)]
    pub part: Option<Value>,
}

/// OpenAI Responses API request body (`POST /v1/responses`).
#[derive(Debug, Deserialize)]
#[allow(dead_code)]
pub struct ResponsesRequest {
    pub model: String,
    #[serde(default)]
    pub input: ResponsesInput,
    #[serde(default)]
    pub instructions: Option<String>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub max_output_tokens: Option<u64>,
    #[serde(default)]
    pub user: Option<String>,
}

/// `input` in `/v1/responses` can be a plain string, an array of input items, or omitted/null.
#[derive(Debug, Deserialize, Default)]
#[serde(untagged)]
pub enum ResponsesInput {
    #[default]
    Null,
    Text(String),
    Items(Vec<Value>),
}

impl ResponsesRequest {
    /// Convert a Responses API request into `ChatMessage`s for `OpenCodeRunner`.
    pub fn to_chat_messages(&self) -> Vec<ChatMessage> {
        let mut messages = Vec::new();

        if let Some(instructions) = &self.instructions {
            if !instructions.trim().is_empty() {
                messages.push(ChatMessage {
                    role: "system".to_string(),
                    content: MessageContent::Text(instructions.clone()),
                    name: None,
                });
            }
        }

        match &self.input {
            ResponsesInput::Null => {}
            ResponsesInput::Text(text) => {
                if !text.is_empty() {
                    messages.push(ChatMessage {
                        role: "user".to_string(),
                        content: MessageContent::Text(text.clone()),
                        name: None,
                    });
                }
            }
            ResponsesInput::Items(items) => {
                for item in items {
                    if let Some(s) = item.as_str() {
                        if !s.is_empty() {
                            messages.push(ChatMessage {
                                role: "user".to_string(),
                                content: MessageContent::Text(s.to_string()),
                                name: None,
                            });
                        }
                        continue;
                    }
                    let Some(obj) = item.as_object() else {
                        continue;
                    };

                    let item_type = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
                    match item_type {
                        "function_call_output" => {
                            let output = obj
                                .get("output")
                                .and_then(|v| v.as_str())
                                .unwrap_or("");
                            if !output.is_empty() {
                                messages.push(ChatMessage {
                                    role: "tool".to_string(),
                                    content: MessageContent::Text(output.to_string()),
                                    name: None,
                                });
                            }
                        }
                        "function_call" => {
                            let name = obj.get("name").and_then(|v| v.as_str()).unwrap_or("tool");
                            let args = obj
                                .get("arguments")
                                .and_then(|v| v.as_str())
                                .unwrap_or("{}");
                            messages.push(ChatMessage {
                                role: "assistant".to_string(),
                                content: MessageContent::Text(format!("Tool call {name}({args})")),
                                name: None,
                            });
                        }
                        _ => {
                            let role = obj
                                .get("role")
                                .and_then(|v| v.as_str())
                                .unwrap_or("user")
                                .to_string();
                            let text = extract_responses_content(obj.get("content"));
                            if !text.is_empty() {
                                messages.push(ChatMessage {
                                    role,
                                    content: MessageContent::Text(text),
                                    name: None,
                                });
                            }
                        }
                    }
                }
            }
        }

        messages
    }
}

fn extract_responses_content(content: Option<&Value>) -> String {
    let Some(val) = content else {
        return String::new();
    };
    if let Some(s) = val.as_str() {
        return s.to_string();
    }
    if let Some(arr) = val.as_array() {
        return arr
            .iter()
            .filter_map(|part| {
                let obj = part.as_object()?;
                let ptype = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
                if matches!(ptype, "text" | "input_text" | "output_text" | "") {
                    obj.get("text").and_then(|v| v.as_str())
                } else {
                    None
                }
            })
            .collect::<Vec<_>>()
            .join("\n");
    }
    String::new()
}

/// Non-streaming Responses API response body.
#[derive(Debug, Serialize)]
pub struct ResponsesObject {
    pub id: String,
    pub object: &'static str,
    pub created_at: i64,
    pub status: &'static str,
    pub model: String,
    pub output: Vec<ResponsesOutputItem>,
    pub usage: ResponsesUsage,
    pub incomplete_details: Option<Value>,
}

#[derive(Debug, Serialize, Clone)]
pub struct ResponsesOutputItem {
    pub id: String,
    #[serde(rename = "type")]
    pub item_type: &'static str,
    pub status: &'static str,
    pub role: &'static str,
    pub content: Vec<ResponsesOutputContent>,
}

#[derive(Debug, Serialize, Clone)]
pub struct ResponsesOutputContent {
    #[serde(rename = "type")]
    pub content_type: &'static str,
    pub text: String,
    pub annotations: Vec<Value>,
}

#[derive(Debug, Serialize, Default, Clone)]
pub struct ResponsesUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub total_tokens: u64,
}

impl From<Usage> for ResponsesUsage {
    fn from(u: Usage) -> Self {
        Self {
            input_tokens: u.prompt_tokens,
            output_tokens: u.completion_tokens,
            total_tokens: u.total_tokens,
        }
    }
}
