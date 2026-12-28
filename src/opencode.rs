use std::path::PathBuf;
use std::process::Stdio;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;
use tokio::sync::mpsc;
use tracing::{debug, warn};

use crate::models::{ChatMessage, OpenCodeEvent, Usage};

#[derive(Clone)]
pub struct OpenCodeRunner {
    pub bin: String,
    pub workdir: Option<PathBuf>,
    pub default_agent: Option<String>,
    pub auto_approve: bool,
    pub server_url: Option<String>,
}

#[derive(Debug)]
pub enum StreamItem {
    Text(String),
    Finish { reason: String, usage: Usage },
    Error(String),
}

#[derive(Debug)]
pub struct RunResult {
    pub content: String,
    pub finish_reason: String,
    pub usage: Usage,
}

impl OpenCodeRunner {
    /// Convert OpenAI messages into a single prompt string for `opencode run`.
    pub fn format_messages(messages: &[ChatMessage]) -> String {
        if messages.len() == 1 && messages[0].role == "user" {
            return messages[0].content.as_text();
        }

        let mut sections = Vec::with_capacity(messages.len());
        for msg in messages {
            let text = msg.content.as_text();
            if text.is_empty() {
                continue;
            }
            let role = match msg.role.as_str() {
                "system" | "developer" => "System",
                "assistant" => "Assistant",
                "tool" => "Tool",
                _ => "User",
            };
            if let Some(name) = &msg.name {
                sections.push(format!("[{role} ({name})]\n{text}"));
            } else {
                sections.push(format!("[{role}]\n{text}"));
            }
        }
        sections.join("\n\n")
    }

    fn build_run_command(&self, model: &str, prompt: &str) -> Command {
        let mut cmd = Command::new(&self.bin);
        cmd.arg("run")
            .arg("--format")
            .arg("json")
            .arg("--archived");

        if self.auto_approve {
            cmd.arg("--auto");
        }

        if let Some(server) = &self.server_url {
            cmd.arg("--server").arg(server);
        }

        if let Some(agent) = &self.default_agent {
            cmd.arg("--agent").arg(agent);
        }

        let trimmed_model = model.trim();
        if !trimmed_model.is_empty()
            && !trimmed_model.eq_ignore_ascii_case("default")
            && !trimmed_model.eq_ignore_ascii_case("opencode")
        {
            cmd.arg("--model").arg(trimmed_model);
        }

        if let Some(dir) = &self.workdir {
            cmd.current_dir(dir);
        }

        // OpenCode's CLI parser does not accept `--` before the message, so
        // guard against prompts starting with `-` by prefixing a space.
        if prompt.starts_with('-') {
            cmd.arg(format!(" {prompt}"));
        } else {
            cmd.arg(prompt);
        }
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        cmd
    }

    /// List available models via `opencode models`.
    pub async fn list_models(&self) -> Result<Vec<String>, String> {
        let mut cmd = Command::new(&self.bin);
        cmd.arg("models");
        if let Some(server) = &self.server_url {
            cmd.arg("--server").arg(server);
        }
        let output = cmd
            .output()
            .await
            .map_err(|e| format!("Failed to spawn '{}': {e}", self.bin))?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(format!("opencode models failed: {}", stderr.trim()));
        }

        let stdout = String::from_utf8_lossy(&output.stdout);
        let models: Vec<String> = stdout
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty() && !line.starts_with("INFO") && !line.starts_with("WARN"))
            .map(String::from)
            .collect();

        Ok(models)
    }

    /// Run OpenCode and collect the full response (non-streaming).
    pub async fn run_complete(&self, model: &str, messages: &[ChatMessage]) -> Result<RunResult, String> {
        let mut rx = self.run_stream(model, messages).await?;
        let mut content = String::new();
        let mut finish_reason = "stop".to_string();
        let mut usage = Usage::default();

        while let Some(item) = rx.recv().await {
            match item {
                StreamItem::Text(t) => content.push_str(&t),
                StreamItem::Finish { reason, usage: u } => {
                    finish_reason = reason;
                    usage = u;
                }
                StreamItem::Error(e) => return Err(e),
            }
        }

        Ok(RunResult {
            content,
            finish_reason,
            usage,
        })
    }

    /// Run OpenCode and stream parsed events over an mpsc channel.
    pub async fn run_stream(
        &self,
        model: &str,
        messages: &[ChatMessage],
    ) -> Result<mpsc::Receiver<StreamItem>, String> {
        let prompt = Self::format_messages(messages);
        let mut cmd = self.build_run_command(model, &prompt);
        debug!(model = %model, "Spawning opencode run");

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("Failed to spawn '{}': {e}", self.bin))?;

        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "Failed to capture opencode stdout".to_string())?;
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| "Failed to capture opencode stderr".to_string())?;

        let (tx, rx) = mpsc::channel::<StreamItem>(64);

        tokio::spawn(async move {
            let stderr_handle = tokio::spawn(async move {
                let mut reader = BufReader::new(stderr).lines();
                let mut buf = String::new();
                while let Ok(Some(line)) = reader.next_line().await {
                    if !buf.is_empty() {
                        buf.push('\n');
                    }
                    buf.push_str(&line);
                }
                buf
            });

            let mut reader = BufReader::new(stdout).lines();
            let mut total_usage = Usage::default();
            let mut last_reason = "stop".to_string();
            let mut saw_finish = false;

            while let Ok(Some(line)) = reader.next_line().await {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let Ok(event) = serde_json::from_str::<OpenCodeEvent>(trimmed) else {
                    debug!(line = %trimmed, "Ignoring non-JSON line from opencode");
                    continue;
                };

                match event.event_type.as_str() {
                    "text" => {
                        if let Some(text) = event
                            .part
                            .as_ref()
                            .and_then(|p| p.get("text"))
                            .and_then(|t| t.as_str())
                        {
                            if !text.is_empty() && tx.send(StreamItem::Text(text.to_string())).await.is_err() {
                                let _ = child.kill().await;
                                return;
                            }
                        }
                    }
                    "step_finish" => {
                        if let Some(part) = event.part.as_ref() {
                            if let Some(reason) = part.get("reason").and_then(|r| r.as_str()) {
                                last_reason = map_finish_reason(reason).to_string();
                            }
                            if let Some(tokens) = part.get("tokens") {
                                let input = tokens.get("input").and_then(|v| v.as_u64()).unwrap_or(0);
                                let output = tokens.get("output").and_then(|v| v.as_u64()).unwrap_or(0);
                                let reasoning = tokens.get("reasoning").and_then(|v| v.as_u64()).unwrap_or(0);
                                total_usage.prompt_tokens += input;
                                total_usage.completion_tokens += output + reasoning;
                                total_usage.total_tokens =
                                    total_usage.prompt_tokens + total_usage.completion_tokens;
                            }
                            saw_finish = true;
                        }
                    }
                    "error" => {
                        let msg = event
                            .part
                            .as_ref()
                            .and_then(|p| p.get("error").or_else(|| p.get("message")))
                            .map(|v| v.to_string())
                            .unwrap_or_else(|| "Unknown OpenCode error".to_string());
                        let _ = tx.send(StreamItem::Error(msg)).await;
                        return;
                    }
                    _ => {}
                }
            }

            let status = child.wait().await;
            let stderr_text = stderr_handle.await.unwrap_or_default();

            match status {
                Ok(s) if s.success() => {
                    let _ = tx
                        .send(StreamItem::Finish {
                            reason: last_reason,
                            usage: total_usage,
                        })
                        .await;
                }
                Ok(s) => {
                    warn!(code = ?s.code(), stderr = %stderr_text, "opencode exited with non-zero status");
                    if saw_finish {
                        let _ = tx
                            .send(StreamItem::Finish {
                                reason: last_reason,
                                usage: total_usage,
                            })
                            .await;
                    } else {
                        let msg = if stderr_text.trim().is_empty() {
                            format!("opencode exited with status {s}")
                        } else {
                            format!("opencode exited with status {s}: {}", stderr_text.trim())
                        };
                        let _ = tx.send(StreamItem::Error(msg)).await;
                    }
                }
                Err(e) => {
                    let _ = tx
                        .send(StreamItem::Error(format!("Failed waiting for opencode: {e}")))
                        .await;
                }
            }
        });

        Ok(rx)
    }
}

fn map_finish_reason(reason: &str) -> &'static str {
    match reason {
        "length" | "max_tokens" => "length",
        "tool-calls" | "tool_calls" => "tool_calls",
        "content-filter" | "content_filter" => "content_filter",
        _ => "stop",
    }
}
