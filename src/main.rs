mod models;
mod opencode;

use std::convert::Infallible;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use clap::Parser;
use futures_util::stream::Stream;
use tokio::sync::RwLock;
use tower_http::cors::{Any, CorsLayer};
use tower_http::trace::TraceLayer;
use tracing::{error, info};
use uuid::Uuid;

use crate::models::{
    AssistantMessage, ChatChoice, ChatCompletionChunk, ChatCompletionRequest,
    ChatCompletionResponse, ChunkChoice, ChunkDelta, ErrorBody, ErrorResponse, ModelObject,
    ModelsResponse,
};
use crate::opencode::{OpenCodeRunner, StreamItem};

#[derive(Parser, Debug)]
#[command(
    name = "opencode-openai-proxy",
    about = "OpenAI-compatible HTTP API wrapper around the OpenCode CLI"
)]
struct Config {
    /// Host address to bind to (use 0.0.0.0 if n8n runs in Docker)
    #[arg(long, env = "HOST", default_value = "127.0.0.1")]
    host: String,

    /// Port to listen on
    #[arg(short, long, env = "PORT", default_value_t = 8080)]
    port: u16,

    /// Optional Bearer API key required in Authorization header
    #[arg(long, env = "OPENCODE_PROXY_API_KEY")]
    api_key: Option<String>,

    /// Path to the opencode binary
    #[arg(long, env = "OPENCODE_BIN", default_value = "opencode")]
    opencode_bin: String,

    /// Optional working directory for opencode run
    #[arg(long, env = "OPENCODE_WORKDIR")]
    workdir: Option<PathBuf>,

    /// Optional default OpenCode agent
    #[arg(long, env = "OPENCODE_AGENT")]
    agent: Option<String>,

    /// Optional OpenCode server URL to connect to (--server)
    #[arg(long, env = "OPENCODE_SERVER")]
    server: Option<String>,

    /// Pass --auto to opencode run (auto-approve permissions)
    #[arg(long, env = "OPENCODE_AUTO_APPROVE", default_value_t = true)]
    auto_approve: bool,
}

struct CachedModels {
    fetched_at: Instant,
    models: Vec<ModelObject>,
}

struct AppState {
    runner: OpenCodeRunner,
    api_key: Option<String>,
    models_cache: RwLock<Option<CachedModels>>,
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "opencode_openai_proxy=info,tower_http=info".into()),
        )
        .init();

    let cfg = Config::parse();
    let addr: SocketAddr = format!("{}:{}", cfg.host, cfg.port)
        .parse()
        .expect("Invalid host:port");

    let state = Arc::new(AppState {
        runner: OpenCodeRunner {
            bin: cfg.opencode_bin,
            workdir: cfg.workdir,
            default_agent: cfg.agent,
            auto_approve: cfg.auto_approve,
            server_url: cfg.server,
        },
        api_key: cfg.api_key,
        models_cache: RwLock::new(None),
    });

    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods(Any)
        .allow_headers(Any);

    let app = Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/models", get(list_models))
        .route("/v1/models/{*id}", get(get_model))
        .route("/models/{*id}", get(get_model))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/chat/completions", post(chat_completions))
        .layer(cors)
        .layer(TraceLayer::new_for_http())
        .with_state(state);

    info!("opencode-openai-proxy listening on http://{addr}");
    info!("OpenAI Base URL for n8n: http://{addr}/v1");

    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .expect("Failed to bind address");
    axum::serve(listener, app).await.expect("Server error");
}

fn unix_timestamp() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn check_auth(state: &AppState, headers: &HeaderMap) -> Result<(), Response> {
    let Some(expected) = &state.api_key else {
        return Ok(());
    };
    let provided = headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.strip_prefix("Bearer "))
        .unwrap_or("");

    if provided == expected {
        Ok(())
    } else {
        Err(openai_error(
            StatusCode::UNAUTHORIZED,
            "Invalid API key",
            "authentication_error",
            Some("invalid_api_key"),
        ))
    }
}

fn openai_error(
    status: StatusCode,
    message: impl Into<String>,
    error_type: &'static str,
    code: Option<&'static str>,
) -> Response {
    let body = ErrorResponse {
        error: ErrorBody {
            message: message.into(),
            error_type,
            param: None,
            code,
        },
    };
    (status, Json(body)).into_response()
}

async fn health() -> impl IntoResponse {
    Json(serde_json::json!({ "status": "ok" }))
}

async fn fetch_models_cached(state: &AppState) -> Result<Vec<ModelObject>, String> {
    {
        let guard = state.models_cache.read().await;
        if let Some(cached) = guard.as_ref() {
            if cached.fetched_at.elapsed() < Duration::from_secs(60) {
                return Ok(cached.models.clone());
            }
        }
    }

    let raw_models = state.runner.list_models().await?;
    let now = unix_timestamp();
    let mut models: Vec<ModelObject> = raw_models
        .into_iter()
        .map(|id| {
            let owned_by = id
                .split('/')
                .next()
                .unwrap_or("opencode")
                .to_string();
            ModelObject {
                id,
                object: "model",
                created: now,
                owned_by,
            }
        })
        .collect();

    if models.is_empty() {
        models.push(ModelObject {
            id: "default".to_string(),
            object: "model",
            created: now,
            owned_by: "opencode".to_string(),
        });
    }

    let mut guard = state.models_cache.write().await;
    *guard = Some(CachedModels {
        fetched_at: Instant::now(),
        models: models.clone(),
    });
    Ok(models)
}

async fn list_models(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if let Err(resp) = check_auth(&state, &headers) {
        return resp;
    }

    match fetch_models_cached(&state).await {
        Ok(data) => Json(ModelsResponse {
            object: "list",
            data,
        })
        .into_response(),
        Err(e) => {
            error!(error = %e, "Failed to list opencode models");
            openai_error(StatusCode::INTERNAL_SERVER_ERROR, e, "server_error", None)
        }
    }
}

async fn get_model(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = check_auth(&state, &headers) {
        return resp;
    }

    let owned_by = id.split('/').next().unwrap_or("opencode").to_string();
    Json(ModelObject {
        id,
        object: "model",
        created: unix_timestamp(),
        owned_by,
    })
    .into_response()
}

async fn chat_completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    if let Err(resp) = check_auth(&state, &headers) {
        return resp;
    }

    if req.messages.is_empty() {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "messages must not be empty",
            "invalid_request_error",
            None,
        );
    }

    let completion_id = format!("chatcmpl-{}", Uuid::new_v4().simple());
    let created = unix_timestamp();
    let model = req.model.clone();

    if req.stream {
        match state.runner.run_stream(&model, &req.messages).await {
            Ok(rx) => {
                let stream = build_sse_stream(rx, completion_id, created, model);
                Sse::new(stream)
                    .keep_alive(KeepAlive::default())
                    .into_response()
            }
            Err(e) => {
                error!(error = %e, "Failed to start opencode stream");
                openai_error(StatusCode::INTERNAL_SERVER_ERROR, e, "server_error", None)
            }
        }
    } else {
        match state.runner.run_complete(&model, &req.messages).await {
            Ok(result) => {
                let resp = ChatCompletionResponse {
                    id: completion_id,
                    object: "chat.completion",
                    created,
                    model,
                    choices: vec![ChatChoice {
                        index: 0,
                        message: AssistantMessage {
                            role: "assistant",
                            content: result.content,
                        },
                        finish_reason: result.finish_reason,
                    }],
                    usage: result.usage,
                };
                Json(resp).into_response()
            }
            Err(e) => {
                error!(error = %e, "opencode run failed");
                openai_error(StatusCode::INTERNAL_SERVER_ERROR, e, "server_error", None)
            }
        }
    }
}

fn build_sse_stream(
    rx: tokio::sync::mpsc::Receiver<StreamItem>,
    completion_id: String,
    created: i64,
    model: String,
) -> impl Stream<Item = Result<Event, Infallible>> {
    async_stream_from_rx(rx, completion_id, created, model)
}

fn async_stream_from_rx(
    mut rx: tokio::sync::mpsc::Receiver<StreamItem>,
    completion_id: String,
    created: i64,
    model: String,
) -> impl Stream<Item = Result<Event, Infallible>> {
    let (tx, out_rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(64);

    tokio::spawn(async move {
        let mut sent_role = false;

        while let Some(item) = rx.recv().await {
            match item {
                StreamItem::Text(text) => {
                    let role = if !sent_role {
                        sent_role = true;
                        Some("assistant")
                    } else {
                        None
                    };
                    let chunk = ChatCompletionChunk {
                        id: completion_id.clone(),
                        object: "chat.completion.chunk",
                        created,
                        model: model.clone(),
                        choices: vec![ChunkChoice {
                            index: 0,
                            delta: ChunkDelta {
                                role,
                                content: Some(text),
                            },
                            finish_reason: None,
                        }],
                        usage: None,
                    };
                    if let Ok(json) = serde_json::to_string(&chunk) {
                        if tx.send(Ok(Event::default().data(json))).await.is_err() {
                            return;
                        }
                    }
                }
                StreamItem::Finish { reason, usage } => {
                    let chunk = ChatCompletionChunk {
                        id: completion_id.clone(),
                        object: "chat.completion.chunk",
                        created,
                        model: model.clone(),
                        choices: vec![ChunkChoice {
                            index: 0,
                            delta: ChunkDelta {
                                role: None,
                                content: None,
                            },
                            finish_reason: Some(reason),
                        }],
                        usage: Some(usage),
                    };
                    if let Ok(json) = serde_json::to_string(&chunk) {
                        let _ = tx.send(Ok(Event::default().data(json))).await;
                    }
                    let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
                    return;
                }
                StreamItem::Error(err) => {
                    let payload = serde_json::json!({
                        "error": {
                            "message": err,
                            "type": "server_error"
                        }
                    });
                    let _ = tx.send(Ok(Event::default().data(payload.to_string()))).await;
                    let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
                    return;
                }
            }
        }

        let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
    });

    tokio_stream::wrappers::ReceiverStream::new(out_rx)
}
