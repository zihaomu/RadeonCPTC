// SPDX-License-Identifier: Apache-2.0
use crate::{
    native::{Config, Result},
    scheduler::{submit, Client},
};
use axum::{
    extract::{DefaultBodyLimit, State},
    http::StatusCode,
    response::{sse::Event, IntoResponse, Response, Sse},
    routing::{get, post},
    Json, Router,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    convert::Infallible,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::{SystemTime, UNIX_EPOCH},
};
use tokenizers::Tokenizer;
use tokio::sync::{mpsc, Semaphore};
use tokio_stream::wrappers::ReceiverStream;

const MODEL: &str = "Qwen4-35B-A3B";
static REQUEST: AtomicU64 = AtomicU64::new(0);
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Message {
    role: String,
    content: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Chat {
    model: String,
    messages: Vec<Message>,
    max_tokens: Option<u32>,
    temperature: Option<f32>,
    #[serde(default)]
    stream: bool,
}
struct App {
    sessions: Option<crate::sessions::Sessions>,
    client: Client,
    cfg: Config,
    tok: Tokenizer,
    data: Tokenizer,
    limit: u32,
    permits: Arc<Semaphore>,
}
impl App {
    fn encode(&self, messages: Vec<Message>) -> Result<Vec<u32>> {
        if messages.is_empty() || messages.len() > 1024 || messages.last().unwrap().role != "user" {
            return Err("expected a final user message".into());
        }
        let mut ids = vec![];
        let mut expect = "user";
        for (i, m) in messages.iter().enumerate() {
            if i == 0 && m.role == "system" {
            } else if m.role == expect {
                expect = if expect == "user" {
                    "assistant"
                } else {
                    "user"
                };
            } else {
                return Err("expected optional system then alternating user and assistant".into());
            }
            for (tokenizer, s) in [
                (&self.tok, format!("<|im_start|>{}\n", m.role)),
                (&self.data, m.content.clone()),
                (&self.tok, "<|im_end|>\n".to_string()),
            ] {
                ids.extend(
                    tokenizer
                        .encode(s, false)
                        .map_err(|e| e.to_string())?
                        .get_ids(),
                );
            }
            if ids.len() > self.cfg.context as usize {
                return Err("context exceeded".into());
            }
        }
        ids.extend(
            self.tok
                .encode("<|im_start|>assistant\n<think></think>", false)
                .map_err(|e| e.to_string())?
                .get_ids(),
        );
        Ok(ids)
    }
}
fn error(status: StatusCode, msg: &str) -> Response {
    (
        status,
        Json(json!({"error":{"message":msg,"code":status.as_u16()}})),
    )
        .into_response()
}
async fn models() -> Json<Value> {
    Json(
        json!({"object":"list","data":[{"id":MODEL,"object":"model","owned_by":"RadeonCPTC","created":0}]}),
    )
}
async fn chat(State(state): State<Arc<App>>, Json(input): Json<Chat>) -> Response {
    if input.model != MODEL || input.temperature.unwrap_or(0.) != 0. {
        return error(
            StatusCode::BAD_REQUEST,
            "expected Qwen4-35B-A3B and greedy decoding",
        );
    }
    let Ok(permit) = state.permits.clone().try_acquire_owned() else {
        return error(StatusCode::TOO_MANY_REQUESTS, "queue full");
    };
    let tok = state.clone();
    let ids = match tokio::task::spawn_blocking(move || tok.encode(input.messages)).await {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => return error(StatusCode::BAD_REQUEST, &e),
        Err(_) => return error(StatusCode::INTERNAL_SERVER_ERROR, "tokenizer failed"),
    };
    let n = ids.len();
    let limit = input.max_tokens.unwrap_or(state.limit);
    if limit == 0 || n as u64 + u64::from(limit) - 1 > u64::from(state.cfg.context) {
        return error(
            StatusCode::BAD_REQUEST,
            "invalid generation limit or context exceeded",
        );
    }
    let mut rx = match submit(&state.client, state.cfg, ids, limit) {
        Ok(r) => r,
        Err(e) => return error(StatusCode::SERVICE_UNAVAILABLE, &e),
    };
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let id = format!(
        "chatcmpl-{created}-{}",
        REQUEST.fetch_add(1, Ordering::Relaxed)
    );
    if !input.stream {
        let mut out = vec![];
        while let Some(event) = rx.recv().await {
            out.extend_from_slice(&event.ids[..event.count as usize]);
            if event.done != 0 {
                let Ok(text) = state.tok.decode(&out, true) else {
                    return error(StatusCode::INTERNAL_SERVER_ERROR, "decode failed");
                };
                return Json(json!({"id":id,"model":MODEL,"object":"chat.completion","created":created,
                    "choices":[{"index":0,"message":{"role":"assistant","content":text},
                    "finish_reason":if event.eos!=0{"stop"}else{"length"}}],
                    "usage":{"prompt_tokens":n,"completion_tokens":out.len(),"total_tokens":n+out.len()}})).into_response();
            }
        }
        return error(StatusCode::SERVICE_UNAVAILABLE, "engine stopped");
    }
    let (tx, events) = mpsc::channel::<std::result::Result<Event, Infallible>>(8);
    tokio::spawn(async move {
        let _permit = permit;
        let chunk = |delta: Value, stop: Option<&str>| {
            Ok(Event::default().data(
                json!({
            "id":id,"created":created,"object":"chat.completion.chunk","model":MODEL,
            "choices":[{"index":0,"delta":delta,"finish_reason":stop}]})
                .to_string(),
            ))
        };
        if tx
            .send(chunk(json!({"role":"assistant"}), None))
            .await
            .is_err()
        {
            return;
        }
        let mut decoder = state.tok.decode_stream(true);
        let mut ids = vec![];
        let mut visible = String::new();
        loop {
            let next = tokio::select! {_ = tx.closed()=>return, item=rx.recv()=>item};
            let Some(o) = next else {
                let _ = tx
                    .send(Ok(
                        Event::default().data(r#"{"error":{"message":"engine stopped"}}"#)
                    ))
                    .await;
                return;
            };
            for &token in &o.ids[..o.count as usize] {
                ids.push(token);
                match decoder.step(token) {
                    Ok(Some(s)) => {
                        visible.push_str(&s);
                        if tx.send(chunk(json!({"content":s}), None)).await.is_err() {
                            return;
                        }
                    }
                    Ok(None) => {}
                    Err(_) => return,
                }
            }
            if o.done != 0 {
                // A length stop may cut a multi-token UTF-8 sequence.
                if let Ok(full) = state.tok.decode(&ids, true) {
                    if let Some(tail) = full.strip_prefix(&visible).filter(|s| !s.is_empty()) {
                        let _ = tx.send(chunk(json!({"content":tail}), None)).await;
                    }
                }
                let _ = tx
                    .send(chunk(
                        json!({}),
                        Some(if o.eos != 0 { "stop" } else { "length" }),
                    ))
                    .await;
                let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
                return;
            }
        }
    });
    Sse::new(ReceiverStream::new(events)).into_response()
}

async fn session(
    State(app): State<Arc<App>>,
    Json(cmd): Json<crate::sessions::Command>,
) -> Response {
    let Some(store) = app.sessions.as_ref() else {
        return StatusCode::NOT_FOUND.into_response();
    };
    match store.execute(app.client.clone(), app.cfg, cmd).await {
        Ok(v) => Json(v).into_response(),
        Err(e) => error(StatusCode::BAD_REQUEST, &e),
    }
}
pub async fn run(
    client: Client,
    cfg: Config,
    limit: u32,
    addr: String,
    path: String,
    sessions: Option<crate::sessions::Sessions>,
) -> Result<()> {
    let tok = Tokenizer::from_file(path).map_err(|e| e.to_string())?;
    for (s, id) in [
        ("<|im_start|>", 248045),
        ("<|im_end|>", 248046),
        ("<think>", 248068),
        ("</think>", 248069),
    ] {
        if tok.token_to_id(s) != Some(id) {
            return Err("invalid Qwen4 tokenizer".into());
        }
    }
    let mut data = tok.clone();
    data.set_encode_special_tokens(true);
    let health = client.clone();
    let permits = Arc::new(Semaphore::new(client.max_capacity() + cfg.slots as usize));
    let app = Router::new()
        .route("/v1/models", get(models))
        .route("/rcptc/session", post(session))
        .route("/v1/chat/completions", post(chat))
        .layer(DefaultBodyLimit::max(4 * 1024 * 1024))
        .with_state(Arc::new(App {
            sessions,
            client,
            cfg,
            limit,
            tok,
            data,
            permits,
        }));
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .map_err(|e| e.to_string())?;
    eprintln!("Listening on {addr}");
    let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        .map_err(|e| e.to_string())?;
    axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            tokio::select! {_=term.recv()=>{},_=tokio::signal::ctrl_c()=>{},_=health.closed()=>{}}
        })
        .await
        .map_err(|e| e.to_string())
}
