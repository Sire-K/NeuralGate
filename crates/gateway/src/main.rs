use axum::{
    body::Body,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use neuralgate_dsl::{compile, eval, Decision, Program, Value};
use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;
use std::{collections::HashMap, env, sync::Arc, time::Instant};

#[derive(Clone)]
struct AppState {
    program: Arc<Program>,
    http_client: reqwest::Client,
    routes: HashMap<String, String>,
}

#[derive(Debug, Serialize, Deserialize)]
struct ChatMessage {
    role: String,
    content: String,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionRequest {
    model: Option<String>,
    messages: Vec<ChatMessage>,
    stream: Option<bool>,
    #[serde(flatten)]
    extra: HashMap<String, JsonValue>,
}

#[derive(Debug, Serialize)]
struct ErrorResponse {
    error: String,
    reason: Option<String>,
}

#[tokio::main]
async fn main() {
    let policy_src = env::var("NEURALGATE_POLICY").unwrap_or_else(|_| {
        r#"
            LET is_heavy = tokens > 1000 OR intent == "code"
            IF is_heavy THEN
                ROUTE "rtx5050-qwen3b"
            ELSE
                ROUTE "npu-fast"
            END
        "#
        .to_string()
    });

    let program = compile(&policy_src).expect("failed to compile DSL policy");

    let mut routes = HashMap::new();
    routes.insert(
        "rtx5050-qwen3b".to_string(),
        env::var("BACKEND_RTX5050_URL")
            .unwrap_or_else(|_| "http://127.0.0.1:8001/v1/chat/completions".to_string()),
    );
    routes.insert(
        "npu-fast".to_string(),
        env::var("BACKEND_NPU_URL")
            .unwrap_or_else(|_| "http://127.0.0.1:8002/v1/chat/completions".to_string()),
    );

    let state = AppState {
        program: Arc::new(program),
        http_client: reqwest::Client::new(),
        routes,
    };

    let app = Router::new()
        .route("/health", get(|| async { "ok" }))
        .route("/v1/chat/completions", post(chat_completions))
        .with_state(state);

    let bind_addr = env::var("GATEWAY_ADDR").unwrap_or_else(|_| "0.0.0.0:8080".to_string());
    let listener = tokio::net::TcpListener::bind(&bind_addr)
        .await
        .expect("failed to bind gateway listener");

    println!("NeuralGate gateway listening on http://{bind_addr}");
    axum::serve(listener, app)
        .await
        .expect("server error");
}

fn estimate_tokens(messages: &[ChatMessage]) -> i64 {
    let total_chars: usize = messages.iter().map(|m| m.content.len()).sum();
    ((total_chars / 4).max(1)) as i64
}

fn infer_intent_heuristic(messages: &[ChatMessage]) -> String {
    let last_user = messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .map(|m| m.content.to_lowercase())
        .unwrap_or_default();

    if last_user.contains("```")
        || last_user.contains("fn ")
        || last_user.contains("def ")
        || last_user.contains("stack trace")
        || last_user.contains("code review")
    {
        "code".to_string()
    } else {
        "chat".to_string()
    }
}

async fn chat_completions(
    State(state): State<AppState>,
    _headers: HeaderMap,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    let start = Instant::now();
    let tokens = estimate_tokens(&req.messages);
    let intent = infer_intent_heuristic(&req.messages);
    let is_stream = req.stream.unwrap_or(false);

    let mut inputs = HashMap::new();
    inputs.insert("tokens".to_string(), Value::Int(tokens));
    inputs.insert("intent".to_string(), Value::Str(intent.clone()));

    let decision = match eval(&state.program, inputs) {
        Ok(d) => d,
        Err(err) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorResponse {
                    error: format!("DSL evaluation error: {err}"),
                    reason: None,
                }),
            )
                .into_response();
        }
    };

    let target = match decision {
        Some(Decision::Deny { reason }) => {
            println!(
                "policy_eval_us={} decision=DENY reason={reason} tokens={tokens} intent={intent}",
                start.elapsed().as_micros()
            );
            return (
                StatusCode::BAD_REQUEST,
                Json(ErrorResponse {
                    error: "Request denied by routing policy".to_string(),
                    reason: Some(reason),
                }),
            )
                .into_response();
        }
        Some(Decision::Route { target }) => target,
        None => "npu-fast".to_string(),
    };

    let upstream_url = match state.routes.get(&target) {
        Some(url) => url.clone(),
        None => {
            return (
                StatusCode::BAD_GATEWAY,
                Json(ErrorResponse {
                    error: format!("Unknown route target '{target}'"),
                    reason: None,
                }),
            )
                .into_response();
        }
    };

    let eval_us = start.elapsed().as_micros();

    let mut payload = serde_json::json!({
        "messages": req.messages,
        "stream": is_stream,
    });
    if let Some(model) = &req.model {
        payload["model"] = JsonValue::String(model.clone());
    }
    if let (Some(dst_obj), serde_json::Value::Object(src_obj)) = (payload.as_object_mut(), &JsonValue::Object(req.extra.into_iter().collect())) {
        for (k, v) in src_obj {
            dst_obj.insert(k.clone(), v.clone());
        }
    }

    let upstream_res = match state.http_client.post(&upstream_url).json(&payload).send().await {
        Ok(res) => res,
        Err(err) => {
            println!(
                "target={target} eval_us={eval_us} total_ms={} status=UPSTREAM_ERR err={err}",
                start.elapsed().as_millis()
            );
            return (
                StatusCode::BAD_GATEWAY,
                Json(ErrorResponse {
                    error: format!("Failed to reach backend '{target}': {err}"),
                    reason: None,
                }),
            )
                .into_response();
        }
    };

    let status = StatusCode::from_u16(upstream_res.status().as_u16())
        .unwrap_or(StatusCode::BAD_GATEWAY);

    if is_stream {
        let mut resp_builder = Response::builder().status(status);
        if let Some(ct) = upstream_res.headers().get(reqwest::header::CONTENT_TYPE) {
            resp_builder = resp_builder.header("content-type", ct.clone());
        } else {
            resp_builder = resp_builder.header("content-type", "text/event-stream");
        }
        let stream = upstream_res.bytes_stream();
        println!(
            "target={target} stream=true eval_us={eval_us} ttfb_ms={} status={}",
            start.elapsed().as_millis(),
            status.as_u16()
        );
        return resp_builder
            .body(Body::from_stream(stream))
            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
    }

    match upstream_res.bytes().await {
        Ok(body_bytes) => {
            println!(
                "target={target} stream=false eval_us={eval_us} total_ms={} status={}",
                start.elapsed().as_millis(),
                status.as_u16()
            );
            Response::builder()
                .status(status)
                .header("content-type", "application/json")
                .body(Body::from(body_bytes))
                .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
        }
        Err(err) => {
            println!(
                "target={target} stream=false eval_us={eval_us} status=BODY_ERR err={err}"
            );
            (
                StatusCode::BAD_GATEWAY,
                Json(ErrorResponse {
                    error: format!("Failed reading backend response: {err}"),
                    reason: None,
                }),
            )
                .into_response()
        }
    }
}
