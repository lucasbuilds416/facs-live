//! Local web server: serves the dashboard page and streams results over a WebSocket.
//! Binds to 127.0.0.1 by default so nothing leaves the machine.

use std::net::SocketAddr;
use std::sync::{mpsc, Arc};

use anyhow::Result;
use axum::{
    extract::{
        ws::{Message, WebSocket, WebSocketUpgrade},
        State,
    },
    response::{Html, IntoResponse},
    routing::get,
    Router,
};
use tokio::sync::broadcast;

use crate::pipeline::{Command, SharedRecorder};

const INDEX_HTML: &str = include_str!("../web/index.html");

#[derive(Clone)]
struct AppState {
    results: broadcast::Sender<Arc<String>>,
    commands: mpsc::Sender<Command>,
    hello: Arc<String>,
    recorder: SharedRecorder,
}

pub async fn serve(
    addr: SocketAddr,
    results: broadcast::Sender<Arc<String>>,
    commands: mpsc::Sender<Command>,
    hello: String,
    recorder: SharedRecorder,
) -> Result<()> {
    let state = AppState {
        results,
        commands,
        hello: Arc::new(hello),
        recorder,
    };
    let app = Router::new()
        .route("/", get(|| async { Html(INDEX_HTML) }))
        .route("/ws", get(ws_handler))
        .route("/session.json", get(session_json))
        .with_state(state);
    let listener = tokio::net::TcpListener::bind(addr).await?;
    println!("Dashboard: http://{addr}/  (Ctrl+C to quit)");
    axum::serve(listener, app).await?;
    Ok(())
}

/// Everything recorded so far, as a download. Built only when asked; never written to disk.
async fn session_json(State(state): State<AppState>) -> impl IntoResponse {
    let body = state
        .recorder
        .lock()
        .map(|r| r.export().to_string())
        .unwrap_or_else(|_| "{}".into());
    (
        [
            (axum::http::header::CONTENT_TYPE, "application/json"),
            (
                axum::http::header::CONTENT_DISPOSITION,
                "attachment; filename=\"facs-session.json\"",
            ),
        ],
        body,
    )
}

async fn ws_handler(ws: WebSocketUpgrade, State(state): State<AppState>) -> impl IntoResponse {
    ws.on_upgrade(move |socket| client(socket, state))
}

async fn client(mut socket: WebSocket, state: AppState) {
    if socket
        .send(Message::Text(state.hello.as_str().into()))
        .await
        .is_err()
    {
        return;
    }
    let mut rx = state.results.subscribe();
    loop {
        tokio::select! {
            msg = rx.recv() => match msg {
                Ok(text) => {
                    if socket.send(Message::Text(text.as_str().into())).await.is_err() {
                        return;
                    }
                }
                // A slow browser skips frames rather than stalling the pipeline.
                Err(broadcast::error::RecvError::Lagged(_)) => continue,
                Err(broadcast::error::RecvError::Closed) => return,
            },
            incoming = socket.recv() => match incoming {
                Some(Ok(Message::Text(t))) => {
                    if let Ok(cmd) = serde_json::from_str::<Command>(&t) {
                        let _ = state.commands.send(cmd);
                    }
                }
                Some(Ok(Message::Close(_))) | None | Some(Err(_)) => return,
                _ => {}
            },
        }
    }
}
