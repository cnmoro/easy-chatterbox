mod api;
mod audio;
mod model;
mod narration;
mod pool;
mod setup;
mod tempo;
mod text;

use anyhow::Result;
use axum::{
    Json, Router,
    extract::{Request, State},
    http::StatusCode,
    response::{Html, IntoResponse, Response},
};
use std::sync::{Arc, OnceLock, RwLock};
use tower::ServiceExt;

#[derive(Default)]
struct Startup {
    ready: OnceLock<Router>,
    stage: RwLock<String>,
}

async fn dispatch(State(app): State<Arc<Startup>>, req: Request) -> Response {
    if let Some(router) = app.ready.get() {
        return router.clone().oneshot(req).await.unwrap();
    }
    if req.uri().path() == "/" {
        return (
            [("cache-control", "no-store")],
            Html(include_str!("../static/loading.html")),
        )
            .into_response();
    }
    let status = serde_json::json!({"backend":"onnxruntime-cuda","status":"loading","stage":*app.stage.read().unwrap()});
    (
        StatusCode::SERVICE_UNAVAILABLE,
        [("retry-after", "2"), ("cache-control", "no-store")],
        Json(status),
    )
        .into_response()
}
use std::{env, net::TcpListener, time::Instant};

fn open(url: &str) {
    #[cfg(windows)]
    let result = std::process::Command::new("explorer.exe").arg(url).spawn();
    #[cfg(not(windows))]
    let result = std::process::Command::new("xdg-open").arg(url).spawn();
    if result.is_err() {
        eprintln!("Open {url} in your browser.");
    }
}

fn main() -> Result<()> {
    let start = Instant::now();
    let port = env::var("CHATTERBOX_PORT")
        .unwrap_or_else(|_| "8787".into())
        .parse::<u16>()?;
    anyhow::ensure!(port > 0, "Choose a nonzero port");
    let url = format!("http://127.0.0.1:{port}/");
    let browser = env::args().any(|v| v == "--open");
    let listener = match TcpListener::bind(("127.0.0.1", port)) {
        Ok(listener) => listener,
        Err(e) if browser && e.kind() == std::io::ErrorKind::AddrInUse => {
            let probe = std::process::Command::new("curl")
                .args(["-q", "-sS", "--max-time", "3", &format!("{url}health")])
                .output()?;
            if String::from_utf8_lossy(&probe.stdout).contains("onnxruntime-cuda") {
                open(&url);
                return Ok(());
            }
            return Err(e.into());
        }
        Err(e) => return Err(e.into()),
    };
    let (device, name) = setup::device()?;
    println!("Easy Chatterbox • {name} (CUDA {device})");
    println!("Checking models and runtime. First setup downloads about 4 GB.");
    let runtime = setup::runtime_path()?;
    listener.set_nonblocking(true)?;
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .worker_threads(2)
        .build()?
        .block_on(async {
            let socket = tokio::net::TcpListener::from_std(listener)?;
            let startup = Arc::new(Startup::default());
            let router = Router::new().fallback(dispatch).with_state(startup.clone());
            let server = tokio::spawn(async move {
                axum::serve(socket, router)
                    .with_graceful_shutdown(async {
                        let _ = tokio::signal::ctrl_c().await;
                    })
                    .await
            });
            if browser {
                open(&url);
            }
            let state = startup.clone();
            let init = tokio::task::spawn_blocking(move || -> Result<_> {
                *state.stage.write().unwrap() = "Checking model files".into();
                setup::prepare(&state.stage)?;
                *state.stage.write().unwrap() =
                    format!("Loading Chatterbox on {name} · GPU {device}");
                ort::init_from(runtime)?.with_telemetry(false).commit();
                let (worker, pool) = api::Worker::start(device)?;
                Ok(api::router(worker, pool, device, name))
            });
            startup
                .ready
                .set(init.await??)
                .expect("only initialized once");
            println!(
                "Ready in {:.1?} at {url}  •  /swagger-ui/  •  /agents.md",
                start.elapsed()
            );
            server.await??;
            Ok::<(), anyhow::Error>(())
        })?;
    Ok(())
}
