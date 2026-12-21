use crate::{
    audio,
    model::{Model, Request},
    narration,
    pool::{Pool, Record},
    tempo, text,
};
use axum::{
    Json, Router,
    body::Body,
    extract::{DefaultBodyLimit, Multipart, Path, State},
    http::{StatusCode, header},
    middleware::{self, Next},
    response::{Html, IntoResponse, Redirect, Response},
    routing::{get, post},
};
use serde_json::json;
use std::{
    io::{BufWriter, Seek, Write},
    sync::{Arc, RwLock},
    time::Instant,
};
use tokio::sync::{Semaphore, mpsc, oneshot};

type Task = Box<dyn FnOnce(&mut Model) + Send>;
pub struct Worker(mpsc::Sender<Task>);
impl Worker {
    // CUDA streams belong to the loading thread's context, especially on GPU 1+.
    pub fn start(device: i32) -> anyhow::Result<(Self, Pool)> {
        let (queue, mut jobs) = mpsc::channel::<Task>(CAPACITY);
        let (ready, init) = std::sync::mpsc::sync_channel(1);
        std::thread::Builder::new()
            .name("cuda".into())
            .spawn(move || {
                let load = || -> anyhow::Result<_> {
                    let mut model = Model::load(device)?;
                    println!(
                        "Preparing voice pool. The NVIDIA driver may compile kernels on first use."
                    );
                    let pool = Pool::load("data".into(), &mut model)?;
                    Ok((model, pool))
                };
                match load() {
                    Ok((mut model, pool)) => {
                        let _ = ready.send(Ok(pool));
                        while let Some(task) = jobs.blocking_recv() {
                            task(&mut model);
                        }
                    }
                    Err(e) => {
                        let _ = ready.send(Err(e));
                    }
                }
            })?;
        Ok((Self(queue), init.recv()??))
    }
}
use utoipa_swagger_ui::SwaggerUi;

const CAPACITY: usize = 8;
struct App {
    worker: Worker,
    pool: RwLock<Pool>,
    jobs: Arc<Semaphore>,
    device: i32,
    gpu: String,
}
type Shared = Arc<App>;
struct Error(StatusCode, String);
type Result<T> = std::result::Result<T, Error>;

impl IntoResponse for Error {
    fn into_response(self) -> Response {
        (self.0, Json(json!({"error":self.1}))).into_response()
    }
}
fn bad(e: impl std::fmt::Display) -> Error {
    Error(StatusCode::BAD_REQUEST, e.to_string())
}
fn internal(e: impl std::fmt::Display) -> Error {
    eprintln!("Server error: {e}");
    Error(
        StatusCode::INTERNAL_SERVER_ERROR,
        "Unable to complete request. Check the server console.".into(),
    )
}
fn missing() -> Error {
    Error(
        StatusCode::NOT_FOUND,
        "Unknown voice. See /v1/voices".into(),
    )
}
fn find(app: &App, id: &str) -> Result<Arc<Record>> {
    app.pool
        .read()
        .map_err(internal)?
        .get(id)
        .ok_or_else(missing)
}

async fn work<T: Send + 'static>(
    app: Shared,
    run: impl FnOnce(&App, &mut Model, &dyn Fn() -> bool) -> Result<T> + Send + 'static,
) -> Result<T> {
    let slot = app.jobs.clone().try_acquire_owned().map_err(|_| {
        Error(
            StatusCode::TOO_MANY_REQUESTS,
            "GPU queue full. Retry later.".into(),
        )
    })?;
    let (tx, rx) = oneshot::channel();
    let queue = app.worker.0.clone();
    queue
        .send(Box::new(move |model| {
            let _slot = slot;
            if !tx.is_closed() {
                let result = run(&app, model, &|| tx.is_closed());
                let _ = tx.send(result);
            }
        }))
        .await
        .map_err(internal)?;
    rx.await.map_err(internal)?
}

async fn create(State(app): State<Shared>, mut form: Multipart) -> Result<Response> {
    let (mut name, mut text, mut bytes) = (String::new(), String::new(), vec![]);
    while let Some(field) = form.next_field().await.map_err(bad)? {
        match field.name() {
            Some("name") => name = field.text().await.map_err(bad)?.trim().into(),
            Some("reference_text") => text = field.text().await.map_err(bad)?.trim().into(),
            Some("audio") => bytes = field.bytes().await.map_err(bad)?.to_vec(),
            _ => return Err(bad("Use name, reference_text and audio fields")),
        }
    }
    if !(1..=64).contains(&name.chars().count()) || name.contains(char::is_control) {
        return Err(bad("Use a name with 1–64 printable characters"));
    }
    if !(1..=4000).contains(&text.chars().count()) {
        return Err(bad("Use 1–4000 characters of reference_text"));
    }
    if bytes.is_empty() {
        return Err(bad("Missing audio file"));
    }
    work(app, move |app, model, _| {
        let samples = audio::decode(bytes).map_err(bad)?;
        let record = Record::new(name, text, &samples, model).map_err(internal)?;
        let voice = app
            .pool
            .write()
            .map_err(internal)?
            .insert(record)
            .map_err(internal)?;
        Ok((StatusCode::CREATED, Json(voice)).into_response())
    })
    .await
}
async fn list(State(app): State<Shared>) -> Result<Response> {
    Ok(Json(app.pool.read().map_err(internal)?.list()).into_response())
}
async fn detail(State(app): State<Shared>, Path(id): Path<String>) -> Result<Response> {
    Ok(Json(&find(&app, &id)?.voice).into_response())
}
async fn reference(State(app): State<Shared>, Path(id): Path<String>) -> Result<Response> {
    Ok((
        [(header::CONTENT_TYPE, "audio/wav")],
        find(&app, &id)?.reference.clone(),
    )
        .into_response())
}
async fn remove(State(app): State<Shared>, Path(id): Path<String>) -> Result<StatusCode> {
    if id == "default" {
        return Err(Error(
            StatusCode::CONFLICT,
            "The built-in voice cannot be deleted".into(),
        ));
    }
    let mut pool = app.pool.write().map_err(internal)?;
    pool.get(&id).ok_or_else(missing)?;
    pool.remove(&id).map_err(internal)?;
    Ok(StatusCode::NO_CONTENT)
}
async fn speech(
    State(app): State<Shared>,
    body: std::result::Result<Json<Request>, axum::extract::rejection::JsonRejection>,
) -> Result<Response> {
    let Json(mut request) = body.map_err(bad)?;
    request.validate().map_err(bad)?;
    if request.seed == 0 {
        request.seed = fastrand::u32(1..=u32::MAX);
    }
    let voice = find(&app, &request.voice)?;
    work(app, move |_, engine, cancelled| {
        let start = Instant::now();
        let mut rng = fastrand::Rng::with_seed(request.seed as u64);
        // Keep small clips in RAM. Long narrations spill to a temporary file
        // that is removed on completion, disconnect, or error.
        let mut spool = tempfile::spooled_tempfile(8 * 1024 * 1024);
        let mut output = BufWriter::new(&mut spool);
        let mut writer = audio::writer(&mut output).map_err(internal)?;
        let mut pending = narration::parts(&request);
        pending.reverse();
        let mut count = 0;
        while let Some(part) = pending.pop() {
            if cancelled() {
                return Err(bad("Request cancelled"));
            }
            let samples = engine
                .synthesize(&voice.conditioning, &request, part.text, &mut rng)
                .map_err(|e| Error(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()))?;
            let Some(samples) = samples else {
                let [left, right] = part.bisect().ok_or_else(|| {
                    Error(
                        StatusCode::UNPROCESSABLE_ENTITY,
                        "Speech token limit reached. Try another seed".into(),
                    )
                })?;
                pending.extend([right, left]);
                continue;
            };
            let samples = tempo::prepare(samples, request.speed);
            audio::append(&mut writer, &samples, part.pause_ms).map_err(internal)?;
            count += 1;
        }
        let seconds = writer.len() as f64 / audio::RATE as f64;
        writer.finalize().map_err(internal)?;
        output.flush().map_err(internal)?;
        drop(output);
        let (wav, size) = match spool.into_inner() {
            tempfile::SpooledData::InMemory(buf) => {
                let bytes = buf.into_inner();
                let size = bytes.len() as u64;
                (Body::from(bytes), size)
            }
            tempfile::SpooledData::OnDisk(mut file) => {
                let size = file.metadata().map_err(internal)?.len();
                file.rewind().map_err(internal)?;
                let stream = tokio_util::io::ReaderStream::new(tokio::fs::File::from_std(file));
                (Body::from_stream(stream), size)
            }
        };
        let ms = start.elapsed().as_secs_f64() * 1000.;
        Ok((
            [
                ("content-type", "audio/wav".into()),
                (
                    "content-disposition",
                    "attachment; filename=\"speech.wav\"".into(),
                ),
                ("content-length", size.to_string()),
                ("x-segments", count.to_string()),
                ("x-generation-ms", format!("{ms:.2}")),
                ("x-audio-seconds", format!("{seconds:.3}")),
                ("x-rtf", format!("{:.4}", ms / 1000. / seconds)),
                ("x-seed", request.seed.to_string()),
            ],
            wav,
        )
            .into_response())
    })
    .await
}
async fn health(State(app): State<Shared>) -> Response {
    Json(
        json!({"status":"ready","backend":"onnxruntime-cuda","gpu":app.gpu,"device":app.device,
    "in_flight":CAPACITY-app.jobs.available_permits(),"sample_rate":audio::RATE}),
    )
    .into_response()
}

// Local-only API. Reject cross-site browser forms and non-loopback Host values.
async fn local(req: axum::extract::Request, next: Next) -> Response {
    let headers = req.headers();
    let host = headers
        .get(header::HOST)
        .and_then(|x| x.to_str().ok())
        .unwrap_or_default();
    let origin = headers.get(header::ORIGIN);
    if !matches!(host.split(':').next(), Some("localhost" | "127.0.0.1"))
        || origin.is_some_and(|o| o.as_bytes() != format!("http://{host}").as_bytes())
    {
        return StatusCode::FORBIDDEN.into_response();
    }
    let mut response = next.run(req).await;
    response
        .headers_mut()
        .insert(header::CACHE_CONTROL, "no-store".parse().unwrap());
    response
        .headers_mut()
        .insert("x-content-type-options", "nosniff".parse().unwrap());
    response
        .headers_mut()
        .insert("x-frame-options", "DENY".parse().unwrap());
    response
}

pub fn router(worker: Worker, pool: Pool, device: i32, gpu: String) -> Router {
    let state = Arc::new(App {
        worker,
        pool: RwLock::new(pool),
        device,
        gpu,
        jobs: Arc::new(Semaphore::new(CAPACITY)),
    });
    let spec = serde_json::from_str(include_str!("../static/openapi.json")).unwrap();
    Router::new()
        .route(
            "/",
            get(|| async { Html(include_str!("../static/index.html")) }),
        )
        .route(
            "/agents.md",
            get(|| async {
                (
                    [(header::CONTENT_TYPE, "text/markdown; charset=utf-8")],
                    include_str!("../static/agents.md"),
                )
            }),
        )
        .route(
            "/docs",
            get(|| async { Redirect::temporary("/swagger-ui/") }),
        )
        .merge(SwaggerUi::new("/swagger-ui").external_url_unchecked("/openapi.json", spec))
        .route("/health", get(health))
        .route("/v1/languages", get(|| async { Json(text::languages()) }))
        .route(
            "/v1/voices",
            get(list)
                .post(create)
                .layer(DefaultBodyLimit::max(20 * 1024 * 1024)),
        )
        .route("/v1/voices/{id}", get(detail).delete(remove))
        .route("/v1/voices/{id}/audio", get(reference))
        .route("/v1/speech", post(speech))
        .layer(middleware::from_fn(local))
        .with_state(state)
}
