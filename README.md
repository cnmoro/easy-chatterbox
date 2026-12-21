# Easy Chatterbox

Local voice cloning and speech generation in Rust. Save a reference once, then use its ID to generate 24 kHz WAV audio in 23 languages. The API, browser studio, Swagger UI and agent guide run together on localhost.

[Windows](#start-on-windows) · [Linux / Debian](#start-on-linux-debian) · [API](#api-quick-start)

## Start on Windows

Use a Windows x64 PC with an NVIDIA GPU, a recent CUDA 12.8-compatible driver, and the Microsoft Visual C++ x64 runtime. Run `nvidia-smi` to check that the driver sees your card.

**Double-click `Start.cmd`** to start the server and open the studio. The launcher uses a local `easy-chatterbox.exe` if present. When building from the repository, install [stable Rust](https://rustup.rs/) with its Windows linker first. For an API-only launch from source, run the following in the project folder.

```sh
cargo run --release --locked
```

Keep the server window open. Use Ctrl+C to stop it. The first launch uses curl to fetch about 4 GB of pinned model files and CUDA libraries. Allow roughly 7 GB of free space plus build files. The server verifies downloads with SHA-256 and extracts native DLLs directly from package archives. It runs without Python, Torch, FFmpeg or a separate CUDA toolkit. Subsequent runs can work offline.

## Start on Linux (Debian)

These Bash commands target Debian 12 or 13 on x86-64 with an NVIDIA GPU. The build and speech example were tested on Debian 13 under WSL2 with an RTX 5060 Ti. Allow about 10 GB of free space for the build, native libraries and models. The first setup needs internet access.

### 1. Check the GPU and build tools

Run `nvidia-smi` in Linux. It must list your GPU. On native Debian, install a [driver compatible with CUDA 12.8](https://docs.nvidia.com/datacenter/tesla/driver-installation-guide/latest/debian.html) if needed. On [WSL2](https://docs.nvidia.com/cuda/wsl-user-guide/index.html), use the NVIDIA driver on Windows. If the command is missing in WSL, add `/usr/lib/wsl/lib` to your `PATH`.

```bash
sudo apt update
sudo apt install -y build-essential ca-certificates cmake curl git pkg-config python3-pip
nvidia-smi --query-gpu=index,name,memory.free --format=csv
```

Use [stable Rust](https://rust-lang.org/tools/install/). If you already have a recent stable toolchain, skip this block.

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"
```

### 2. Build and install the GPU libraries once

Run these commands as your normal user. On WSL2, clone into the Linux filesystem (for example, under `~/projects`) to speed up model loading. If you already have a checkout, start in its root directory and skip the first two lines.

```bash
git clone https://github.com/cnmoro/easy-chatterbox.git
cd easy-chatterbox
cargo build --release --locked

python3 -m pip install --target runtime/linux --no-deps --only-binary=:all: --no-cache-dir \
  onnxruntime-gpu==1.24.4 nvidia-cuda-runtime-cu12==12.8.90 \
  nvidia-cublas-cu12==12.8.4.1 nvidia-cudnn-cu12==9.10.2.21 \
  nvidia-cufft-cu12==11.3.3.83 nvidia-cuda-nvrtc-cu12==12.8.93 \
  nvidia-nvjitlink-cu12==12.8.93 nvidia-curand-cu12==10.3.9.90
```

Pip installs the [ONNX Runtime CUDA libraries](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html) inside this checkout. Python is only used during setup. The Rust server runs directly against the shared libraries.

### 3. Create the launcher and start the server

Paste this block once from the repository root. It keeps the library paths local to the server process.

```bash
cat > runtime/start-linux <<'EOF'
#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
ort="$PWD/runtime/linux/onnxruntime/capi"
export ORT_DYLIB_PATH="$ort/libonnxruntime.so.1.24.4"
export LD_LIBRARY_PATH="$ort${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
for lib in "$PWD"/runtime/linux/nvidia/*/lib; do
  export LD_LIBRARY_PATH="$lib:$LD_LIBRARY_PATH"
done
exec ./target/release/easy-chatterbox "$@"
EOF
chmod +x runtime/start-linux
./runtime/start-linux
```

**For subsequent starts**, run `./runtime/start-linux` from the repository root. Open [the studio](http://127.0.0.1:8787/) or [Swagger UI](http://127.0.0.1:8787/swagger-ui/). The first start downloads about 2.2 GB of model files to `models/`. Saved voices live in `data/`. Stop the server with Ctrl+C.

To choose a GPU and port, run `CHATTERBOX_GPU=1 CHATTERBOX_PORT=8788 ./runtime/start-linux` using an index shown by `nvidia-smi`. For a remote Debian host, forward the default port from your computer with `ssh -N -L 8787:127.0.0.1:8787 user@server`. Keep the tunnel open and use the same localhost links.

### 4. Verify speech generation

In a second terminal, check `/health`. Wait for `"status":"ready"` and `"backend":"onnxruntime-cuda"` before requesting a WAV.

```bash
curl -sS http://127.0.0.1:8787/health
```

```bash
curl -fsS http://127.0.0.1:8787/v1/speech \
  -H 'Content-Type: application/json' \
  -d '{"language":"pt","text":"Olá! Este é um teste de voz no Debian."}' \
  -o teste.wav
```

### Troubleshooting

- **Missing shared library.** Launch via `./runtime/start-linux` and install all packages together in `runtime/linux`. A CPU-only ONNX Runtime cannot run this server.
- **CUDA error on exit.** During testing on Debian 13 under WSL2, Ctrl+C triggered `CUDA failure 4: driver shutting down` while ONNX Runtime released memory. Both speech requests had already produced valid WAV files. If you manage the server with a process supervisor, allow for an abnormal exit on shutdown.

## Local links

| Local link | Purpose |
| --- | --- |
| [Speech studio](http://127.0.0.1:8787/) | Add a voice, enter text, listen and download |
| [Swagger UI](http://127.0.0.1:8787/swagger-ui/) | Try every API operation in the browser |
| [Agent guide](http://127.0.0.1:8787/agents.md) | Give this URL to a local AI agent |
| [OpenAPI](http://127.0.0.1:8787/openapi.json) | Generate a client |
| [Health](http://127.0.0.1:8787/health) | Check readiness, device and queue |

Startup can take a minute or more after downloads, especially on WSL2. The studio displays progress. API calls return 503 with a stage until the model is ready. The first generation on a new driver can take extra time to compile GPU kernels.

## Make a voice

Select **Add voice**. Enter a name, upload a clear single-speaker recording, paste what was said and save. Select the voice, type something new and choose **Generate speech**. **Copy voice ID** gives you the identifier for API calls.

- Use WAV, AAC in M4A, MP3, FLAC or Ogg Vorbis. Supply 3–60 seconds within a 20 MiB request. Start with speech and avoid background music.
- Chatterbox conditions on up to the first ten seconds of audio. The full normalized clip, transcript and extracted features are saved in one local file per voice. The transcript is for reference and search by clients. The model has no transcript input.
- Only use voices you have permission to clone. Identify generated speech when sharing. This build does not apply the optional PerTh watermark.
- The service binds to 127.0.0.1. Any local client can read and delete custom voices. Keep `data/` private and back it up if needed. The browser downloads generated clips on demand. The server does not save them.

## API quick start

This PowerShell example uses the built-in voice first.

```powershell
$base = 'http://127.0.0.1:8787'
$body = @{ text = 'Good morning. How was your trip?' } | ConvertTo-Json
Invoke-RestMethod "$base/v1/speech" -Method Post -ContentType 'application/json' -Body $body -OutFile speech.wav
```

Create a reusable voice and speak with it.

```powershell
$voice = curl.exe -fsS "$base/v1/voices" -F "name=Narrator" -F "audio=@clip.m4a" --form-string "reference_text=Here is the exact sentence in my recording." | ConvertFrom-Json
$body = @{ voice = $voice.id; text = 'Welcome back. Let us begin.'; language = 'en'; seed = 42 } | ConvertTo-Json
Invoke-RestMethod "$base/v1/speech" -Method Post -ContentType 'application/json' -Body $body -OutFile narration.wav
```

`GET /v1/voices` lists IDs. See the [full API guide](static/agents.md) for retrieval, reference playback, deletion, language codes, output headers and every generation control. Fixed seeds control speech token sampling, though decoder noise can vary.

## Long text and pacing

Paste a full passage into the studio or send it in one `POST /v1/speech` request. The server breaks the text into phrases, uses the selected voice throughout and returns a single WAV. The three sliders below the text editor change the downloaded audio as well as the preview.

| Studio control | JSON field | Default | Range |
| --- | --- | --- | --- |
| Speed | `speed` | 0.90× | 0.65–1.50×, preserving pitch |
| Comma pause | `comma_pause_ms` | 220 ms | 0–3000 ms, also for semicolons and colons |
| Sentence pause | `sentence_pause_ms` | 500 ms | 0–3000 ms, also for question marks, exclamations and newlines |

For a slower reading in Portuguese, try this example in Bash.

```bash
curl -fsS http://127.0.0.1:8787/v1/speech \
  -H 'Content-Type: application/json' \
  -d '{"language":"pt","text":"Quando o sol apareceu, a cidade começou a acordar. Era uma manhã tranquila, perfeita para caminhar.","speed":0.85,"comma_pause_ms":280,"sentence_pause_ms":600}' \
  -o leitura.wav
```

The pause values add silence between phrases. Natural breaths can make a break sound longer. Repeated punctuation produces one pause, and decimal separators such as `3,14` stay inside the number. Set a pause to zero to let the model handle that punctuation. Use speed 1 and both pauses 0 for the original model tempo. Short phrases can sound different when generated separately.

There is no character cap on synthesis text. The HTTP request body can be up to 2 MiB, and a standard WAV must fit within 4 GiB. Long requests occupy the GPU worker until complete. Allow extra time for many short phrases. Use **Cancel** in the studio or close the HTTP connection to stop after the current phrase. The server moves output larger than 8 MiB to a temporary file and releases it after the response. The `X-Segments` header reports the number of parts joined.

## Configuration

| Environment variable | Default |
| --- | --- |
| CHATTERBOX_GPU | GPU with the most free VRAM at startup. Set a numeric index from nvidia-smi to pin it. |
| CHATTERBOX_PORT | 8787 |
| ORT_DYLIB_PATH | Automatic on Windows x64. Override with an absolute path to ONNX Runtime 1.24+ built with CUDA and supply its dependencies yourself. |

Windows x64 was tested on two RTX 5060 Ti cards, one at a time. All paths resolve under the working directory. If moving the app, keep `data/`, `models/` and `runtime/` beside the launcher. Remove a stale standalone executable or replace it with the new release build after updating source.

## Implementation and timing

The Rust pipeline uses [the multilingual ONNX export](https://huggingface.co/onnx-community/chatterbox-multilingual-ONNX) of [Resemble AI Chatterbox](https://github.com/resemble-ai/chatterbox). It keeps three ONNX Runtime sessions on one dedicated CUDA worker. The Rust code reads the embedding tables directly, batches both guidance branches in one forward pass, and uses I/O binding to append to 60 fixed FP16 attention buffers in GPU memory. Setting `cfg` to 0 uses a single branch. Voice features survive restarts. Eight jobs can be outstanding at a time.

A local comparison with the [Space's Torch implementation](https://huggingface.co/spaces/ResembleAI/Chatterbox-Multilingual-TTS/tree/c612a94210c0af895d6b649850d15b7ccca36594) used one RTX 5060 Ti, the same English prompt and normalized reference, seed 42, the original controls (before the pacing update), one warm-up and three measured requests.

| Pipeline | Median wall time | Audio duration | Time per second of audio |
| --- | ---: | ---: | ---: |
| Rust + CUDA, including local HTTP | 1.04 s | 3.80 s | 0.274 s |
| Space code, Torch 2.7.1+cu128 | 3.18 s | 4.84 s | 0.657 s |

That is about 2.4× the audio throughput on this example. The Space code re-encodes the reference and applies PerTh. Rust reuses features, uses an FP16 language model and samples in Rust. Outputs differ in pacing and duration. This is a warm end-to-end test of the two workflows, excluding downloads, loading, driver compilation and hosted queue time. It is not a measurement of the hosted Space or a guarantee for other prompts. The ONNX pipeline lacks the Torch alignment analyzer. For missing or repeated words, try a different seed or shorter sentences. Japanese readings use IPADIC. Chinese uses Cangjie without word segmentation. Russian stress and Hebrew diacritics can be supplied explicitly.

## Check the build

- `cargo test --release --locked` checks audio processing, validation and token selection.
- `node tests/smoke.mjs` exercises the running service with Node 20+ and deletes its temporary test voice.
- `node scripts/benchmark.mjs VOICE_ID` times a running Rust server. Set CHATTERBOX_URL to use another local port.
- For a separate Torch baseline, check out the Space revision above and install its inference dependencies in Python 3.11 with CUDA Torch, torchvision and torchaudio. Put `ve.pt`, `s3gen.pt`, `t3_mtl23ls_v2.safetensors`, `grapheme_mtl_merged_expanded_v1.json` and `Cangjie5_TC.json` from [ResembleAI/chatterbox](https://huggingface.co/ResembleAI/chatterbox) in a checkpoint folder. Use the WAV returned by the reference endpoint. Run `python scripts/benchmark.py SPACE_FOLDER CHECKPOINT_FOLDER reference.wav --gpu 1` with the same GPU index. The Python script is for comparison only.
