# Easy Chatterbox

Local voice cloning and speech generation in Rust. Save a reference once, then use its ID to generate 24 kHz WAV audio in 23 languages. The API, browser studio, Swagger UI and agent guide run together on localhost.

## Start on Windows

Use a Windows x64 PC with an NVIDIA GPU, a recent CUDA 12.8-compatible driver, and the Microsoft Visual C++ x64 runtime. Run `nvidia-smi` to check that the driver sees your card.

**Double-click `Start.cmd`** to start the server and open the studio. The launcher uses a local `easy-chatterbox.exe` if present. When building from the repository, install [stable Rust](https://rustup.rs/) with its Windows linker first. For an API-only launch from source, run the following in the project folder.

```sh
cargo run --release --locked
```

Keep the server window open. Use Ctrl+C to stop it. The first launch uses curl to fetch about 4 GB of pinned model files and CUDA libraries. Allow roughly 7 GB of free space plus build files. The server verifies downloads with SHA-256 and extracts native DLLs directly from package archives. It runs without Python, Torch, FFmpeg or a separate CUDA toolkit. Subsequent runs can work offline.

| Local link | Purpose |
| --- | --- |
| [Speech studio](http://127.0.0.1:8787/) | Add a voice, enter text, listen and download |
| [Swagger UI](http://127.0.0.1:8787/swagger-ui/) | Try every API operation in the browser |
| [Agent guide](http://127.0.0.1:8787/agents.md) | Give this URL to a local AI agent |
| [OpenAPI](http://127.0.0.1:8787/openapi.json) | Generate a client |
| [Health](http://127.0.0.1:8787/health) | Check readiness, device and queue |

Startup can take about a minute even after downloads. The studio displays progress. API calls return 503 with a stage until the model is ready. The first generation on a new driver can take extra time to compile GPU kernels.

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

`GET /v1/voices` lists IDs. See the [full API guide](static/agents.md) for retrieval, reference playback, deletion, language codes, output headers and every generation control. The per-request text limit is 300 characters. Fixed seeds control speech token sampling, though decoder noise can vary.

## Configuration

| Environment variable | Default |
| --- | --- |
| CHATTERBOX_GPU | GPU with the most free VRAM at startup. Set a numeric index from nvidia-smi to pin it. |
| CHATTERBOX_PORT | 8787 |
| ORT_DYLIB_PATH | Automatic on Windows x64. Override with an absolute path to ONNX Runtime 1.24+ built with CUDA and supply its dependencies yourself. |

Windows x64 was tested on two RTX 5060 Ti cards, one at a time. All paths resolve under the working directory. If moving the app, keep `data/`, `models/` and `runtime/` beside the launcher. Remove a stale standalone executable or replace it with the new release build after updating source.

## Implementation and timing

The Rust pipeline uses [the multilingual ONNX export](https://huggingface.co/onnx-community/chatterbox-multilingual-ONNX) of [Resemble AI Chatterbox](https://github.com/resemble-ai/chatterbox). It keeps three ONNX Runtime sessions on one dedicated CUDA worker. The Rust code reads the embedding tables directly, batches both guidance branches in one forward pass, and uses I/O binding to append to 60 fixed FP16 attention buffers in GPU memory. Setting `cfg` to 0 uses a single branch. Voice features survive restarts. Eight jobs can be outstanding at a time.

A local comparison with the [Space's Torch implementation](https://huggingface.co/spaces/ResembleAI/Chatterbox-Multilingual-TTS/tree/c612a94210c0af895d6b649850d15b7ccca36594) used one RTX 5060 Ti, the same English prompt and normalized reference, seed 42, default controls, one warm-up and three measured requests.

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
