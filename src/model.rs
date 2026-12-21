use crate::{audio::RATE, text::Frontend};
use anyhow::{Context, Result, ensure};
use half::f16;
use ort::{
    ep::{CUDA, cuda::ConvAlgorithmSearch},
    memory::{AllocationDevice, Allocator, AllocatorType, MemoryInfo, MemoryType},
    session::Session,
    value::Tensor,
};
use serde::{Deserialize, Serialize};
use std::{fs, time::Instant};

const DIM: usize = 1024;
const VOCAB: usize = 8194;
const START: usize = 6561;
const END: usize = 6562;
const LIMIT: usize = 1000;

#[derive(Serialize, Deserialize)]
pub struct Conditioning {
    prefix: Vec<f32>,
    prompt: Vec<i64>,
    speaker: Vec<f32>,
    features: Vec<f32>,
}

#[derive(Deserialize, Debug)]
#[serde(default, deny_unknown_fields)]
pub struct Request {
    pub voice: String,
    pub text: String,
    pub language: String,
    pub exaggeration: f32,
    pub cfg: f32,
    pub temperature: f32,
    pub speed: f32,
    pub comma_pause_ms: u32,
    pub sentence_pause_ms: u32,
    pub seed: u32,
}

impl Default for Request {
    fn default() -> Self {
        Self {
            voice: "default".into(),
            text: String::new(),
            language: "en".into(),
            exaggeration: 0.5,
            cfg: 0.5,
            temperature: 0.8,
            speed: 0.90,
            comma_pause_ms: 220,
            sentence_pause_ms: 500,
            seed: 0,
        }
    }
}

impl Request {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.text.chars().any(char::is_alphanumeric),
            "Include at least one letter or digit in the text"
        );
        ensure!((0.65..=1.5).contains(&self.speed), "speed must be 0.65–1.5");
        ensure!(
            self.comma_pause_ms <= 3000 && self.sentence_pause_ms <= 3000,
            "comma_pause_ms and sentence_pause_ms must be 0–3000"
        );
        ensure!(
            crate::text::languages().contains_key(&self.language),
            "Unknown language. See /v1/languages"
        );
        ensure!(
            (0.25..=2.).contains(&self.exaggeration),
            "exaggeration must be 0.25–2"
        );
        ensure!((0.0..=1.).contains(&self.cfg), "cfg must be 0–1");
        ensure!(
            (0.05..=5.).contains(&self.temperature),
            "temperature must be 0.05–5"
        );
        Ok(())
    }
}

// Row offsets in the pinned export's contiguous float32 embedding tables.
// Performing these five lookups in Rust avoids an entire session run per token.
struct Tables(Vec<f32>);
impl Tables {
    const TEXT: usize = 1;
    const SPEECH: usize = Self::TEXT + 2352;
    const TEXT_POS: usize = Self::SPEECH + VOCAB;
    const SPEECH_POS: usize = Self::TEXT_POS + 2050;
    fn load() -> Result<Self> {
        let raw = fs::read("models/embed_tokens.onnx_data")?;
        ensure!(
            raw.len() == (Self::SPEECH_POS + 4100) * DIM * 4,
            "Unexpected embedding size"
        );
        Ok(Self(
            raw.as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect(),
        ))
    }
    fn row(&self, i: usize) -> &[f32] {
        &self.0[i * DIM..(i + 1) * DIM]
    }
    fn speech(&self, output: &mut Vec<f32>, token: usize, pos: usize) {
        output.extend(
            self.row(Self::SPEECH + token)
                .iter()
                .zip(self.row(Self::SPEECH_POS + pos))
                .map(|(x, y)| x + y),
        );
    }
    fn prompt(
        &self,
        voice: &Conditioning,
        ids: &[usize],
        opts: &Request,
        batch: usize,
    ) -> Vec<f32> {
        let mut output = Vec::new();
        for b in 0..batch {
            output.extend_from_slice(&voice.prefix);
            output.extend(self.row(0).iter().map(|v| v * opts.exaggeration));
            for (i, &id) in ids.iter().enumerate() {
                let pos = self.row(Self::TEXT_POS + i);
                if b == 0 {
                    output.extend(
                        pos.iter()
                            .zip(self.row(Self::TEXT + id))
                            .map(|(x, y)| x + y),
                    );
                } else {
                    // Guidance blanks the token embedding but preserves its position.
                    output.extend_from_slice(pos);
                }
            }
            self.speech(&mut output, START, 0);
            self.speech(&mut output, START, 0);
        }
        output
    }
}

pub struct Model {
    encoder: Session,
    lm: Session,
    decoder: Session,
    frontend: Frontend,
    tables: Tables,
    device: i32,
}

fn session(name: &str, device: i32) -> Result<Session> {
    println!("Loading {name} on CUDA {device}…");
    if name == "conditional_decoder" {
        println!("Preparing the decoder can take about a minute.");
    }
    let cuda = CUDA::default()
        .with_device_id(device)
        .with_conv_algorithm_search(ConvAlgorithmSearch::Heuristic)
        .with_tf32(true)
        .build()
        .error_on_failure();
    Ok(Session::builder()?
        .with_intra_threads(1)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .with_execution_providers([cuda])
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .commit_from_file(format!("models/{name}.onnx"))?)
}

impl Model {
    pub fn load(device: i32) -> Result<Self> {
        Ok(Self {
            frontend: Frontend::load()?,
            tables: Tables::load()?,
            device,
            encoder: session("speech_encoder", device)?,
            lm: session("language_model_fp16", device)?,
            decoder: session("conditional_decoder", device)?,
        })
    }

    pub fn encode(&mut self, audio: &[f32]) -> Result<Conditioning> {
        let len = audio.len().min(10 * RATE);
        let out = self.encoder.run(ort::inputs![Tensor::from_array((
            [1, len],
            audio[..len].to_vec()
        ))?])?;
        let cond = Conditioning {
            prefix: out[0].try_extract_tensor::<f32>()?.1.to_vec(),
            prompt: out[1].try_extract_tensor::<i64>()?.1.to_vec(),
            speaker: out[2].try_extract_tensor::<f32>()?.1.to_vec(),
            features: out[3].try_extract_tensor::<f32>()?.1.to_vec(),
        };
        ensure!(
            cond.prefix.len().is_multiple_of(DIM)
                && cond.speaker.len() == 192
                && cond.features.len().is_multiple_of(80)
                && cond
                    .prefix
                    .iter()
                    .chain(&cond.speaker)
                    .chain(&cond.features)
                    .all(|s| s.is_finite()),
            "Could not extract a voice from this recording"
        );
        Ok(cond)
    }

    fn tokens(
        &mut self,
        voice: &Conditioning,
        opts: &Request,
        text: &str,
        rng: &mut fastrand::Rng,
    ) -> Result<Option<Vec<i64>>> {
        let ids = self.frontend.encode(text, &opts.language)?;
        if ids.len() > 1024 {
            return Ok(None);
        }
        let batch = if opts.cfg > 0.0 { 2 } else { 1 };
        let mut input = self.tables.prompt(voice, &ids, opts, batch);
        let mut total = input.len() / (batch * DIM);
        let mut generated = Vec::new();
        let mut seen = [false; END + 1];
        seen[START] = true;

        // GroupQueryAttention can append directly to a shared past/present buffer.
        // Keep all sixty FP16 tensors on CUDA and vary only the active mask length.
        let mut io = self.lm.create_binding()?;
        let gpu = MemoryInfo::new(
            AllocationDevice::CUDA,
            self.device,
            AllocatorType::Device,
            MemoryType::Default,
        )?;
        let alloc = Allocator::new(&self.lm, gpu)?;
        for layer in 0..30 {
            for kind in ["key", "value"] {
                let kv = Tensor::<f16>::new(&alloc, [batch, 16, total + LIMIT, 64])?;
                io.bind_input(format!("past_key_values.{layer}.{kind}"), &kv)?;
                io.bind_output(format!("present.{layer}.{kind}"), kv)?;
            }
        }
        io.bind_output_to_device("logits", &MemoryInfo::default())?;
        for step in 0..LIMIT {
            let seq = input.len() / (batch * DIM);
            io.bind_input(
                "inputs_embeds",
                &Tensor::from_array(([batch, seq, DIM], input))?,
            )?;
            io.bind_input(
                "attention_mask",
                &Tensor::from_array(([batch, total], vec![1_i64; batch * total]))?,
            )?;
            let out = self.lm.run_binding(&io)?;
            let logits = out["logits"].try_extract_tensor::<f32>()?.1;
            let last = &logits[(seq - 1) * VOCAB..];
            let token = sample(last, seq * VOCAB, &seen, opts, rng)?;
            if token == END {
                return Ok(Some(generated));
            }
            seen[token] = true;
            generated.push(token as i64);
            input = Vec::with_capacity(batch * DIM);
            for _ in 0..batch {
                self.tables.speech(&mut input, token, step + 1);
            }
            total += 1;
        }
        Ok(None)
    }

    /// None means this part exceeded a model context window. Retry as smaller parts.
    pub fn synthesize(
        &mut self,
        voice: &Conditioning,
        opts: &Request,
        text: &str,
        rng: &mut fastrand::Rng,
    ) -> Result<Option<Vec<f32>>> {
        let start = Instant::now();
        // A very short clause can sample an immediate stop. Give just that
        // clause another draw before failing the whole narration.
        let mut attempts = 0;
        let speech = loop {
            let Some(speech) = self.tokens(voice, opts, text, rng)? else {
                return Ok(None);
            };
            if speech.len() > 2 {
                break speech;
            }
            attempts += 1;
            ensure!(
                attempts < 3,
                "Model stopped early. Try another seed or a longer phrase"
            );
        };
        let lm = start.elapsed();
        let mut tokens = voice.prompt.clone();
        tokens.extend_from_slice(&speech);
        let out = self.decoder.run(ort::inputs![
            Tensor::from_array(([1, tokens.len()], tokens))?,
            Tensor::from_array(([1, 192], voice.speaker.clone()))?,
            Tensor::from_array(([1, voice.features.len() / 80, 80], voice.features.clone()))?,
        ])?;
        let samples = out[0].try_extract_tensor::<f32>()?.1;
        let len = samples.len().min((speech.len() - 1) * RATE / 25);
        ensure!(
            len > 0 && samples[..len].iter().any(|x| x.abs() > 0.001),
            "Empty audio output"
        );
        println!(
            "{} tokens in {:.2?}, waveform in {:.2?}",
            speech.len(),
            lm,
            start.elapsed() - lm
        );
        Ok(Some(samples[..len].to_vec()))
    }
}

// Min-p = 0.05. Compare in log space so we only exponentiate plausible tokens.
fn sample(
    logits: &[f32],
    stride: usize,
    seen: &[bool],
    opts: &Request,
    rng: &mut fastrand::Rng,
) -> Result<usize> {
    let mut scores = [0_f32; END + 1];
    let mut best = f32::NEG_INFINITY;
    for (i, s) in scores.iter_mut().enumerate() {
        let mut x = logits[i];
        if opts.cfg > 0. {
            x += opts.cfg * (x - logits[stride + i]);
        }
        if seen[i] {
            x = if x < 0. { x * 1.2 } else { x / 1.2 };
        }
        *s = if i == START { f32::NEG_INFINITY } else { x };
        best = best.max(*s);
    }
    ensure!(best.is_finite(), "Invalid token scores");
    let mut sum = 0.;
    for s in &mut scores {
        let x = (*s - best) / opts.temperature;
        *s = if x >= 0.05_f32.ln() { x.exp() } else { 0. };
        sum += *s;
    }
    let mut point = rng.f32() * sum;
    scores
        .iter()
        .position(|s| {
            point -= s;
            point < 0.
        })
        .or_else(|| scores.iter().rposition(|&s| s > 0.))
        .context("No speech candidates")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_request_and_bounds() {
        let mut req: Request = serde_json::from_str(r#"{"text":"Hello"}"#).unwrap();
        assert!(req.validate().is_ok());
        assert_eq!(req.voice, "default");
        assert_eq!(req.language, "en");
        req.text = "é".repeat(10_000);
        assert!(req.validate().is_ok());
        req.speed = 0.4;
        assert!(req.validate().is_err());
        req.speed = 1.;
        req.sentence_pause_ms = 3001;
        assert!(req.validate().is_err());
        req.sentence_pause_ms = 0;
        req.text = "?!".into();
        assert!(req.validate().is_err());
        assert!(serde_json::from_str::<Request>(r#"{"text":"Hi","typo":1}"#).is_err());
    }

    #[test]
    fn guidance_and_speech_vocabulary() {
        let mut rng = fastrand::Rng::with_seed(1);
        let mut logits = vec![-100.0; VOCAB * 2];
        logits[START] = 200.0;
        logits[VOCAB - 1] = 300.0;
        logits[3] = 8.0;
        logits[5] = 1.0;
        logits[VOCAB + 3] = 8.0;
        let mut opts = Request::default();
        let seen = [false; END + 1];
        assert_eq!(sample(&logits, VOCAB, &seen, &opts, &mut rng).unwrap(), 5);
        opts.cfg = 0.0;
        assert_eq!(
            sample(&logits[..VOCAB], VOCAB, &seen, &opts, &mut rng).unwrap(),
            3
        );
        assert!(sample(&[f32::NAN; VOCAB], VOCAB, &seen, &opts, &mut rng).is_err());
    }
}
