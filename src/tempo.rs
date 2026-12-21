use crate::audio::RATE;

const MS: usize = RATE / 1000;
const HOP: usize = 20 * MS;
const SEARCH: usize = 10 * MS;

/// Strip quiet padding from the decoder, keeping a little room for breath
/// and unvoiced consonants. Fade edges to avoid clicks at the joins.
pub fn prepare(samples: Vec<f32>, speed: f32) -> Vec<f32> {
    // Ignore isolated low-amplitude decoder noise that would extend a pause.
    let peak = samples.iter().fold(0.0_f32, |p, s| p.max(s.abs()));
    let threshold = (peak * 0.006).powi(2);
    let voiced =
        |block: &[f32]| block.iter().map(|x| x * x).sum::<f32>() > threshold * block.len() as f32;
    let block = 5 * MS;
    let start = samples
        .chunks(block)
        .position(voiced)
        .unwrap_or(0)
        .saturating_sub(3)
        * block;
    let tail = samples
        .rchunks(block)
        .position(voiced)
        .unwrap_or(0)
        .saturating_sub(4)
        * block;
    let end = samples.len() - tail;
    let mut s = stretch(&samples[start..end], speed);
    let len = s.len();
    let fade = (5 * MS).min(len / 2);
    for i in 0..fade {
        let weight = i as f32 / fade as f32;
        s[i] *= weight;
        s[len - 1 - i] *= weight;
    }
    s
}

/// Waveform-similarity overlap-add. Advance on the requested time grid,
/// then align each incoming frame with the previous waveform before mixing.
/// This changes duration without shifting the sample rate or pitch.
fn stretch(input: &[f32], speed: f32) -> Vec<f32> {
    let length = (input.len() as f64 / speed as f64).round() as usize;
    if speed == 1.0 || input.len().min(length) < 3 * HOP {
        return input.to_vec();
    }
    let mut out = Vec::with_capacity(length);
    out.extend_from_slice(&input[..2 * HOP]);
    let weights: Vec<_> = (0..HOP)
        .map(|i| 0.5 - 0.5 * (std::f32::consts::PI * i as f32 / HOP as f32).cos())
        .collect();
    while out.len() < length {
        let pos = out.len() - HOP;
        let n = (length - pos).min(2 * HOP);
        let limit = input.len() - n;
        let expected = ((pos as f64 * speed as f64).round() as usize).min(limit);
        let overlap = &mut out[pos..];
        let offset = align(overlap, input, expected, limit);
        let frame = &input[offset..offset + n];
        for ((to, &from), &w) in overlap.iter_mut().zip(frame).zip(&weights) {
            *to += (from - *to) * w;
        }
        out.extend_from_slice(&frame[HOP..]);
    }
    out
}

fn align(prev: &[f32], input: &[f32], expected: usize, limit: usize) -> usize {
    // A coarse search followed by sample-accurate refinement. The energy
    // of prev is constant across candidates, so omit it from the score.
    let score = |i: usize| {
        let mut dot = 0.0;
        let mut power = 1e-9_f32;
        for j in (0..HOP).step_by(3) {
            let x = input[i + j];
            dot += prev[j] * x;
            power += x * x;
        }
        dot / power.sqrt()
    };
    let mut best = expected;
    let mut max = score(best);
    for radius in [SEARCH, 3] {
        let stride = if radius == SEARCH { 3 } else { 1 };
        let range = best.saturating_sub(radius)..=(best + radius).min(limit);
        for i in range.step_by(stride) {
            let value = score(i);
            if value > max {
                best = i;
                max = value;
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn changes_duration_and_preserves_pitch() {
        let tone: Vec<_> = (0..RATE)
            .map(|i| (std::f32::consts::TAU * 220. * i as f32 / RATE as f32).sin())
            .collect();
        assert_eq!(stretch(&tone, 1.0), tone);
        for speed in [0.65, 0.9, 1.25, 1.5] {
            let out = stretch(&tone, speed);
            assert!((out.len() as f32 - RATE as f32 / speed).abs() < 1.);
            let cycles = out.windows(2).filter(|w| w[0] <= 0. && w[1] > 0.).count();
            let hz = cycles as f32 * RATE as f32 / out.len() as f32;
            assert!((hz - 220.).abs() < 2., "pitch was {hz}");
        }
    }

    #[test]
    fn trims_edges_but_preserves_internal_silence() {
        let mut input = vec![0.; RATE];
        input[100 * MS..200 * MS].fill(0.1);
        input[400 * MS..500 * MS].fill(0.1);
        assert_eq!(prepare(input, 1.).len(), 435 * MS);
    }
}
