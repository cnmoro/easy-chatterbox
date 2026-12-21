use anyhow::{Context, Result, bail, ensure};
use rubato::{FftFixedInOut, Resampler};
use std::io::{Cursor, Seek, Write};
use symphonia::core::{
    audio::SampleBuffer, codecs::DecoderOptions, errors::Error, formats::FormatOptions,
    io::MediaSourceStream, meta::MetadataOptions, probe::Hint,
};

pub const RATE: usize = 24_000;

// Decode from an in-memory upload. No user paths, shell commands or external codecs.
pub fn decode(bytes: Vec<u8>) -> Result<Vec<f32>> {
    let src = MediaSourceStream::new(Box::new(Cursor::new(bytes)), Default::default());
    let mut reader = symphonia::default::get_probe()
        .format(
            &Hint::new(),
            src,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .context("Unsupported audio. Try WAV, MP3, FLAC, Ogg Vorbis or AAC in M4A.")?
        .format;
    let track = reader.default_track().context("No audio track")?;
    let id = track.id;
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .context("Unsupported audio codec")?;
    let mut audio = Vec::new();
    let mut rate = 0;
    loop {
        let packet = match reader.next_packet() {
            Err(Error::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            other => other?,
        };
        if packet.track_id() != id {
            continue;
        }
        let buf = decoder.decode(&packet)?;
        let spec = *buf.spec();
        let channels = spec.channels.count();
        ensure!(
            (1..=8).contains(&channels) && (8000..=192000).contains(&spec.rate),
            "Unsupported channel count or sample rate"
        );
        ensure!(
            rate == 0 || rate == spec.rate as usize,
            "Audio sample rate changes mid-recording"
        );
        rate = spec.rate as usize;
        ensure!(
            audio.len() + buf.frames() <= 60 * rate,
            "Reference exceeds 60 seconds"
        );
        let mut samples = SampleBuffer::<f32>::new(buf.frames() as u64, spec);
        samples.copy_interleaved_ref(buf);
        audio.extend(
            samples
                .samples()
                .chunks_exact(channels)
                .map(|frame| frame.iter().sum::<f32>() / channels as f32),
        );
    }
    ensure!(
        rate > 0 && audio.len() >= 3 * rate,
        "Reference must contain at least 3 seconds of audio"
    );
    ensure!(audio.iter().all(|v| v.is_finite()), "Invalid samples");
    let mut audio = resample(audio, rate)?;
    let peak = audio.iter().fold(0_f32, |acc, x| acc.max(x.abs()));
    ensure!(peak >= 0.002, "Reference is silent or too quiet");
    for s in &mut audio {
        *s *= 0.94 / peak;
    }
    Ok(audio)
}

fn resample(audio: Vec<f32>, rate: usize) -> Result<Vec<f32>> {
    if rate == RATE {
        return Ok(audio);
    }
    let mut resampler = FftFixedInOut::<f32>::new(rate, RATE, 1024, 1)?;
    let mut output = Vec::new();
    let length = audio.len() * RATE / rate;
    let delay = resampler.output_delay();
    for chunk in audio.chunks(resampler.input_frames_next()) {
        output.extend_from_slice(&resampler.process_partial(Some(&[chunk]), None)?[0]);
    }
    while output.len() < length + delay {
        output.extend_from_slice(&resampler.process_partial::<&[f32]>(None, None)?[0]);
    }
    Ok(output[delay..delay + length].to_vec())
}

pub fn writer<W: Write + Seek>(out: W) -> Result<hound::WavWriter<W>> {
    Ok(hound::WavWriter::new(
        out,
        hound::WavSpec {
            channels: 1,
            sample_rate: RATE as u32,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        },
    )?)
}

pub fn append<W: Write + Seek>(
    writer: &mut hound::WavWriter<W>,
    samples: &[f32],
    pause_ms: u32,
) -> Result<()> {
    if samples.is_empty() || !samples.iter().all(|x| x.is_finite()) {
        bail!("Invalid waveform");
    }
    let silence = pause_ms as usize * RATE / 1000;
    ensure!(
        writer.len() as usize + silence + samples.len() <= (u32::MAX as usize - 36) / 2,
        "Audio exceeds the 4 GiB RIFF/WAV format limit"
    );
    for _ in 0..silence {
        writer.write_sample(0i16)?;
    }
    let gain = 32767.0 / samples.iter().fold(1_f32, |peak, s| peak.max(s.abs()));
    for &s in samples {
        writer.write_sample((s * gain).round() as i16)?;
    }
    Ok(())
}

pub fn wav(samples: &[f32]) -> Result<Vec<u8>> {
    let mut out = Cursor::new(Vec::with_capacity(44 + samples.len() * 2));
    let mut writer = writer(&mut out)?;
    append(&mut writer, samples, 0)?;
    writer.finalize()?;
    Ok(out.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn audio_limits() {
        assert!(decode(vec![0; 256]).is_err());
        assert!(decode(wav(&vec![0.0; RATE * 4]).unwrap()).is_err());
        assert!(decode(wav(&vec![0.5; RATE * 2]).unwrap()).is_err());
        assert_eq!(
            decode(wav(&vec![0.1; RATE * 4]).unwrap()).unwrap().len(),
            4 * RATE
        );
        assert_eq!(resample(vec![0.1; 44100], 44100).unwrap().len(), RATE);
        assert!(wav(&[f32::NAN]).is_err());
    }
}
