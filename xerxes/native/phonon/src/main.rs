// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

//! Offline English speech. The desktop process verifies both paths and
//! supplies one single-line sentence at a time. Stdout is binary only.
use ptts::checkpoint::{Checkpoint, ResolveOptions};
use ptts::preprocess::Lang;
use ptts::synth::{DeviceKind, Quant, SpeechOptions};
use std::io::{self, BufRead, Write};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let model = args.next().ok_or("missing checkpoint")?;
    let voice = args.next().ok_or("missing voice")?;
    let checkpoint = Checkpoint::resolve(
        model,
        ResolveOptions {
            quant: Quant::Q80,
            weights: Some("model.q8.gguf"),
        },
    )?;
    let mut tts = checkpoint
        .builder(Lang::En)
        .device(DeviceKind::Cpu)
        .build()?;
    tts.add_voice_file("selected", voice.as_ref())?;
    let session = tts.session_default(&SpeechOptions::default().voice("selected"))?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    out.write_all(&tts.sample_rate().to_le_bytes())?;
    out.flush()?;
    for line in io::stdin().lock().lines() {
        let line = line?;
        if line.len() > 4096 || line.trim().is_empty() {
            return Err("invalid utterance".into());
        }
        for frame in session.stream(&line)? {
            for samples in frame?.chunks(1920) {
                out.write_all(&(samples.len() as u32).to_le_bytes())?;
                for sample in samples {
                    out.write_all(&sample.to_le_bytes())?;
                }
                out.flush()?;
            }
        }
        out.write_all(&0u32.to_le_bytes())?;
        out.flush()?;
    }
    Ok(())
}
