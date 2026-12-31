// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

//! Private dictation helper. Reads 16 kHz mono 16-bit PCM from stdin and writes one JSON row per line,
//! `{"text": string, "final": boolean}`. Final rows append; any other row replaces the text not final yet.
//! A row with `"restart": true` drops all earlier text: the language was corrected and the recording is read again.
//! It reads the model files it is given. It never opens the network or writes a file.
//!
//! usage: xerxes-tinyasr stream|transcribe <silero_vad.onnx> <tinylid.bin> <language>=<model.tzf>...
//!
//! With one language there is nothing to choose. With several, the detector picks the one that is spoken. When the
//! speech is clearly in none of them, the helper stops with `language:<code>` on stderr.

use std::io::{Read, Write};
use tinyasr::lid;
use tinyasr::{DEFAULT_BEAM, Event, Models, Options, Session, Transcription, Word};

/// Five minutes and one second, the longest recording the app sends.
const MAX_BYTES: usize = 16_000 * 2 * 301;
/// Speech heard before the first choice of language. Measured on 763 recordings: 99% right here, 100% at the end.
const FIRST_CHOICE: usize = 16_000 * 3 / 2;
/// The choice is checked again when this much has been recorded, and once more at the end.
const CHECKS: [usize; 2] = [16_000 * 3, 16_000 * 6];
/// New audio between two looks for enough speech.
const LOOK_EVERY: usize = 16_000 / 4;
/// The detector uses at most the first 30 seconds of speech, so a minute of sound is enough.
const LISTEN: usize = 16_000 * 60;
/// Speech and certainty needed to say that the recording is in a language that is not installed.
const REFUSE_SPEECH: usize = 16_000 * 4;
const REFUSE: f32 = 0.9;
const RESTART: &str = "{\"text\":\"\",\"final\":false,\"restart\":true}\n";

type Failure = Box<dyn std::error::Error>;

fn append(text: &mut String, words: &[Word]) {
    for word in words {
        if !word.join {
            text.push(' ');
        }
        text.push_str(&word.text);
    }
}

fn row(text: &str, last: bool) -> String {
    let mut out = String::from("{\"text\":\"");
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push_str(if last { "\",\"final\":true}\n" } else { "\",\"final\":false}\n" });
    out
}

/// Rows for one batch of events. Only the newest unfinished text matters, so earlier ones are skipped.
fn rows(events: &[Event]) -> String {
    let (mut out, mut open) = (String::new(), None);
    for event in events {
        let mut text = String::new();
        match event {
            Event::Commit(words) => {
                append(&mut text, words);
                out.push_str(&row(&text, true));
                open = None;
            }
            Event::Partial { open: sure, tail } => {
                append(&mut text, sure);
                append(&mut text, tail);
                open = Some(text);
            }
            Event::Replace(_) | Event::Eou { .. } => {} // Replace needs the paragraph model, which is never loaded.
        }
    }
    if let Some(text) = open {
        out.push_str(&row(&text, false));
    }
    out
}

/// Turns pipe reads, which can split a sample, into whole samples.
#[derive(Default)]
struct Pcm {
    odd: Option<u8>,
    received: usize,
}

impl Pcm {
    fn samples(&mut self, bytes: &[u8]) -> Result<Vec<f32>, Failure> {
        self.received += bytes.len();
        if self.received > MAX_BYTES {
            return Err("The recording is too long.".into());
        }
        let all: Vec<u8> = self.odd.take().into_iter().chain(bytes.iter().copied()).collect();
        let pairs = all.chunks_exact(2);
        self.odd = pairs.remainder().first().copied();
        Ok(pairs.map(|s| f32::from(i16::from_le_bytes([s[0], s[1]])) / 32768.0).collect())
    }

    fn end(&self) -> Result<(), Failure> {
        if self.received == 0 || self.odd.is_some() { Err("The recording is incomplete.".into()) } else { Ok(()) }
    }
}

/// The languages to choose from, each with the file that recognizes it.
struct Languages {
    vad: String,
    files: Vec<(String, String)>,
    detector: Option<lid::Model>,
}

impl Languages {
    fn load(vad: &str, detector: &str, entries: &[String]) -> Result<Self, Failure> {
        let files = entries
            .iter()
            .map(|entry| entry.split_once('=').map(|(code, file)| (code.to_string(), file.to_string())).ok_or("Unknown speech model."))
            .collect::<Result<Vec<_>, _>>()?;
        let detector = if files.len() > 1 {
            let mut model = lid::Model::from_bytes(&std::fs::read(detector)?)?;
            model.set_vad(&std::fs::read(vad)?)?;
            model.set_threads(2);
            Some(model)
        } else {
            None
        };
        Ok(Self { vad: vad.into(), files, detector })
    }

    /// The models for one language. A recording has one helper process, so they live as long as it does.
    fn models(&self, index: usize) -> Result<&'static Models, Failure> {
        let mut models = Models::load_file(&self.files[index].1, &self.vad)?;
        // More threads than this make no recognition faster.
        models.set_threads(std::thread::available_parallelism().map_or(1, |n| n.get().div_ceil(2).min(4)));
        Ok(Box::leak(Box::new(models)))
    }

    fn speech(&self, audio: &[f32]) -> usize {
        let ranges = self.detector.as_ref().and_then(|d| d.speech_ranges(audio)).unwrap_or_default();
        ranges.iter().map(|(start, end)| end - start).sum()
    }

    /// Which language is spoken. None when no speech was heard.
    fn choose(&self, audio: &[f32]) -> Option<usize> {
        let Some(detector) = &self.detector else { return Some(0) };
        let codes: Vec<&str> = self.files.iter().map(|(code, _)| code.as_str()).collect();
        let (code, _) = detector.detect(audio, &codes)?;
        codes.iter().position(|known| *known == code)
    }

    /// The final choice, or an error naming a language that is clearly spoken but not among them.
    fn settle(&self, audio: &[f32]) -> Result<usize, Failure> {
        if let Some(detector) = &self.detector {
            if self.speech(audio) >= REFUSE_SPEECH {
                if let Some((heard, sure)) = detector.detect(audio, &[]) {
                    let known = self.files.iter().any(|(code, _)| code.split('-').next() == heard.split('-').next());
                    if sure >= REFUSE && !known && heard != "other" {
                        return Err(format!("language:{heard}").into());
                    }
                }
            }
        }
        // Without speech the recognizer finds no words either, so any of them will do.
        Ok(self.choose(audio).unwrap_or(0))
    }
}

/// The recording so far, and where its speech begins: a long silence before it would hide the speech.
#[derive(Default)]
struct Heard {
    audio: Vec<f32>,
    from: usize,
}

impl Heard {
    fn speech(&self) -> &[f32] {
        &self.audio[self.from..self.audio.len().min(self.from + LISTEN)]
    }

    fn skip_silence(&mut self) {
        self.from = self.from.max(self.audio.len().saturating_sub(16_000));
    }
}

fn whole(models: &Models, language: &str, audio: &[f32]) -> Result<String, Failure> {
    let mut recording = Transcription::new(models, language, DEFAULT_BEAM)?;
    recording.push(audio);
    recording.finish();
    let mut text = String::new();
    for word in recording {
        append(&mut text, &word);
    }
    Ok(row(&text, true))
}

fn run() -> Result<(), Failure> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [mode, vad, detector, entries @ ..] = args.as_slice() else { return Err("Unknown speech operation.".into()) };
    if (mode != "stream" && mode != "transcribe") || entries.is_empty() {
        return Err("Unknown speech operation.".into());
    }
    let languages = Languages::load(vad, detector, entries)?;
    let several = languages.files.len() > 1;
    let (mut input, mut output, mut block, mut pcm) = (std::io::stdin().lock(), std::io::stdout().lock(), vec![0; 32_000], Pcm::default());
    let (mut heard, mut looked, mut checks) = (Heard::default(), 0, CHECKS.iter().peekable());
    let mut live: Option<(usize, Session)> = None;
    let start = |index: usize| -> Result<(usize, Session), Failure> {
        Ok((index, Session::new(languages.models(index)?, &languages.files[index].0, Options::default())?))
    };
    if mode == "stream" && !several {
        live = Some(start(0)?);
    }
    loop {
        let count = input.read(&mut block)?;
        if count == 0 {
            break;
        }
        let samples = pcm.samples(&block[..count])?;
        if several || mode == "transcribe" {
            heard.audio.extend_from_slice(&samples);
        }
        if mode == "transcribe" {
            continue;
        }
        let mut rest = samples.as_slice();
        if several {
            let due = match &live {
                None if heard.audio.len() - looked < LOOK_EVERY => false,
                None => {
                    looked = heard.audio.len();
                    let speech = languages.speech(heard.speech());
                    if speech == 0 {
                        heard.skip_silence();
                    }
                    speech >= FIRST_CHOICE
                }
                Some(_) => checks.next_if(|at| heard.audio.len() - heard.from >= **at).is_some(),
            };
            let choice = if due { languages.choose(heard.speech()) } else { None };
            if let Some(index) = choice.filter(|index| live.as_ref().is_none_or(|(current, _)| current != index)) {
                if live.is_some() {
                    output.write_all(RESTART.as_bytes())?;
                }
                live = Some(start(index)?);
                rest = &heard.audio;
            }
        }
        if let Some((_, session)) = &mut live {
            output.write_all(rows(&session.push(rest)).as_bytes())?;
            output.flush()?;
        }
    }
    pcm.end()?;
    let settled = if several { languages.settle(heard.speech())? } else { 0 };
    match live {
        Some((index, mut session)) if index == settled => output.write_all(rows(&session.finish()).as_bytes())?,
        started => {
            if started.is_some() {
                output.write_all(RESTART.as_bytes())?;
            }
            output.write_all(whole(languages.models(settled)?, &languages.files[settled].0, &heard.audio)?.as_bytes())?;
        }
    }
    output.flush()?;
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprint!("{error}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(text: &str, join: bool) -> Word {
        Word { text: text.into(), start: 0.0, end: 0.0, join }
    }

    #[test]
    fn rows_append_finals_and_keep_only_the_newest_open_text() {
        let events = [
            Event::Partial { open: vec![word("old", false)], tail: vec![] },
            Event::Commit(vec![word("Say", false), word("\"hi\"\n", false)]),
            Event::Eou { at: 1.0, p: 0.9 },
            Event::Partial { open: vec![word("你", false)], tail: vec![word("好", true)] },
        ];
        assert_eq!(rows(&events), "{\"text\":\" Say \\\"hi\\\"\\u000a\",\"final\":true}\n{\"text\":\" 你好\",\"final\":false}\n");
        assert_eq!(rows(&[]), "");
    }

    #[test]
    fn a_sample_split_between_reads_survives_and_a_half_sample_at_the_end_is_refused() {
        let mut pcm = Pcm::default();
        assert!(pcm.end().is_err());
        assert_eq!(pcm.samples(&[0]).unwrap(), Vec::<f32>::new());
        assert!(pcm.end().is_err());
        assert_eq!(pcm.samples(&[0x40, 0, 0xc0]).unwrap(), vec![0.5, -0.5]);
        assert!(pcm.end().is_ok());
        assert!(pcm.samples(&vec![0; MAX_BYTES]).is_err());
    }

    #[test]
    fn a_long_silence_is_skipped_but_kept_in_the_recording() {
        let mut heard = Heard { audio: vec![0.0; 16_000 * 90], from: 0 };
        assert_eq!(heard.speech().len(), LISTEN);
        heard.skip_silence();
        heard.audio.extend([0.5; 100]);
        assert_eq!(heard.speech().len(), 16_100);
        assert_eq!(heard.audio.len(), 16_000 * 90 + 100);
    }

    #[test]
    fn one_language_needs_no_detector_and_a_bad_entry_is_refused() {
        let one = Languages::load("vad", "/missing", &["zh-Hans=/models/a=b.tzf".into()]).unwrap();
        assert_eq!(one.files, [("zh-Hans".to_string(), "/models/a=b.tzf".to_string())]);
        assert_eq!(one.settle(&[]).unwrap(), 0);
        assert!(Languages::load("vad", "/missing", &["en".into()]).is_err());
        assert!(Languages::load("vad", "/missing", &["en=a".into(), "fa=b".into()]).is_err());
    }
}
