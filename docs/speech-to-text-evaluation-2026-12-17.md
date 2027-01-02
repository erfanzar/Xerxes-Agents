# Speech-to-text evaluation (2026-12-17)

Why Xerxes voice transcripts come out garbled, what to use instead, and how to wire it in. All
measurements are local and cost $0. The models were downloaded from Hugging Face into the gitignored
`tmp-files/stt-bench/`.

> **Update, 2027-01-01:** Moonshine has been removed. Desktop live voice, phone calls and phone
> dictation now use Built-In ASR. The rest of this page records what was measured and recommended on
> 2026-12-17 and does not describe the current engines.

## Recommendation

1. **Switch the live voice overlay from Moonshine to Parakeet Unified English 0.6B**, behind a setting.
   Keep Moonshine as the default until real-voice results confirm the change. Xerxes already pins,
   verifies and runs this model for composer dictation through `transcribe-cpp` on Metal. It is also
   the default model in Hex, the open-source dictation app the owner remembered. On the overlay's own
   clip segmentation it roughly halves the word error rate (14.4% → 7.6% clean, 19.6% → 9.9% noisy).
   It recognizes 74 of 95 owner terms instead of 56, runs at about 40–47 ms per clip, and never
   invented text from silence or noise. It adds no new license and no new download for an owner who
   already has the dictation model.
2. **Loosen end-call matching now, whatever the engine.** Every one of the owner's real end-call
   attempts ("Dead. called.", "Then call.", "They call.", "And finish the call") went to the agent as a
   message. The rule measured below ends the call on all of them. It raises end/mute recognition from
   63% to 80% of benchmark transcripts with zero false triggers in 5,330 other transcripts.
3. **Offer Whisper large-v3-turbo with a vocabulary list as an opt-in "most accurate" engine**, but only
   with the guards listed in the integration plan. It was the most accurate engine (2.0% clean, 4.1%
   noisy) and the only engine that wrote "Qwen" every time (30 of 30 clips). However, it is 4–8×
   slower than Parakeet, and on speech-free audio it invents text, including vocabulary words such as
   "End" and "Xerxes".
4. **Do not ship Qwen3-ASR with a vocabulary list.** On silence it outputs the vocabulary list itself as
   the transcript. With a 36-term list it also did this on real clips.

## What runs today

| Surface | Engine and model | Audio in | Endpointing | Post-processing |
|---|---|---|---|---|
| Live voice overlay (orb, hands-free calls) | Moonshine streaming small, q8 ONNX (`Workmind/moonshine-streaming-small-ONNX`, ~166 MB), transformers.js 3.8.1 on single-threaded WASM in a web worker (`mobile/voice/call/worker.ts:46-50`, started at `desktop/renderer/LiveVoice.tsx:427`) | `getUserMedia` mono with echo cancellation, noise suppression and auto gain (`mobile/voice/liveCapture.ts:35`), resampled to 16 kHz | Silero VAD v5 in its own WASM worker. `VadSegmenter(0.096, 0.96 s, continuous)` (`mobile/voice/call/engine.ts:140`) cuts a clip after 416 ms of quiet and ends the turn at 960 ms. Each clip is transcribed alone and joined by `joinTranscript` | `voiceControl` (end, mute) on the raw text, then the Settings dictionary (`cleanTranscript`) before sending |
| Composer dictation | Default on a Mac: Apple SpeechAnalyzer `SpeechTranscriber` through the bundled `xerxes-speech` helper (`AppleSpeech.swift`). Options: Parakeet Unified English 0.6B Q8 GGUF through `transcribe-cpp` 0.6.0 (`speechWorker.ts`, `localSpeech.ts`, pinned in `speechModel.ts`), or an OpenAI-compatible provider | `getUserMedia` mono, 16 kHz Int16 PCM over IPC | Energy trim (`audibleRange`), live preview stream | `cleanTranscript` |
| Wake word ("Artemis", "Xerxes") | Always Apple `SpeechTranscriber` (`desktop/main.ts:817-820`) | Same capture as the overlay | Energy gate plus `VadSegmenter(0.5, 0.416)` in `wakeWord.ts`, clips up to 4 s | `wakeWordIn` spelling variants |

The overlay is the only surface that uses Moonshine on the desktop. It reuses the phone call stack.

## Why recent transcripts were garbled

- **The weakest model sits where the owner talks most.** The owner's call messages were stored with
  `source: "voice"`, so they came from the overlay. Moonshine small had the highest error rate of every
  engine tested and missed 41% of the owner's terms.
- **Almost no engine knows "Qwen" without help.** Without biasing, Moonshine, both Parakeet models,
  Whisper, Cohere and Apple wrote "Quinn", "Quen" or "quinfor" on all 30 Qwen clips. Qwen3-ASR got it
  right on about half (13–15 of 30). With a vocabulary list, Whisper got 30 of 30 and Qwen3-ASR 26–28.
  Apple `DictationTranscriber` with `contextualStrings` got 11–18 of 30–60. The overlay pipeline has no
  vocabulary input at all. The "Kiva in 2020 than four" message was stored in the Xerxes thread, but its `source`
  could not be confirmed because that event log has since rotated. No original audio was kept, so it
  cannot be replayed.
- **"End" and "and" sound alike, and the command matcher is exact.** For "End call", every engine
  sometimes returned "And call", "End coal", "And cool" or just "Call". The strict `voiceControl`
  rejects all of these. The working-tree matcher (uncommitted edits to `desktop/wake.ts` from another
  session) already accepts "buy" and "by" for "bye", and "and the call". It still returns nothing for
  "Dead. called.", "Then call.", "They call.", "And finish the call" and "Okay, fine. Thank you. And the
  call.", so each of these went to the agent.
- **Clip splitting is a minor factor.** "Dead. called." is the shape of two clips joined. On the 20
  recordings the VAD actually split (both conditions), split and whole-clip WER differed by at most
  3.3 points for Parakeet, Whisper and Moonshine, and splitting was sometimes the more accurate side.
  Only Qwen3-ASR lost clearly from splitting (19.2% vs 12.5%).
  Endpoint tuning is not where the accuracy is.

## Benchmark

**Method.** 20 sentences built from the owner's terms (Xerxes, Artemis, Qwen, LM Studio, Hermes,
ffmpeg, Hinge, MCP, Hex) and call controls. Each was spoken by 5 macOS `say` voices (US, UK, AU, IN, IE).
That gives 100 clips at 16 kHz, plus a copy with white noise at 15 dB SNR.

- **Segmentation.** Clips were cut by the overlay's real Silero VAD and `VadSegmenter`, then joined with
  the overlay's `joinTranscript`.
- **Scoring.** The repo's own `voiceControl`, `wakeWordIn` and `voiceIntent` ran on every transcript.
- **Hardware.** Apple M5 Max, macOS 27.3. `transcribe-cpp` 0.6.0 ran on Metal under Electron 44's Node.

Results, segmented as in the overlay (clean / noisy):

| Engine | WER | Owner terms (clean, of 95) | End/mute (clean, of 35) | Wake word (clean, of 10) | Text invented on 7 speech-free clips | p50 per clip |
|---|---|---|---|---|---|---|
| Moonshine small q8 (overlay today) | 14.4% / 19.6% | 56 | 22 | 6 | 1 ("You") | 79 ms¹ |
| Apple SpeechTranscriber (dictation and wake today) | 11.4% / 14.4% (whole clip 9.5% / 13.3%) | 58 | 26 | 8 | 0 | 116 ms² |
| Apple DictationTranscriber + `contextualStrings` | 12.1% / 16.4% | 62 | 26 | 5 | 0 | 201 ms² |
| Parakeet TDT v3 Q8 | 10.3% / 11.9% | 62 | 23 | 5 | 0 | 41 ms |
| **Parakeet Unified en 0.6B Q8** | **7.6% / 9.9%** | 74 | 25 | 9 | **0** | **47 ms** |
| Parakeet Unified + vocabulary | 6.8% / 9.2% | 76 | 25 | 9 | 0 | 39 ms |
| Cohere Transcribe 2 nano Q8 | 6.1% / 7.4% | 73 | 28 | 9 | 1 (full sentence) | 36 ms |
| Whisper large-v3-turbo Q8 | 7.2% / 8.1% | 68 | 27 | 9 | 7 | 286 ms |
| **Whisper turbo + 12-term vocabulary** | **2.0% / 4.1%** | **91** | **30** | 9 | 7 (incl. "End", "Xerxes") | 181 ms |
| Whisper turbo + 36-term vocabulary | 2.0% / 4.0% | 91 | 30 | 9 | 7 | 344 ms |
| Qwen3-ASR 0.6B Q8 + 12-term vocabulary | 4.7% / 5.4% | 87 | 27 | 8 | 7 (prints the list) | 43 ms |
| Qwen3-ASR + 36-term vocabulary | 16.0% / 23.2% | 90 | 27 | 9 | 7 (prints the list) | 94 ms |

¹ Measured with onnxruntime-node on one CPU thread. The app runs it on single-threaded WASM, which is
likely slower (not measured). ² Includes launching the helper process for each request, as the app does.

**Other findings**

- **The VAD gate protects every engine.** Through the overlay's Silero gate, none of the 7 speech-free
  clips (silence, white noise and rumble at several levels, a click burst) produced a clip, so no engine
  saw them. The invented-text column above is the risk without that gate, for example in the composer's
  whole-recording fallback.
- **Vocabulary side effects.**
  - Whisper with a vocabulary list inserted listed terms that were not said 5 times on segmented clips, e.g. "End Codex",
    "Hinge up".
  - Qwen3-ASR turned "Artemis" into "Xerxes" (the wrong wake name).
  - With 24 untested distractor terms added, Parakeet and Whisper inserted none. Qwen3-ASR inserted 144.
- **Apple `contextualStrings` changed nothing on `SpeechTranscriber`**, the module Xerxes uses. It does
  work on `DictationTranscriber` ("Quinn 4B" became "Qwen 4B"). That module is worse overall, and with
  the `.shortDictation` preset it never marks results final.
- **Cold start.** Parakeet Unified's first load took 4.3 s (Metal shaders and page cache). Later loads
  took about 150 ms.

**Limits.**

- **Synthetic voices only.** The owner's voice, microphone, room and Chromium's echo-cancellation path
  were not tested, so engines within about 2 points of each other could swap places on real speech.
- **Small sample.** 100 clips per condition, and only 10 wake-word clips.
- **Favorable vocabulary list.** The 12-term list is exactly the tested terms. The 36-term run checks
  this only partly.
- **Synthetic noise.** White noise only, with no speaker echo from playback.

## Candidates, sizes and licenses

| Candidate | Pinned file | Size (Q8 / Q4_K_M) | Bias input | License | Verdict |
|---|---|---|---|---|---|
| Parakeet Unified en 0.6B | `handy-computer/parakeet-unified-en-0.6b-gguf`, already pinned with SHA-256 in `speechModel.ts` | 731 MB / 477 MB | `vocabulary` (small gain) | NVIDIA Open Model License | **Use.** Already downloaded on request for dictation |
| Whisper large-v3-turbo | `handy-computer/whisper-large-v3-turbo-gguf` @ `18ada752…`, Q8_0 SHA-256 `257aa7ec…0220` | 886 MB / 536 MB | `vocabulary`, initial prompt | MIT | Opt-in, with guards |
| Cohere Transcribe 2 nano | `handy-computer/cohere-transcribe-2.0-nano-gguf` @ `e964315c…`, Q8_0 SHA-256 `2afb16bc…89` | 528 MB / 335 MB | none | Apache-2.0 | Best unbiased result. Try it on real speech |
| Parakeet TDT v3 | `handy-computer/parakeet-tdt-0.6b-v3-gguf` @ `d8d8c32c…` | 740 MB / 485 MB | `vocabulary` | CC-BY-4.0 | Only if languages other than English matter |
| Qwen3-ASR 0.6B | `handy-computer/Qwen3-ASR-0.6B-gguf` @ `7e7c69a5…` | 850 MB / 590 MB | `vocabulary`, context prompt | Apache-2.0 | **No.** Prints the vocabulary as the transcript |
| Apple SpeechAnalyzer | macOS 26+ system asset | OS-managed | `contextualStrings` (works on `DictationTranscriber` only) | System framework | Keep as the default. Do not invest further |
| FluidAudio Parakeet (CoreML/ANE) | `FluidInference/parakeet-tdt-0.6b-v3-coreml` | ~480 MB | CTC keyword boosting | Apache-2.0 code, CC-BY-4.0 model | Not now. Needs a new Swift helper, and `transcribe-cpp` already runs Parakeet at ~40 ms per clip |

**NVIDIA Open Model License.** It permits commercial use, so it is not a stop condition. Its conditions:

- Rights terminate if you bypass the model's guardrails or bring an IP suit.
- You indemnify NVIDIA.
- Use must follow NVIDIA's Trustworthy AI terms.
- Bundling the model would require shipping the agreement and the notice "Licensed by NVIDIA
  Corporation under the NVIDIA Open Model License".

Xerxes downloads the model at the user's request instead of bundling it. The research agent's
inference is that the redistribution clause therefore likely does not apply. Have the owner confirm
this. `FluidInference/parakeet-unified-en-0.6b-coreml` is labeled CC-BY-4.0, which conflicts with its
NVIDIA base model.

**Avoid.**

- Granite Speech 5.0 turboctc-nc (CC-BY-NC-SA-4.0).
- Canary-1B (CC-BY-NC-4.0).
- Moonshine's models for languages other than English (Moonshine Community License: registration
  required, US$1M revenue cap).

**Hex.**

- `kitlangton/Hex` (MIT, Swift) is archived. It used FluidAudio Parakeet TDT v3 and WhisperKit, with
  word replacement and removal as post-processing, and push-to-talk without a VAD.
- Its successor `anomalyco/hex` (MIT, Rust) runs its models through a patched fork of `transcribe.cpp` 0.6.0. On English
  systems it defaults to Parakeet Unified English. Whisper and Qwen3-ASR read its vocabulary list; for
  Parakeet that is a Labs option backed by its own `transcribe.cpp` patches.
- Handy (`cjpais/Handy`, MIT) uses the same `transcribe-cpp` 0.6.0.
- **Takeaway.** Xerxes already ships Hex's engine and default model, but only for composer dictation.
  Reusing Hex's approach means routing the overlay to that engine. No Hex code needs to be copied.

## Cheap wins

**Loose end-call matching.** Apply this only when strict `voiceControl` fails and the whole utterance
is at most 8 words. The steps:

1. Strip leading acknowledgements and retry `voiceControl`.
2. Drop one leading "and", "then" or "so" and retry.
3. Accept a short "end call" as heard:

```ts
const LEAD = /^(?:(?:hey|hi|ok|okay|alright|all right|right|so|well|please|thanks|thank you|fine|good|great|cool|perfect|got it|i guess|uh+|um+|erm+|hmm+|xerxes|artemis) )+/u
const SHORT_END = /^(?:end|and|n|in|an|dead|then|they)(?: (?:the|this|a))? (?:call|called|calls|coal|cool|cole|kohl|goal|poll|cold|recall)$/u
```

Measured results:

| Measure | Strict matcher | Loose rule |
|---|---|---|
| End/mute benchmark transcripts recognized, all engines | 1,802 of 2,870 | 2,300 of 2,870 |
| Moonshine | 82 of 140 | 112 of 140 |
| Parakeet Unified | 94 of 140 | 120 of 140 |
| False triggers in 5,330 non-command transcripts | 0 | 0 |
| The owner's 5 logged end-call attempts, plus 1 ambiguous | 0 | 5 + 1 |

The rule did not trigger on "Send the summary to Sam and call", "Then call it a day" or "And then call
the tests again". Known residual risk: a standalone "And cool." or "Then call." ends the call. Also
treat "Okay, I guess, and recall." as ambiguous: it matches, but it may not have been an end attempt.

**Dictionary.** Add `quen = Qwen`, `ffm peg = ffmpeg` and `m cp = MCP` to `defaultNames`
(`desktop/renderer/speechText.ts`). Apply `cleanTranscript` before `voiceControl` in `LiveVoice.tsx`,
so that dictionary fixes such as "zerk sees = Xerxes" also reach command matching.

**Vocabulary biasing.** Biasing helps Whisper a lot. It helps Parakeet a little, and on Parakeet and
Whisper the 36-term list caused no distractor insertions. Feed it the dictionary's written terms, up to
100.

**Endpointing.** The data does not support changing it, so leave it alone.

## Integration plan

1. **Command matching and dictionary (hours, any engine).** Extend `voiceControl` in
   `desktop/wake.ts` with the rule above. Add the owner's real utterances and the adversarial negatives
   to `xerxes/test/desktopVoiceControl.test.ts`. `wake.ts` currently has uncommitted edits from
   another session, so land those first.
2. **Parakeet for the overlay, behind a setting (1–2 days).**
   - **Preference.** Add `liveEngine?: 'moonshine' | 'parakeet'` to `VoicePreferences` (`voiceInput.ts`),
     defaulting to `moonshine`, with a row in `VoiceSettings.tsx` that reuses `SpeechModelRow`.
   - **Main process.** Add a `desktop:voice` action `call-transcribe` in `main.ts`. Accept it only from
     `voiceCall?.owner === id`, cap it at 30 s of PCM, and route it to `localSpeech.transcribe(bytes)`.
     Register it in `bridgeApi.ts:52`, and in `vscode/panelHost.ts` or behind an optional check.
   - **Vocabulary.** Extend the `transcribe` request in `localSpeech.ts` and `speechWorker.ts` with an
     optional, validated `vocabulary`. Pass it only when `model.supports('vocabulary')`.
   - **Overlay wiring.** In the `models()` callback of `LiveVoice.tsx`, override `transcribe` to call
     `call-transcribe`. Keep Silero, `VadSegmenter`, `joinTranscript`, Kokoro and Phonon unchanged. Add
     a load flag so the call worker skips loading Moonshine, which saves ~166 MB.
   - **Warm-up.** Call `localSpeech.prepare()` during `call-prepare`, so the first clip does not wait
     out the 4.3 s cold load.
   - **Missing model.** If the model is not downloaded, refuse to start with "Download the Parakeet
     model in Settings → Voice", or fall back to Moonshine with a visible notice (the overlay's existing
     "never hide a degraded voice" rule).
   - **Tests.** `desktopLiveVoice`, `desktopLocalSpeech`, `desktopVoiceOptions`, `desktopVoiceControl`.
3. **Wake word on Parakeet when its model is ready** (`main.ts:817-820`). Sent whole, as the wake path
   does, Parakeet Unified caught 9 of 10 clean and 8 of 10 noisy wake clips; the stock Apple helper caught
   7 and 7. Treat this as tentative given the sample size.
4. **Opt-in Whisper turbo.** Add a second pinned `SpeechModelFile`. Take the exact byte size from the
   Hugging Face API when implementing; only the rounded 886 MB was recorded here. Guards:
   - Send it only VAD-gated clips. Never use it for the wake word or for the whole-recording fallback.
   - Drop a transcript that is only a vocabulary term, or a known filler hallucination ("you",
     "thank you", "so"), when the clip has little voiced audio.
5. **Before changing any default**, record about 30 real utterances from the owner (the call debug
   capture can save `xerxes-utterance.wav`). Rerun the harness on them, and include Cohere Transcribe 2
   nano.
6. **Later.** Parakeet Unified streams natively (`session.stream`). One stream per turn instead of one
   recognition per clip would remove join artifacts such as "Dead. called." This was not measured.

## Rerun the benchmark

The harness is in the gitignored `tmp-files/stt-bench/` (scripts, clips, results, and 2.8 GB of
models). From the repository root:

```sh
B=tmp-files/stt-bench
bun $B/scripts/genClips.ts $B/scripts/sentences.json $B/clips
bun $B/scripts/moonshine.ts $B/clips $B/results          # also writes the overlay's VAD cuts to segments.json
ELECTRON_RUN_AS_NODE=1 node_modules/electron/dist/Electron.app/Contents/MacOS/Electron $B/scripts/tc.mjs \
  file://$PWD/xerxes/node_modules/transcribe-cpp/dist/index.js $PWD/$B/clips $PWD/$B/results/segments.json \
  $PWD/$B/results/tc.jsonl parakeet-unified-q8=$HOME/.xerxes/speech-models/parakeet-unified-en-0.6b-Q8_0.gguf
bun $B/scripts/apple.ts $B/clips $B/results/segments.json $B/results/apple.jsonl
bun $B/scripts/score.ts $B/clips $B/results/*.jsonl
bun $B/scripts/fuzzy.ts $B/clips $B/results/*.jsonl
```

**Using real recordings.** Put 16 kHz mono 16-bit WAVs in `<root>/clean/`, alongside a `manifest.json`
listing `{ id, voice, text, file, control?, wake? }` for each clip. Set `CONDITIONS=clean` for the
runners.
