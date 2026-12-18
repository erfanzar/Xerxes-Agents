// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { createCallCaptions } from '../src/desktop/renderer/voiceSession.js'
import { CallEngine, type CallSnapshot } from '../src/mobile/voice/call/engine.js'
import { waitUntil } from './support/tempWorkspace.js'

const QUESTION = 'Is the release build green?'

// Desktop runs every call in stream mode with streamed speech (Phonon), so drive the real engine that way.
test('floating panel captions keep the sent words and the spoken reply in a streaming call', async () => {
  let capture = (_: Float32Array) => {}, finish = () => {}
  const captions = createCallCaptions()
  const engine: CallEngine = new CallEngine({
    conversational: true,
    capture: { open: async () => ({ sampleRate: 16000, onFrame(f) { capture = f }, close() {} }) },
    models: () => ({
      load: async () => ({ tier: 'standard' }), dispose() {}, resetVad() {},
      vad: async frame => frame.some(v => v !== 0) ? 0.99 : 0,
      transcribe: async () => QUESTION,
      synthesize: async () => ({ sampleRate: 16000, samples: new Float32Array(1280) }),
      async *streamSpeech() { yield { sampleRate: 16000, samples: new Float32Array(1280) } },
    }),
    output: () => ({
      async unlock() {}, flush() {}, close() {}, async speak() {}, async play() {},
      async playStream(audio, signal, scheduled) {
        for await (const chunk of audio) {
          scheduled(chunk, 0)
          await new Promise<void>(resolve => { finish = resolve; signal.addEventListener('abort', () => resolve()) })
        }
      },
    }),
    // LiveVoice records the cleaned words it sends; the session's reply is then announced.
    stream: { transcript(text) { captions.sent(text); engine.announce('Yes. The release build passed.') }, interrupted() {}, failed() {} },
  })
  const caption = () => captions.caption(engine.getSnapshot(), '')
  await engine.start('standard')
  try {
    const voice = Float32Array.from({ length: 512 }, (_, i) => i % 3 ? -0.98 : 0.98)
    for (let i = 0; i < 10; i++) capture(voice.slice())
    for (let i = 0; i < 40; i++) capture(new Float32Array(512))
    await waitUntil(() => engine.getSnapshot().spokenSentence === 'Yes.')
    expect(caption()).toEqual({ heard: QUESTION, reply: 'Yes.', activity: '' })
    finish()
    await waitUntil(() => engine.getSnapshot().spokenSentence === 'The release build passed.')
    expect(caption()).toEqual({ heard: QUESTION, reply: 'The release build passed.', activity: '' })
    finish()
    await waitUntil(() => engine.getSnapshot().phase === 'listening')
    // Streamed speech clears the sentence after playback; the panel keeps the last one on screen.
    expect(engine.getSnapshot().spokenSentence).toBe('')
    expect(caption()).toEqual({ heard: QUESTION, reply: 'The release build passed.', activity: '' })
  } finally { engine.hangup() }
})

test('a new message clears the last reply, and a finished sentence never returns as the next reply', () => {
  const captions = createCallCaptions()
  const speaking: CallSnapshot = { phase: 'speaking', tier: 'standard', muted: false, heard: '', reply: '', spokenSentence: 'Two checks are still running.' }
  captions.sent('What is still running?')
  expect(captions.caption(speaking, 'Working')).toEqual({ heard: 'What is still running?', reply: 'Two checks are still running.', activity: 'Working' })
  // The fallback voice leaves its last sentence on the snapshot after playback ends.
  const after: CallSnapshot = { ...speaking, phase: 'listening' }
  captions.sent('And the docs?')
  expect(captions.caption(after, '')).toEqual({ heard: 'And the docs?', reply: '', activity: '' })
})
