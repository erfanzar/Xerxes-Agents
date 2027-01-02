// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, jest, test } from 'bun:test'
import { renderToStaticMarkup } from 'react-dom/server'

import { easeEnergy, ORB_FRAME_MS, orbAnimating, orbGrid, orbMotion } from '../src/client/voiceOrbMotion.js'
import { VoiceStage } from '../src/desktop/renderer/LiveVoice.js'
import { createLocalSuperagentSession, type LocalDaemonBridge } from '../src/desktop/renderer/localSuperagentClient.js'
import { APPROVAL_NOTICE, connectChatVoice, connectVoice, voiceChatTarget, voiceOrbInput } from '../src/desktop/renderer/voiceSession.js'
import { voiceViewOf } from '../src/desktop/voiceView.js'
import { PlaybackGuard } from '../src/mobile/voice/call/echo.js'
import { CallEngine, CONTINUATION_MS, type CallSnapshot } from '../src/mobile/voice/call/engine.js'
import { CallLanguageError, CallStepError, type CallModels } from '../src/mobile/voice/call/protocol.js'
import type { CaptureInterruption } from '../src/mobile/voice/liveCapture.js'
import { defaultDesktopResponder, startDesktopStore } from './support/desktopHarness.js'
import { waitUntil } from './support/tempWorkspace.js'

test('fixed spherical grid, dim edges, energy, motion limits and all five orb states', () => {
  const grid = orbGrid(388)
  expect(grid.length).toBeGreaterThan(1100); expect(grid.length).toBeLessThan(1250)
  expect(grid.find(d => d.u === 0 && d.v === 0)?.radius).toBeCloseTo(0.0165)
  expect(grid.every(d => Math.hypot(d.x, d.y) <= 0.88)).toBe(true)
  expect(grid.some(d => d.edge < 0.05)).toBe(true)
  expect(orbGrid(90).length).toBeLessThan(grid.length)
  expect(easeEnergy(0, 1, 0.25)).toBeCloseTo(0.95)
  expect(easeEnergy(1, 0, 0.5)).toBeCloseTo(0.05)
  expect(ORB_FRAME_MS).toBeGreaterThanOrEqual(1000 / 30)
  expect(orbAnimating('speaking', false, true)).toBe(false)
  expect(orbAnimating('hearing', true, false)).toBe(false)
  expect(orbAnimating('error', false, false)).toBe(false)
  expect(orbAnimating('working', false, false)).toBe(true)
  const call: CallSnapshot = { phase: 'listening', tier: 'standard', muted: false, heard: '', reply: '', inputLevel: 0.2, outputLevel: 0.4 }
  expect(voiceOrbInput(call, false, false)).toEqual({ state: 'idle', level: 0.2 })
  expect(voiceOrbInput(call, true, false)).toEqual({ state: 'working', level: 0.2 })
  expect(voiceOrbInput({ ...call, muted: true }, true, false).level).toBe(0)
  expect(voiceOrbInput(call, true, true).state).toBe('error')
  expect(voiceOrbInput({ ...call, phase: 'hearing' }, false, false)).toEqual({ state: 'hearing', level: 0.2 })
  expect(voiceOrbInput({ ...call, phase: 'hearing' }, true, false)).toEqual({ state: 'working', level: 0.2 })
  expect(voiceOrbInput({ ...call, phase: 'speaking', spokenSentence: 'Hello.' }, true, false)).toEqual({ state: 'speaking', level: 0.4 })
  for (const state of ['hearing', 'speaking'] as const) expect(orbMotion(state, 0.4).energy).toBeGreaterThan(orbMotion(state, 0.1).energy)
  for (const state of ['idle', 'working', 'hearing', 'speaking', 'error'] as const) {
    const html = renderToStaticMarkup(<VoiceStage state={state} level={0.4} exit={() => {}} toggleMute={() => {}} muted={false} />)
    expect(html).toContain('data-voice-orb="' + state + '"')
    expect(html).toContain('aria-label="End live voice"')
    expect(html).toContain('aria-label="Mute microphone"')
    expect(html).not.toContain('dialog')
    expect(html.replace(/<[^>]*>/gu, '')).toBe('')
  }
})

test('the away orb returns to its pinned conversation instead of covering another page', () => {
  const html = renderToStaticMarkup(<VoiceStage state="working" level={0.7} returnTo={() => {}} />)
  expect(html).toContain('aria-label="Return to live voice"')
  expect(html).toContain('live-voice-edge')
  expect(html).not.toContain('End live voice')
})

test('workspace switches relay only validated orb state and level', () => {
  const orb = { state: 'hearing', level: 0.6 }
  expect(voiceViewOf({ ...orb, transcript: 'private', audio: [1, 2] })).toEqual(orb)
  expect(voiceViewOf({ ...orb, state: 'end' })).toBeNull()
  for (const level of [-1, 1.1, NaN, Infinity, '0.5']) expect(voiceViewOf({ ...orb, level })).toBeNull()
})

test('delayed quiet playback and its tail are rejected before VAD, unrelated speech passes', () => {
  let now = 0, seed = 43
  const noise = () => ((seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5)
  const guard = new PlaybackGuard(() => now)
  const samples = Float32Array.from({ length: 16000 }, noise)
  guard.start({ samples, sampleRate: 16000 })
  now = 480
  const echo = samples.slice(3201, 3713).map(s => s * 0.05)
  expect(guard.matches(echo)).toBe(true)
  expect(guard.matches(Float32Array.from({ length: 512 }, noise))).toBe(false)
  // Even the short portion of a frame that crosses a playback boundary
  // must be checked against the actual PCM.
  const onset = new Float32Array(512)
  onset.set(samples.subarray(0, 115), 397)
  expect(guard.matches(onset)).toBe(true)
  guard.stop(); now = 610
  expect(guard.matches(echo)).toBe(true)
  now = 6000
  expect(guard.matches(echo)).toBe(false)
})

async function audioFixture(streaming = false, recognize?: CallModels['transcribe'], onTranscript?: (text: string) => void, conversational = false) {
  let capture = (_: Float32Array) => {}, flushed = 0, closed = false, interrupted = 0, finish = () => {}
  let interrupt = (_: CaptureInterruption) => {}
  let transcriptions = 0, missed = 0, seed = 43
  const samples = Float32Array.from({ length: 16000 }, () => (seed = seed * 16807 % 2147483647) / 2147483647 - 0.5)
  const heard: string[] = [], played: string[] = []
  const engine = new CallEngine({
    conversational,
    capture: { open: async () => ({ sampleRate: 16000, onFrame(f) { capture = f }, onInterruption(f) { interrupt = f }, close() { closed = true } }) },
    models: () => ({
      load: async () => ({ tier: 'standard' }), dispose() {}, resetVad() {},
      vad: async frame => frame[0] === 0.5 ? 0.65 : frame.some(v => v !== 0) ? 0.99 : 0,
      transcribe: async (pcm, signal) => { transcriptions++; return recognize ? recognize(pcm, signal) : 'Run the tests.' },
      synthesize: async () => ({ sampleRate: 16000, samples }),
      ...(streaming ? { async *streamSpeech() { yield { sampleRate: 16000, samples: samples.slice(0, 1280) } } } : {}),
    }),
    output: () => ({
      async unlock() {}, flush() { flushed++ }, close() {}, async speak() {},
      async playStream(audio, signal, scheduled) {
        for await (const chunk of audio) {
          scheduled(chunk, 0)
          played.push(engine.getSnapshot().spokenSentence!)
          await new Promise<void>(resolve => { finish = resolve; signal.addEventListener('abort', () => resolve()) })
        }
      },
      async play(_, signal) {
        played.push(engine.getSnapshot().spokenSentence!)
        await new Promise<void>(resolve => { finish = resolve; signal.addEventListener('abort', () => resolve()) })
      },
    }),
    stream: { transcript(t) { heard.push(t); onTranscript?.(t) }, interrupted() { interrupted++ }, failed(reason) { expect(reason).toBe('input'); missed++ } },
  })
  await engine.start('standard')
  const human = Float32Array.from({ length: 512 }, (_, i) => i % 3 ? -0.98 : 0.98)
  const speak = (n = 10) => { for (let i = 0; i < n; i++) capture(human.slice()) }
  const quiet = (n = 30) => { for (let i = 0; i < n; i++) capture(new Float32Array(512)) }
  const soft = (n = 10) => capture(new Float32Array(512 * n).fill(0.5))
  return { engine, heard, played, capture: (pcm: Float32Array) => capture(pcm), samples, speak, soft, quiet, finish: () => finish(),
    interrupt: (event: CaptureInterruption) => interrupt(event),
    counts: () => ({ flushed, closed, interrupted, transcriptions, missed }) }
}

test('live playback reaches the final sentence of a reply longer than 4000 characters', async () => {
  const f = await audioFixture(true)
  try {
    const reply = ('A long response '.repeat(6) + 'continues. ').repeat(40) + 'Last sentence.'
    f.engine.announce(reply)
    for (let i = 0; i < 41; i++) {
      await drainAudioJobs()
      f.finish()
    }
    expect(f.played.join(' ')).toBe(reply)
  } finally { f.engine.hangup() }
})

test('barge-in stops current audio, holds later results for quiet and permits a genuine repeated command', async () => {
  const f = await audioFixture()
  f.engine.announce('I can run the tests.'); f.engine.announce('Next.')
  await waitUntil(() => f.played.length === 1)
  // Playback PCM at a lower volume would produce the very same transcript.
  for (let i = 0; i < 8; i++) f.capture(f.samples.slice(1, 513).map(s => s * 0.12))
  f.quiet()
  await Bun.sleep(20)
  expect(f.counts()).toMatchObject({ interrupted: 0, transcriptions: 0 })
  f.speak(3) // 96 ms, independent of the longer end-of-turn pause
  await waitUntil(() => f.engine.getSnapshot().phase === 'hearing')
  f.engine.announce('Tests passed.')
  expect(f.played).toEqual(['I can run the tests.'])
  expect(f.heard).toEqual([])
  expect(f.counts().flushed).toBeGreaterThan(0)
  f.quiet()
  await waitUntil(() => f.played.length === 2)
  expect(f.heard).toEqual(['Run the tests.'])
  expect(f.counts()).toMatchObject({ interrupted: 1, transcriptions: 1 })
  f.finish()
  await waitUntil(() => f.played.length === 3)
  expect(f.played).toEqual(['I can run the tests.', 'Next.', 'Tests passed.'])
  f.finish()
  await waitUntil(() => f.engine.getSnapshot().phase === 'listening')
  f.engine.hangup(); expect(f.counts().closed).toBe(true)
})

for (const streaming of [false, true]) {
  test(`one refused-message notice waits or plays at a time and a later refusal speaks again (streaming ${streaming})`, async () => {
    const f = await audioFixture(streaming)
    const notice = 'Message not sent. Review the card on screen first.'
    const desktop = await startDesktopStore(method => ({ ...defaultDesktopResponder(method), voice_chat_supported: true }))
    const { store, bridge } = desktop
    let link: ReturnType<typeof connectChatVoice> | undefined
    try {
      const target = voiceChatTarget(store.getSnapshot())
      if (typeof target === 'string') throw new Error(target)
      link = connectChatVoice(target, store, { call: bridge.call.bind(bridge), onEvent: bridge.subscribe.bind(bridge) }, {
        speak: (text, valid) => f.engine.announce(text, valid), interrupt: () => f.engine.interrupt(),
        working() {}, error(reason) { throw new Error(reason) }, stop(reason) { throw new Error(reason) },
      })
      f.engine.announce('Reply.')
      await waitUntil(() => f.played.length === 1)
      bridge.push('approval_request', { session_id: target.id, id: 'a', name: 'ExitPlanMode' })
      link.transcript('Yes.'); link.transcript('What about tomorrow?')
      f.finish()
      await waitUntil(() => f.played.length === 2)
      link.transcript('No.')
      f.finish(); await drainAudioJobs()
      expect(f.played).toEqual(['Reply.', notice])
      link.transcript('Try again.')
      await waitUntil(() => f.played.length === 3)
      expect(f.played).toEqual(['Reply.', notice, notice])
      link.transcript('Stop.')
      expect(f.engine.getSnapshot().phase).toBe('listening')
      expect(bridge.calls.some(c => /turn\.|approval|question/.test(c.method))).toBe(false)
    } finally { link?.close(); desktop.dispose(); f.engine.hangup() }
  })

  test(`explicit stop clears remaining playback even after barge-in returns to listening (streaming ${streaming})`, async () => {
    const f = await audioFixture(streaming, async () => 'Stop.', () => f.engine.interrupt())
    try {
      f.engine.announce('Current. Do not resume.')
      await waitUntil(() => f.played.length === 1)
      f.speak()
      await waitUntil(() => f.counts().interrupted === 1)
      f.quiet()
      await waitUntil(() => f.heard.length === 1)
      await drainAudioJobs()
      expect(f.heard).toEqual(['Stop.'])
      expect(f.played).toEqual(['Current.'])
      f.engine.announce('Next turn.')
      await waitUntil(() => f.played.length === 2)
      f.engine.interrupt()
      expect(f.engine.getSnapshot().phase).toBe('listening')
      expect(f.counts().closed).toBe(false)
    } finally { f.engine.hangup() }
  })
}

test('interrupted approvals retry once at quiet only while the card remains pending', async () => {
  for (const resolveDuringSpeech of [true, false]) {
    const f = await audioFixture()
    let pending = true
    f.engine.announce(APPROVAL_NOTICE, () => pending)
    await waitUntil(() => f.played.length === 1)
    f.speak()
    await waitUntil(() => f.counts().interrupted === 1)
    pending = !resolveDuringSpeech
    // "Yes" during the interruption must not queue a second reminder.
    if (pending) f.engine.announce(APPROVAL_NOTICE)
    expect(f.played).toHaveLength(1)
    f.quiet()
    await waitUntil(() => f.heard.length === 1)
    if (pending) {
      await waitUntil(() => f.played.length === 2)
      f.speak()
      await waitUntil(() => f.counts().interrupted === 2)
      f.quiet()
      await waitUntil(() => f.heard.length === 2)
    }
    expect(f.played).toEqual(pending ? [APPROVAL_NOTICE, APPROVAL_NOTICE] : [APPROVAL_NOTICE])
    expect(f.engine.getSnapshot().phase).toBe('listening')
    f.engine.hangup()
  }
})

test('an interrupted streaming approval returns at quiet before the late result and is never replayed twice', async () => {
  const f = await audioFixture(true)
  f.engine.announce(APPROVAL_NOTICE, () => true)
  await waitUntil(() => f.played.length === 1)
  f.speak()
  await waitUntil(() => f.counts().interrupted === 1)
  f.engine.announce('Build done.')
  f.quiet()
  await waitUntil(() => f.played.length === 2)
  f.speak()
  await waitUntil(() => f.counts().interrupted === 2)
  f.quiet()
  await waitUntil(() => f.played.length === 3)
  expect(f.played).toEqual([APPROVAL_NOTICE, APPROVAL_NOTICE, 'Build done.'])
  f.finish()
  await waitUntil(() => f.engine.getSnapshot().phase === 'listening')
  f.engine.hangup()
})

test('Superagent ignores silence and clicks, then endpoints a recognized question and stop once each at 704 ms', async () => {
  const phrases = ['Can you hear me?', 'Stop.']
  const f = await audioFixture(true, async () => phrases.shift()!, undefined, true)
  try {
    f.quiet(40); f.speak(1); f.quiet(40); await drainAudioJobs()
    expect(f.counts().transcriptions).toBe(0)
    for (let n = 0; n < 2; n++) {
      f.speak(); f.quiet(21); await drainAudioJobs()
      expect(f.counts().transcriptions).toBe(n + 1)
      expect(f.heard).toHaveLength(n)
      f.quiet(1); await drainAudioJobs()
      expect(f.heard).toHaveLength(n + 1)
    }
    f.quiet(40); await drainAudioJobs()
    expect(f.heard).toEqual(['Can you hear me?', 'Stop.'])
  } finally { f.engine.hangup() }
})

test('Superagent invalidates a short endpoint on resumed speech and preserves a 928 ms pause after a request', async () => {
  const phrases = ['Hello.', 'Can you run the tests?', 'Only offline.']
  const f = await audioFixture(false, async () => phrases.shift()!, undefined, true)
  try {
    f.speak(); f.quiet(21); await drainAudioJobs()
    f.speak(); f.quiet(29); await drainAudioJobs()
    expect(f.heard).toEqual([])
    f.speak(); f.quiet(); await drainAudioJobs()
    expect(f.heard).toEqual(['Hello. Can you run the tests? Only offline.'])
  } finally { f.engine.hangup() }
})

test('Superagent counts slow recognition towards the continuation grace instead of waiting twice', async () => {
  const pending = Promise.withResolvers<string>()
  const f = await audioFixture(false, async () => pending.promise, undefined, true)
  try {
    f.speak(); f.quiet(); await drainAudioJobs()
    expect(f.engine.getSnapshot().phase).toBe('transcribing')
    await Bun.sleep(CONTINUATION_MS + 20)
    pending.resolve('Could you check the'); await drainAudioJobs()
    expect(f.heard).toEqual(['Could you check the'])
  } finally { f.engine.hangup() }
})

test('a burst over 64 frames and natural pauses through 928 ms reach one message, ending at 960 ms', async () => {
  const lengths: number[] = []
  const f = await audioFixture(false, async pcm => {
    lengths.push(pcm.reduce((n, sample) => n + Number(sample !== 0), 0))
    return String(lengths.length)
  })
  try {
    f.speak(75)
    for (const gap of [15, 20, 25, 29]) { f.quiet(gap); f.speak() }
    f.quiet(29)
    await waitUntil(() => lengths.length === 5)
    expect(f.heard).toEqual([])
    f.quiet(1)
    await waitUntil(() => f.heard.length > 0)
    expect(lengths).toEqual([75, 10, 10, 10, 10].map(n => n * 512))
    expect(f.heard).toEqual(['1 2 3 4 5'])
  } finally { f.engine.hangup() }
})

test('speech during recognition and work stays ordered even when the next phrase is still starting', async () => {
  const first = Promise.withResolvers<string>()
  const replies = [first.promise, Promise.resolve('second'), Promise.resolve('third.')]
  let running = 0, peak = 0
  const f = await audioFixture(false, async (_, signal) => {
    peak = Math.max(peak, ++running)
    const text = await replies.shift()!
    expect(signal.aborted).toBe(false)
    running--
    return text
  })
  try {
    f.speak(); f.quiet()
    await waitUntil(() => f.counts().transcriptions === 1)
    f.engine.announce('Build done.')
    f.speak(); f.quiet(); f.speak(2)
    first.resolve('first')
    await waitUntil(() => f.counts().transcriptions === 2)
    expect(f.heard).toEqual([])
    expect(f.played).toEqual([])
    f.speak(8); f.quiet()
    await waitUntil(() => f.played.length > 0)
    expect(peak).toBe(1)
    expect(f.heard).toEqual(['first second third.'])
    expect(f.played).toEqual(['Build done.'])
  } finally { f.engine.hangup() }
})

test('a late recognition cannot submit a prefix after the microphone is reset', async () => {
  const first = Promise.withResolvers<string>()
  const f = await audioFixture(false, async () => first.promise)
  try {
    f.speak(); f.quiet(14); f.speak()
    await waitUntil(() => f.counts().transcriptions === 1)
    f.engine.mute(true)
    first.resolve('Move the project.')
    await Bun.sleep(20)
    expect(f.heard).toEqual([])
    expect(f.engine.getSnapshot().phase).toBe('listening')
  } finally { f.engine.hangup() }
})

test('a dangling phrase waits for its continuation, then times out once or is cancelled by hangup', async () => {
  const prefix = 'the first thing that i want to change is like'
  const parts = [prefix, 'the orb size.', prefix, prefix]
  const f = await audioFixture(false, async () => parts.shift()!)
  f.speak(); f.quiet()
  await waitUntil(() => parts.length === 3)
  expect(f.heard).toEqual([])
  f.speak(); f.quiet()
  await waitUntil(() => f.heard.length === 1)
  expect(f.heard).toEqual([prefix + ' the orb size.'])
  f.speak(); f.quiet()
  await waitUntil(() => f.heard.length === 2)
  expect(f.heard[1]).toBe(prefix)
  f.speak(); f.quiet()
  await waitUntil(() => !parts.length)
  f.engine.hangup()
  await Bun.sleep(CONTINUATION_MS + 20)
  expect(f.heard.length).toBe(2)
})

test('over 48 seconds of continuous speech preserves every sample and joins only the forced overlap', async () => {
  const clips: Float32Array[] = []
  const parts = ['Move the orb', 'orb to the bottom', 'the bottom right', 'right and keep', 'keep the glass.']
  const f = await audioFixture(false, async pcm => { clips.push(pcm); return parts.shift()! })
  try {
    for (let i = 1; i <= 1502; i++) f.capture(new Float32Array(512).fill(i))
    await waitUntil(() => clips.length === 4)
    expect(f.heard).toEqual([])
    f.quiet()
    await waitUntil(() => f.heard.length > 0)
    expect(clips.every(c => c.length <= 480_000)).toBe(true)
    expect(new Set(clips.flatMap(c => Array.from(new Set(c)))).size).toBe(1503)
    expect(f.heard).toEqual(['Move the orb to the bottom right and keep the glass.'])
  } finally { f.engine.hangup() }
})

test('a failed recognition retries the same audio once without losing the next clip', async () => {
  const ready = Promise.withResolvers<void>(), clips: Float32Array[] = []
  const f = await audioFixture(true, async pcm => {
    clips.push(pcm.slice())
    if (clips.length === 1) {
      // A recognizer may take ownership of its input buffer.
      structuredClone(pcm, { transfer: [pcm.buffer] })
      await ready.promise
      throw new Error('Helper stopped')
    }
    return clips.length === 2 ? 'Check' : 'the build.'
  })
  try {
    f.speak(220); f.quiet(5)
    await waitUntil(() => clips.length === 1)
    f.speak(); f.quiet()
    ready.resolve()
    await waitUntil(() => f.heard.length === 1)
    expect(clips).toHaveLength(3)
    expect(clips[1]).toEqual(clips[0]!)
    expect(f.heard).toEqual(['Check the build.'])
    expect(f.counts().missed).toBe(0)
  } finally { ready.resolve(); f.engine.hangup() }
})

test('speech in another language is named once, without a retry, and the call goes on', async () => {
  const message = 'This sounds like German. Download that language in Voice settings to use it in calls.'
  const f = await audioFixture(false, async () => { throw new CallLanguageError(message) })
  try {
    f.speak(); f.quiet()
    await drainAudioJobs()
    expect(f.played).toEqual([message])
    expect(f.counts()).toMatchObject({ transcriptions: 1, closed: false })
    expect(f.heard).toEqual([])
  } finally { f.engine.hangup() }
})

test('persistent recognition faults stop capture and speak restart instructions exactly once', async () => {
  const f = await audioFixture(false, async () => { throw new Error('Worker crashed') })
  try {
    f.speak(); f.quiet()
    await drainAudioJobs()
    expect(f.played).toHaveLength(1)
    expect(f.played[0]).toMatch(/recognition stopped.*live voice/i)
    expect(f.counts().closed).toBe(true)
    f.speak(); f.quiet(); f.finish()
    await drainAudioJobs()
    expect(f.engine.getSnapshot().endReason).toBe(f.played[0])
    expect(f.played).toHaveLength(1)
    expect(f.heard).toEqual([])
  } finally { f.engine.hangup() }
})

test('a second failure warns during speech, rejects the tail and notice echo, and keeps only the prefix for a repeat', async () => {
  const parts = ['Move the orb', '', '', 'to the right.']
  const f = await audioFixture(true, async () => parts.shift()!)
  try {
    f.speak(220); f.quiet(5); f.speak(390)
    await waitUntil(() => f.counts().transcriptions >= 2)
    await Bun.sleep(25)
    expect(f.played[0]).toMatch(/kept.*repeat/i)
    expect(f.counts()).toMatchObject({ missed: 1, transcriptions: 3 })
    // Neither trailing words nor a normal pause makes this a fresh repeat.
    f.speak(50); f.quiet(29); f.speak()
    f.quiet()
    await Bun.sleep(25)
    expect(f.heard).toEqual([])
    expect(f.counts().transcriptions).toBe(3)
    for (let i = 0; i < 10; i++) f.capture(f.samples.slice(1, 513).map(s => s * 0.1))
    f.quiet()
    await Bun.sleep(25)
    expect(f.counts().transcriptions).toBe(3)
    // Repeat while the spoken notice is still playing.
    f.speak(); f.quiet()
    await waitUntil(() => f.heard.length > 0)
    expect(f.heard).toEqual(['Move the orb to the right.'])
  } finally { f.engine.hangup() }
})

// Fake clocks do not drive promises from the asynchronous VAD worker.
async function drainAudioJobs(): Promise<void> {
  for (let i = 0; i < 3000; i++) await Promise.resolve()
}

test('a stalled transcriber warns before its deadline and keeps the recording alive', async () => {
  const first = Promise.withResolvers<string>()
  const f = await audioFixture(false, async () => first.promise)
  jest.useFakeTimers()
  try {
    f.speak(380)
    await drainAudioJobs()
    jest.advanceTimersByTime(5000)
    await drainAudioJobs()
    expect(f.played[0]).toMatch(/slow.*recording/i)
    f.speak(20); f.quiet()
    first.resolve('Repeat.')
    await drainAudioJobs()
    expect(f.counts().transcriptions).toBe(2)
    expect(f.counts().missed).toBe(0)
  } finally { first.resolve(''); f.engine.hangup(); jest.useRealTimers() }
})

test('a missed clip times out with a spoken discard and cannot attach to a later command', async () => {
  let attempts = 0
  const f = await audioFixture(false, async () => {
    attempts++
    if (attempts === 1) return 'Never send this'
    if (attempts <= 3) throw new CallStepError('Worker unavailable.')
    return 'New request.'
  })
  jest.useFakeTimers()
  try {
    f.speak(220); f.quiet(5); f.speak(10); f.quiet()
    await drainAudioJobs()
    expect(f.played[0]).toMatch(/repeat/i)
    f.finish()
    await drainAudioJobs()
    jest.advanceTimersByTime(20_000)
    await drainAudioJobs()
    expect(f.played[1]).toMatch(/discard|dropped/i)
    expect(f.heard).toEqual([])
    f.finish()
    f.speak(); f.quiet()
    await drainAudioJobs()
    expect(f.heard).toEqual(['New request.'])
  } finally { f.engine.hangup(); jest.useRealTimers() }
})

for (const event of ['lost', 'paused', 'resumed'] as const) {
  test(`microphone ${event} speaks only for discarded input and ignores late recognition`, async () => {
    const pending = Promise.withResolvers<string>()
    const f = await audioFixture(false, async () => pending.promise)
    try {
      f.interrupt(event)
      await Bun.sleep(10)
      if (event === 'paused') f.interrupt('resumed')
      expect(f.played).toEqual([])
      f.speak(220); f.quiet(5); f.speak()
      await waitUntil(() => f.counts().transcriptions === 1)
      f.interrupt(event)
      pending.resolve('An unsafe fragment.')
      await Bun.sleep(25)
      expect(f.played[0]).toMatch(/microphone.*repeat/i)
      if (event === 'paused') f.interrupt('resumed')
      f.quiet()
      await Bun.sleep(20)
      expect(f.played).toHaveLength(1)
      expect(f.heard).toEqual([])
    } finally { pending.resolve(''); f.engine.hangup() }
  })
}

test('a microphone change warns for unsliced speech and for a recognized prefix awaiting its continuation', async () => {
  for (const prefix of [false, true]) {
    const f = await audioFixture(false, async () => 'Move the orb to')
    try {
      f.speak()
      if (prefix) f.quiet()
      await waitUntil(() => prefix ? f.counts().transcriptions === 1 : f.engine.getSnapshot().phase === 'hearing')
      f.interrupt('lost')
      await waitUntil(() => f.played.length === 1)
      expect(f.played[0]).toMatch(/microphone.*repeat/i)
      expect(f.heard).toEqual([])
    } finally { f.engine.hangup() }
  }
})

test('one to three brief noise frames after a cut cannot erase a long message', async () => {
  for (const n of [1, 2, 3]) {
    const f = await audioFixture(false, async pcm => pcm.some(s => s < 0) ? 'My long request.' : '')
    try {
      f.speak(220); f.quiet(15); f.soft(n); f.quiet()
      await waitUntil(() => f.heard.length > 0 || f.counts().missed > 0)
      expect(f.heard).toEqual(['My long request.'])
      expect(f.counts()).toMatchObject({ transcriptions: 1, missed: 0 })
    } finally { f.engine.hangup() }
  }
})

test('four voiced frames after a cut still require recognition and cannot silently disappear', async () => {
  const f = await audioFixture(false, async pcm => pcm.some(s => s < 0) ? 'My long request.' : '')
  try {
    f.speak(220); f.quiet(15); f.soft(4); f.quiet()
    await waitUntil(() => f.heard.length > 0 || f.counts().missed > 0)
    expect(f.counts()).toMatchObject({ transcriptions: 3, missed: 1 })
    expect(f.heard).toEqual([])
  } finally { f.engine.hangup() }
})

test('a real word with empty recognition gets one retry and a warning while speech continues', async () => {
  const f = await audioFixture(false, async () => '')
  try {
    f.speak(390)
    await waitUntil(() => f.counts().transcriptions > 0)
    await Bun.sleep(20)
    expect(f.counts()).toMatchObject({ transcriptions: 2, missed: 1 })
    expect(f.played[0]).toMatch(/repeat/i)
    expect(f.heard).toEqual([])
  } finally { f.engine.hangup() }
})

test('soft speech during playback retains its first clip when a later word triggers barge-in', async () => {
  const f = await audioFixture(false, async pcm => pcm.includes(0.5) ? 'Do not' : 'send it.')
  try {
    f.engine.announce('Reading a reply.')
    await waitUntil(() => f.played.length === 1)
    f.soft(12); f.quiet(15); f.speak(); f.quiet()
    await waitUntil(() => f.heard.length > 0)
    expect(f.heard).toEqual(['Do not send it.'])
  } finally { f.engine.hangup() }
})

test('a long turn ending in quiet skips a silence-only tail and never submits a failed fragment', async () => {
  const parts = ['First.', 'Never submit', '', '']
  const f = await audioFixture(false, async () => parts.shift()!)
  try {
    f.speak(220); f.quiet()
    await waitUntil(() => f.heard.length === 1)
    expect(f.heard).toEqual(['First.'])
    f.speak(220); f.quiet(8); f.speak(90); f.quiet()
    await waitUntil(() => f.counts().missed === 1)
    expect(f.heard).toEqual(['First.'])
  } finally { f.engine.hangup() }
})

test('Artemis voice executes local commands before a screen lookup or model send, including on failure', async () => {
  const calls: string[] = [], spoken: string[] = []
  const session = createLocalSuperagentSession({
    async call(method) {
      if (method === 'superagent.open') return { ok: true, live_voice: true, messages: [], confirmations: [] }
      calls.push(method); return { ok: true, accepted: true }
    },
    onEvent() { return () => {} },
  })
  await session.open()
  const link = connectVoice(session, { speak: t => spoken.push(t), working() {}, error: t => spoken.push(t) }, false,
    async () => { calls.push('capture'); return undefined }, {
      async local(text) { calls.push(text); if (text.startsWith('Open')) throw new Error('Task changed'); return 'Two need your attention.' },
      interrupt() { calls.push('interrupt') }, async discard() {},
    })
  try {
    link.transcript('What needs my attention?'); await Bun.sleep(0)
    link.transcript('Open the first one'); await Bun.sleep(0)
    expect(calls).toEqual(['What needs my attention?', 'Open the first one'])
    expect(spoken[0]).toBe('Two need your attention.')
    expect(spoken[1]).toContain('Xerxes')
  } finally { link.close(); session.dispose() }
})

test('declining screen sharing never falls back to a model send; stop invalidates an outstanding selection', async () => {
  const calls: string[] = [], spoken: string[] = []
  const session = createLocalSuperagentSession({
    async call(method) {
      if (method === 'superagent.open') return { ok: true, live_voice: true, messages: [], confirmations: [] }
      calls.push(method); return { ok: true, cancelled: true }
    },
    onEvent() { return () => {} },
  })
  await session.open()
  const choice = Promise.withResolvers<{ id: string }>()
  const link = connectVoice(session, { speak: t => spoken.push(t), working() {}, error: t => spoken.push(t) }, false,
    async text => text === 'Describe my screen' ? { error: 'Sharing cancelled' } : choice.promise)
  try {
    link.transcript('Describe my screen'); await Bun.sleep(0)
    expect(calls).toEqual([]); expect(spoken).toEqual(['Sharing cancelled'])
    link.transcript('Describe the window'); link.transcript('Stop')
    choice.resolve({ id: 'later' }); await Bun.sleep(0)
    expect(calls).toEqual(['superagent.cancel'])
  } finally { link.close(); session.dispose() }
})

test('a slow review does not expire the reply watchdog and Stop binds to the screenshot submission', async () => {
  const choice = Promise.withResolvers<{ id: string }>(), spoken: string[] = [], calls: { method: string; id: unknown }[] = []
  const session = createLocalSuperagentSession({
    async call(method, params) {
      if (method === 'superagent.open') return { ok: true, live_voice: true, messages: [], confirmations: [] }
      calls.push({ method, id: params?.message_id })
      return { ok: true, accepted: true, message_id: params?.message_id, cancelled: true }
    },
    onEvent() { return () => {} },
  })
  await session.open()
  jest.useFakeTimers()
  const link = connectVoice(session, { speak: t => spoken.push(t), working() {}, error: t => spoken.push(t) }, false, () => choice.promise)
  try {
    link.transcript('Describe my window')
    jest.advanceTimersByTime(121_000)
    expect(spoken).toEqual([])
    choice.resolve({ id: 'preview' }); await drainAudioJobs()
    expect(calls[0]?.method).toBe('superagent.send')
    expect(typeof calls[0]?.id).toBe('string')
    link.transcript('Stop')
    expect(calls[1]).toEqual({ method: 'superagent.cancel', id: calls[0]?.id })
    jest.advanceTimersByTime(121_000)
    expect(spoken.join(' ')).not.toContain('lost')
  } finally { link.close(); session.dispose(); jest.useRealTimers() }
})

test('interrupted requests retain their final result and voice cannot approve a card', async () => {
  let event: Parameters<LocalDaemonBridge['onEvent']>[0] = () => {}
  const sent: string[] = [], spoken: string[] = []
  let id: unknown
  const session = createLocalSuperagentSession({
    async call(method, params) {
      if (method === 'superagent.open') return { ok: true, live_voice: true, messages: [], confirmations: [] }
      sent.push(method); id = params?.message_id
      expect(params?.source).toBe('voice')
      return { ok: true, accepted: true, message_id: id }
    },
    onEvent(listener) { event = listener; return () => {} },
  })
  await session.open()
  const link = connectVoice(session, { speak: t => spoken.push(t), working() {}, error: t => spoken.push(t) })
  const emit = (payload: Record<string, unknown>) => event({ type: 'superagent_event', payload })
  link.transcript('Run the tests.')
  const workId = id
  link.transcript('How are the tests?')
  emit({ kind: 'voice', message_id: 'other', sentence: 'Wrong session.' })
  emit({ kind: 'voice', message_id: id, sentence: 'Running.' })
  link.interrupted()
  emit({ kind: 'voice', message_id: id, sentence: 'The build is ready.' })
  emit({ kind: 'voice', message_id: workId, sentence: 'Tests passed.' })
  const card = { kind: 'confirmation', confirmation: { id: 'one', state: 'pending', tool: 'task.start' } }
  emit(card); emit(card)
  link.transcript('Yes.')
  expect(spoken).toEqual(['Running.', 'The build is ready.', 'Tests passed.', APPROVAL_NOTICE])
  expect(sent).toEqual(['superagent.send', 'superagent.send'])
  expect(session.getSnapshot().hub.supervisor.confirmations[0]?.state).toBe('pending')
  link.close(); session.dispose()
})

test('desktop sends ordinary answers even while busy, and blocks only bare decisions on live cards or permissions', async () => {
  let event: Parameters<LocalDaemonBridge['onEvent']>[0] = () => {}
  const sent: string[] = [], spoken: string[] = []
  const session = createLocalSuperagentSession({
    async call(method, params) {
      if (method === 'superagent.open') return { ok: true, live_voice: true, messages: [], confirmations: [] }
      expect(method).toBe('superagent.send')
      expect(params?.source).toBe('voice')
      sent.push(String(params?.text))
      return { ok: true, accepted: true, message_id: params?.message_id }
    },
    onEvent(listener) { event = listener; return () => {} },
  })
  await session.open()
  const link = connectVoice(session, { speak: t => spoken.push(t), working() {}, error: t => spoken.push(t) })
  const emit = (payload: Record<string, unknown>) => event({ type: 'superagent_event', payload })
  const answers = ['Yes.', 'No.', 'Okay.', 'Sure.', 'Do it.', 'Approve.', 'Confirm.', 'Go ahead.']
  const requests = ['Go ahead and run the tests.', 'Yes, run the tests.', 'Confirm the tests passed.', 'Allow retries.', 'Reject duplicates.']
  try {
    for (const text of [...answers, ...requests]) link.transcript(text)
    expect(sent).toEqual([...answers, ...requests])
    expect(spoken).toEqual([])
    emit({ kind: 'status', working: true })
    emit({ kind: 'message', message: { id: 'ask', role: 'xerxes', text: 'Want me to run the tests?' } })
    link.transcript('Yes.')
    expect(sent.splice(0)).toEqual([...answers, ...requests, 'Yes.'])
    expect(spoken.splice(0)).toEqual(['Want me to run the tests?'])
    const card = { id: 'pending', state: 'pending', tool: 'risk.execute' }
    for (const kind of ['card', 'permission']) {
      if (kind === 'card') emit({ kind: 'confirmation', confirmation: card })
      else link.approval('permission')
      for (const text of [...answers, ...requests]) link.transcript(text)
      expect(sent.splice(0)).toEqual(requests)
      // The writer is still working: changing from a card to a permission
      // without a result must not start a second announcement run.
      expect(spoken.splice(0)).toEqual(kind === 'card' ? [APPROVAL_NOTICE] : [])
      if (kind === 'card') {
        expect(session.getSnapshot().hub.supervisor.confirmations[0]).toMatchObject(card)
        emit({ kind: 'confirmation', confirmation: { ...card, state: 'cancelled' } })
      } else link.approval(undefined)
      link.transcript('Okay.')
      expect(sent.splice(0)).toEqual(['Okay.'])
    }
    emit({ kind: 'message', message: { id: 'result', role: 'xerxes', text: 'All done.' } })
    link.approval('next-permission')
    expect(spoken.splice(0)).toEqual(['All done.', APPROVAL_NOTICE])
    link.approval(undefined)
    emit({ kind: 'confirmation', confirmation: { ...card, expires_at: Date.now() - 10_000 } })
    link.transcript('No.')
    expect(sent).toEqual(['No.'])
    expect(spoken).toEqual([])
  } finally { link.close(); session.dispose() }
})

test('a permission detected by the daemon before the desktop event speaks a notice and clears the pending reply', async () => {
  const spoken: string[] = [], busy: boolean[] = []
  const session = createLocalSuperagentSession({
    async call(method) {
      if (method === 'superagent.open') return { ok: true, live_voice: true, messages: [], confirmations: [] }
      return { ok: true, accepted: false, approval_pending: true }
    },
    onEvent() { return () => {} },
  })
  await session.open()
  const link = connectVoice(session, { speak: t => spoken.push(t), working: b => busy.push(b), error: t => spoken.push(t) })
  try {
    link.transcript('Yes.')
    await waitUntil(() => spoken.length > 0)
    expect(spoken).toEqual([APPROVAL_NOTICE])
    expect(busy).toEqual([false, true, false])
  } finally { link.close(); session.dispose() }
})

test('hands-free sessions speak only their own turns and keep confirmations on screen', async () => {
  let event: Parameters<LocalDaemonBridge['onEvent']>[0] = () => {}
  const spoken: string[] = [], ids: string[] = [], busy: boolean[] = []
  const session = createLocalSuperagentSession({
    async call(method, args) {
      if (method === 'superagent.open') return { ok: true, live_voice: true, messages: [], confirmations: [] }
      if (method !== 'superagent.send' || args?.source !== 'voice' || typeof args.message_id !== 'string') throw Error('unexpected RPC')
      ids.push(args.message_id)
      return { ok: true, accepted: true, message_id: args.message_id }
    },
    onEvent(listener) { event = listener; return () => {} },
  })
  await session.open()
  const link = connectVoice(session, { speak: t => spoken.push(t), working: b => busy.push(b), error: t => spoken.push(t) }, true)
  try {
    const emit = (payload: Record<string, unknown>) => event({ type: 'superagent_event', payload })
    emit({ kind: 'message', message: { id: 'other', role: 'xerxes', text: 'Not for playback.' } })
    emit({ kind: 'working', working: true })
    emit({ kind: 'voice', message_id: 'other', sentence: 'Unrelated.' })
    expect(spoken).toEqual([]); expect(busy.at(-1)).toBe(false)
    for (const text of ['First?', 'And next?']) {
      link.transcript(text)
      expect(busy.at(-1)).toBe(true)
      emit({ kind: 'voice', message_id: ids.at(-1), sentence: 'Reply.', stop: 'completed' })
      expect(busy.at(-1)).toBe(false)
    }
    link.approval('card'); link.transcript('Yes.')
    expect(ids).toHaveLength(2)
    expect(spoken).toEqual(['Reply.', 'Reply.', APPROVAL_NOTICE])
  } finally { link.close(); session.dispose() }
})

test('speak new task and wake replies once, and only the outcome of each confirmed action', async () => {
  let event: Parameters<LocalDaemonBridge['onEvent']>[0] = () => {}
  const spoken: string[] = [], methods: string[] = []
  const session = createLocalSuperagentSession({
    async call(method) {
      if (method === 'superagent.open') return { ok: true, live_voice: true, messages: [{ id: 'old', role: 'xerxes', text: 'Old.' }] }
      methods.push(method)
      return { ok: true, cancelled: true }
    },
    onEvent(listener) { event = listener; return () => {} },
  })
  await session.open()
  const link = connectVoice(session, { speak: t => spoken.push(t), working() {}, error: t => spoken.push(t) })
  const post = (message: Record<string, unknown>) => event({ type: 'superagent_event', payload: { kind: 'message', message } })
  for (let i = 0; i < 2; i++) {
    post({ id: 'old', role: 'xerxes', text: 'Old.' })
    post({ id: 'wake', role: 'xerxes', origin: 'wake', text: '**Build done**. A long detail.' })
    post({ id: 'task', role: 'xerxes', text: 'Tests passed. More details.' })
    post({ id: 'done', role: 'system', causal_message_id: 'act-1', text: 'Done: Write file (confirmed by owner).' })
    post({ id: 'another-id', role: 'system', causal_message_id: 'act-1', text: 'Done: Write file (confirmed by owner).' })
    post({ id: 'failed', role: 'system', causal_message_id: 'act-2', text: 'Not done: private error detail' })
    post({ id: 'unknown', role: 'system', causal_message_id: 'act-3', text: 'Outcome unknown: details' })
    post({ id: 'ignored', role: 'system', text: 'Unrelated system message' })
  }
  expect(spoken).toEqual(['Build done.', 'Tests passed.', 'Done.', 'The action failed.', 'The outcome is unknown. Please check the task.'])
  link.transcript('Stop!'); link.transcript('Cancel that.')
  expect(methods).toEqual(['superagent.cancel', 'superagent.cancel'])
  link.close(); session.dispose()
})
