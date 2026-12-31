// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, expect, test } from 'bun:test'
import { createHash } from 'node:crypto'
import { mkdtemp, readdir, readFile, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { renderToStaticMarkup } from 'react-dom/server'

import { LiveSpeech } from '../src/desktop/main/liveSpeech.js'
import { LocalSpeech, type LaunchSpeech, type SpeechRequest } from '../src/desktop/main/localSpeech.js'
import { SpeechModelStore } from '../src/desktop/main/speechModel.js'
import { desktopDictation } from '../src/desktop/main/voice.js'
import { captureLive } from '../src/desktop/renderer/liveDictation.js'
import type { Recording } from '../src/desktop/renderer/voiceInput.js'
import { SpeechModelRow } from '../src/desktop/renderer/VoiceSettings.js'

const signal = new AbortController().signal, pcm = new Uint8Array([1, 0, 2, 0])
const folders: string[] = []
afterEach(async () => { for (const f of folders.splice(0)) await rm(f, { recursive: true, force: true }) })

async function store(body: BodyInit | ReadableStream<Uint8Array>, options: { free?: number; stallMs?: number; sha256?: string; status?: number } = {}) {
  const directory = await mkdtemp(join(tmpdir(), 'xerxes-speech-')); folders.push(directory)
  const urls: string[] = []
  const models = new SpeechModelStore({
    directory, files: [{ name: 'model.gguf', url: 'https://models.invalid/model.gguf', size: 5, sha256: options.sha256 ?? createHash('sha256').update('model').digest('hex') }],
    freeBytes: async () => options.free ?? 1e12, ...(options.stallMs ? { stallMs: options.stallMs } : {}),
    fetch: async (url, init) => {
      urls.push(url)
      if (body instanceof ReadableStream) init?.signal?.addEventListener('abort', () => { void body.cancel().catch(() => {}) })
      return new Response(body as BodyInit, { status: options.status ?? 200 })
    },
  })
  const settled = async () => { for (let i = 0; i < 200; i++) { const s = await models.state(); if (s.phase !== 'downloading') return s; await Bun.sleep(5) } throw new Error('download never settled') }
  return { models, directory, urls, settled }
}

test('the model downloads only on request and is usable only after its checksum matches', async () => {
  const good = await store('model')
  expect(await good.models.state()).toEqual({ phase: 'missing', total: 5 })
  expect(good.urls).toEqual([])
  good.models.start(); good.models.start()
  expect(await good.settled()).toEqual({ phase: 'ready', total: 5 })
  expect(good.urls).toHaveLength(1)
  expect(await readFile(good.models.paths[0]!, 'utf8')).toBe('model')
  await good.models.remove()
  expect(await good.models.state()).toEqual({ phase: 'missing', total: 5 })
})

test('corrupt, short, oversized, refused and no-space downloads leave nothing behind', async () => {
  for (const [body, options, message] of [
    ['wrong', {}, 'does not match'], ['mod', {}, 'incomplete'], ['model!', {}, 'does not match'],
    ['model', { status: 503 }, '503'], ['model', { free: 5 }, 'disk space'],
  ] as const) {
    const bad = await store(body, options)
    bad.models.start()
    const state = await bad.settled()
    expect(state.phase).toBe('error')
    expect(state.phase === 'error' && state.message).toContain(message)
    expect(await readdir(bad.directory)).toEqual([])
  }
})

test('a stalled download reports an error and a cancelled one does not', async () => {
  const stalled = await store(new ReadableStream<Uint8Array>({ start(c) { c.enqueue(new Uint8Array([109])) } }), { stallMs: 30 })
  stalled.models.start()
  expect(await stalled.settled()).toMatchObject({ phase: 'error', message: expect.stringContaining('stopped responding') })
  const cancelled = await store(new ReadableStream<Uint8Array>({ start(c) { c.enqueue(new Uint8Array([109])) } }))
  cancelled.models.start(); await Bun.sleep(20)
  await cancelled.models.cancel()
  expect(await cancelled.models.state()).toEqual({ phase: 'missing', total: 5 })
  expect(await readdir(cancelled.directory)).toEqual([])
})

/** undefined from reply() means the helper never answers. */
function helper(reply: (request: SpeechRequest) => string | null | Error | undefined = r => (r.action === 'audio' ? 'live' : r.action === 'finish' || r.action === 'transcribe' ? 'final' : null)) {
  const seen: string[] = [], state = { launches: 0, kills: 0, crash: (_detail: string) => {} }
  const launch: LaunchSpeech = (onReply, onExit) => {
    state.launches++; state.crash = onExit
    return {
      send(request) {
        seen.push(request.action)
        const value = reply(request)
        if (value !== undefined) queueMicrotask(() => onReply(value instanceof Error ? { id: request.id, error: value.message } : { id: request.id, text: value }))
      },
      kill() { state.kills++ },
    }
  }
  return { launch, seen, state }
}
const speech = (h: ReturnType<typeof helper>, extra = {}) => new LocalSpeech({ launch: h.launch, model: async () => '/model.gguf', ...extra })

test('audio waits for the model, and later recordings reuse the loaded process', async () => {
  const h = helper(), local = speech(h)
  for (let take = 0; take < 2; take++) {
    const pipe = local.open()
    expect(await pipe.write(pcm)).toBe('live')
    expect(await pipe.finish()).toBe('final')
  }
  expect(h.seen).toEqual(['load', 'start', 'audio', 'finish', 'start', 'audio', 'finish'])
  expect(h.state.launches).toBe(1)
  local.stop()
})

test('only one window dictates at a time, and cancelling frees the engine', async () => {
  const h = helper(), local = speech(h), first = local.open()
  await first.write(pcm)
  expect(() => local.open()).toThrow('Another window')
  await expect(local.transcribe(pcm)).rejects.toThrow('Another window')
  first.cancel()
  await expect(first.done).rejects.toThrow('stopped')
  expect(h.seen.at(-1)).toBe('cancel')
  const second = local.open()
  await second.write(pcm)
  expect(await second.finish()).toBe('final')
  local.stop()
})

test('a crash or a hang fails the recording clearly and the next one starts a new process', async () => {
  let hang = true
  const h = helper(r => (r.action === 'audio' && hang ? undefined : r.action === 'transcribe' ? 'recovered' : null)), local = speech(h, { replyMs: 30 })
  await expect(local.open().write(pcm)).rejects.toThrow('stopped responding')
  expect(h.state.kills).toBe(1)
  const crashed = local.open(), writing = crashed.write(pcm)
  await Bun.sleep(5)
  h.state.crash('signal 11')
  await expect(writing).rejects.toThrow('stopped unexpectedly')
  hang = false
  expect(await local.transcribe(pcm)).toBe('recovered')
  expect(h.state.launches).toBe(3)
  local.stop()
})

test('the process ends when idle but never during a recording', async () => {
  const h = helper(), local = speech(h, { idleMs: 25 }), pipe = local.open()
  await pipe.write(pcm); await Bun.sleep(60)
  expect(h.state.kills).toBe(0)
  await pipe.finish(); await Bun.sleep(60)
  expect(h.state.kills).toBe(1)
})

test('a failed load is reported and can be retried', async () => {
  let broken = true
  const h = helper(r => (r.action === 'load' && broken ? new Error('bad model') : r.action === 'transcribe' ? 'ok' : null)), local = speech(h)
  await expect(local.transcribe(pcm)).rejects.toThrow('bad model')
  broken = false
  expect(await local.transcribe(pcm)).toBe('ok')
  local.stop()
})

test('Parakeet never falls through to Apple Speech or the configured provider', async () => {
  const env = { XERXES_DICTATION_API_KEY: 'test-only', XERXES_DICTATION_BASE_URL: 'https://transcriber.invalid/v1' }
  const apple = async () => { throw new Error('Apple must not run') }
  const request = { engine: 'parakeet', mediaType: 'audio/pcm', bytes: pcm }
  await expect(desktopDictation('check', request, signal, env, '/fixed', apple, null)).rejects.toThrow('does not include')
  const missing = speech(helper(), { model: async () => { throw new Error('Download the model first') } })
  await expect(desktopDictation('check', request, signal, env, '/fixed', apple, missing)).rejects.toThrow('Download the model')
  const h = helper(), local = speech(h)
  expect(await desktopDictation('check', request, signal, env, '/fixed', apple, local)).toBe(true)
  expect(await desktopDictation('transcribe', request, signal, env, '/fixed', apple, local)).toBe('final')
  await expect(desktopDictation('transcribe', { ...request, bytes: new Uint8Array(3) }, signal, env, '/fixed', apple, local)).rejects.toThrow('Invalid microphone')
  local.stop()
  const live = new LiveSpeech(() => { throw new Error('Apple must not run') })
  await expect(live.handle('stream-start', { id: 'a', engine: 'parakeet' }, '/fixed')).rejects.toThrow('unavailable')
})

test('audio that arrives just after stop is still recorded and recognized', async () => {
  const prior = new Map<string, PropertyDescriptor | undefined>()
  const install = (k: string, value: unknown) => { prior.set(k, Object.getOwnPropertyDescriptor(globalThis, k)); Object.defineProperty(globalThis, k, { configurable: true, value }) }
  let port!: { onmessage?: (e: { data: Float32Array }) => void; close(): void }
  class Context { sampleRate = 16000; state = 'running'; audioWorklet = { async addModule() {} }; createMediaStreamSource() { return { connect() {}, disconnect() {} } }; async resume() {}; async close() {} }
  class Tap { port = port = { close() {} }; constructor(readonly context: Context) {} }
  try {
    install('location', { href: 'file:///renderer/index.html' }); install('AudioContext', Context); install('AudioWorkletNode', Tap)
    const sent: number[] = []
    let current: Recording | undefined
    const result = captureLive({ getAudioTracks: () => [] } as unknown as MediaStream, signal, step => { if (typeof step === 'object') current = step },
      async (action, data) => { if (action === 'stream-audio') sent.push((data?.bytes as Uint8Array).byteLength); return null }, '', () => {}, 300_000)
    await Bun.sleep(5)
    port.onmessage?.({ data: new Float32Array(320).fill(0.1) })
    current!.stop()
    port.onmessage?.({ data: new Float32Array(320).fill(0.1) })
    const take = await result
    expect(take?.samples).toHaveLength(640)
    await take?.preview.finish()
    expect(sent).toEqual([1280])
  } finally {
    for (const [k, d] of prior) if (d) Object.defineProperty(globalThis, k, d); else Reflect.deleteProperty(globalThis, k)
  }
})

test('settings show the download size, progress, failure and removal', () => {
  const show = (state: Parameters<typeof SpeechModelRow>[0]['state']) => renderToStaticMarkup(<SpeechModelRow state={state} onAction={() => {}} />)
  expect(show({ phase: 'missing', total: 731_357_568 })).toContain('Download 731 MB once')
  expect(show({ phase: 'downloading', total: 731_357_568, received: 120_000_000 })).toContain('Downloading 120 of 731 MB')
  expect(show({ phase: 'error', total: 1, message: 'Not enough disk space' })).toContain('role="alert"')
  expect(show({ phase: 'ready', total: 731_357_568 })).toContain('Remove speech model')
  expect(show(null)).not.toContain('<button')
})
