// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, describe, expect, test } from 'bun:test'
import { mkdir } from 'node:fs/promises'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'

import { HUB_SPEECH_MAX_BYTES, HUB_SPEECH_MEDIA_TYPE, HUB_SPEECH_PATH } from '../src/client/hubSpeech.js'
import { isRelayHttpPathAllowed } from '../src/client/relayProtocol.js'
import { createBuiltInSpeech, HubSpeechError, speechAppDirectory, type HubSpeech } from '../src/hub/voice/builtInSpeech.js'
import { disposeAll, startFixture, tempDir } from './hubHarness.js'

afterEach(disposeAll)

const never = new AbortController().signal
const failureOf = (work: Promise<unknown>): Promise<unknown> => work.then(() => 'no failure', (e: unknown) => e instanceof HubSpeechError ? e.code : e)
const withEngine = (transcribe: (language: unknown, pcm: Uint8Array, signal: AbortSignal) => Promise<string>, timeoutMs?: number): HubSpeech =>
  createBuiltInSpeech({ modelsDirectory: '/unused', appDirectory: null, engine: { transcribe }, ...(timeoutMs === undefined ? {} : { timeoutMs }) })

describe('speech recognized on the Hub Mac', () => {
  test('detects the language and adds silence around the recording', async () => {
    const calls: { language: unknown; pcm: Uint8Array }[] = []
    const speech = withEngine(async (language, pcm) => { calls.push({ language, pcm }); return ' Stop! ' })
    expect(await speech.transcribe(new Uint8Array([1, 2, 3, 4]), never)).toBe('Stop!')
    expect(calls[0]!.language).toBe('')
    expect(calls[0]!.pcm.length).toBe(4 + 32_000)
    expect([...calls[0]!.pcm.subarray(16_000, 16_004)]).toEqual([1, 2, 3, 4])
    expect(calls[0]!.pcm.reduce((sum, byte) => sum + byte, 0)).toBe(10)
  })

  test('refuses bad audio, and says so when this build has no speech engine', async () => {
    const speech = withEngine(async () => 'x')
    for (const size of [0, 3, HUB_SPEECH_MAX_BYTES + 2]) expect(await failureOf(speech.transcribe(new Uint8Array(size), never))).toBe('invalid_audio')
    const none = createBuiltInSpeech({ modelsDirectory: '/unused', appDirectory: null })
    expect(none.available).toBe(false)
    expect(await failureOf(none.transcribe(new Uint8Array(2), never))).toBe('speech_unavailable')
  })

  test('names a language it cannot write, hides engine details, and stops when it takes too long', async () => {
    const german = withEngine(async () => { throw new Error('This sounds like German. Choose that language or another method in Settings → Voice.') })
    await expect(german.transcribe(new Uint8Array(2), never)).rejects.toThrow('This sounds like German. Download that language')
    const broken = withEngine(async () => { throw new Error('/Users/someone/private: bad model') })
    await expect(broken.transcribe(new Uint8Array(2), never)).rejects.toThrow('Speech recognition stopped on your Mac. Try again.')
    const slow = withEngine((_l, _p, signal) => new Promise((_r, reject) => signal.addEventListener('abort', () => reject(new Error('stopped')))), 10)
    expect(await failureOf(slow.transcribe(new Uint8Array(2), never))).toBe('speech_timeout')
  })

  test('runs at most two recordings at once and frees the place afterwards', async () => {
    const waiting: (() => void)[] = []
    const speech = withEngine(() => new Promise(resolve => waiting.push(() => resolve('ok'))))
    const first = [speech.transcribe(new Uint8Array(2), never), speech.transcribe(new Uint8Array(2), never)]
    expect(await failureOf(speech.transcribe(new Uint8Array(2), never))).toBe('speech_busy')
    for (const finish of waiting.splice(0)) finish()
    expect(await Promise.all(first)).toEqual(['ok', 'ok'])
    const next = speech.transcribe(new Uint8Array(2), never); waiting[0]!()
    expect(await next).toBe('ok')
  })

  test('finds the helper beside the runtime inside the Mac app', async () => {
    const resources = await tempDir('xh-speech-'), entry = pathToFileURL(join(resources, 'runtime', 'cli.js')).href
    expect(speechAppDirectory(entry)).toBeNull()
    await mkdir(join(resources, 'app', 'asr'), { recursive: true }); await Bun.write(join(resources, 'app', 'xerxes-tinyasr'), '')
    expect(speechAppDirectory(entry)).toBe(join(resources, 'app'))
  })
})

describe('the Hub speech address', () => {
  async function hubWith(speech?: HubSpeech) {
    const errors: string[] = []
    const hub = await startFixture({ server: { ...(speech ? { speech } : {}), onError: (e, context) => errors.push(`${context}: ${String(e)}`) } })
    const send = (who: string | undefined, init: { body?: Uint8Array<ArrayBuffer>; type?: string; origin?: string; method?: string } = {}) => fetch(hub.url(HUB_SPEECH_PATH), {
      method: init.method ?? 'POST', headers: { origin: init.origin ?? `http://127.0.0.1:${hub.port}`, 'content-type': init.type ?? HUB_SPEECH_MEDIA_TYPE, ...(who ? { cookie: `who=${who}` } : {}) },
      ...(init.method === 'GET' ? {} : { body: init.body ?? new Uint8Array(4) }),
    })
    return { hub, send, errors }
  }

  test('serves only the signed-in owner, from the Hub page', async () => {
    let heard = 0
    const { send } = await hubWith({ available: true, transcribe: async () => { heard += 1; return 'hello' } })
    expect((await send(undefined)).status).toBe(401)
    for (const who of ['alice', 'viewer', 'guest', 'robot']) { expect((await send(who)).status).toBe(403); expect((await send(who, { method: 'GET' })).status).toBe(403) }
    expect((await send('owner', { origin: 'https://evil.example' })).status).toBe(403)
    expect(heard).toBe(0)
    const ok = await send('owner')
    expect([ok.status, ok.headers.get('cache-control'), await ok.json()]).toEqual([200, 'no-store', { text: 'hello' }])
    expect(await (await send('owner', { method: 'GET' })).json()).toEqual({ available: true })
  })

  test('refuses long recordings, other formats and too many requests before recognizing anything', async () => {
    let heard = 0
    const { send } = await hubWith({ available: true, transcribe: async () => { heard += 1; return '' } })
    expect((await send('owner', { body: new Uint8Array(HUB_SPEECH_MAX_BYTES + 2) })).status).toBe(413)
    expect((await send('owner', { type: 'audio/webm' })).status).toBe(415)
    expect(heard).toBe(0)
    const statuses: number[] = []
    for (let i = 0; i < 61; i++) statuses.push((await send('owner')).status)
    expect(statuses.at(0)).toBe(200); expect(statuses.at(-1)).toBe(429)
  })

  test('says plainly when this Hub has no speech engine, and never logs what was said', async () => {
    const none = await hubWith()
    const refused = await none.send('owner')
    expect(refused.status).toBe(503); expect(await refused.json()).toMatchObject({ error: 'speech_unavailable', message: expect.stringContaining('Xerxes app on a Mac') })
    expect(await (await none.send('owner', { method: 'GET' })).json()).toMatchObject({ available: false })
    const broken = await hubWith(withEngine(async () => { throw new Error('secret words') }))
    const failed = await broken.send('owner')
    expect(failed.status).toBe(500); expect(JSON.stringify(await failed.json())).not.toContain('secret words')
    expect(broken.errors).toHaveLength(1); expect(broken.errors[0]).not.toContain('secret words')
  })

  test('is not reachable through the relay', () => { expect(isRelayHttpPathAllowed(HUB_SPEECH_PATH)).toBe(false) })
})
