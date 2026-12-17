// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { chmod, mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { desktopPhonon, phononHelperProblem, selectDesktopSpeech } from '../src/desktop/main/phonon.js'
import { PHONON_BYTES, PHONON_MODEL, PHONON_SPEAKER, PHONON_VOICE } from '../src/desktop/main/phononManifest.js'
import { phononSpeech } from '../src/desktop/renderer/phononSpeech.js'
import { browserCallOutput } from '../src/mobile/voice/call/browser.js'
import { PlaybackGuard } from '../src/mobile/voice/call/echo.js'
import { waitUntil } from './support/tempWorkspace.js'

const samples = new Float32Array(1920).fill(0.5)
const fallback = async () => ({ sampleRate: 22050, samples: new Float32Array(100) })

test('Phonon pins only English 31M q8 and one selected speaker and rejects corrupt data before starting', async () => {
  expect(PHONON_MODEL.repo).toBe('gradium/phonon-31m-en')
  expect(PHONON_MODEL.files.map(f => f.path)).toEqual(['config.json', 'tokenizer.json', 'model.q8.gguf'])
  expect(PHONON_VOICE).toMatch(/^[a-z]+$/u)
  expect(PHONON_SPEAKER.files).toHaveLength(1)
  expect(PHONON_BYTES).toBe(65051089)
  for (const spec of [PHONON_MODEL, PHONON_SPEAKER]) {
    expect(spec.revision).toMatch(/^[a-f0-9]{40}$/u)
    expect(spec.license).toBe('Apache-2.0')
    for (const file of spec.files) expect(file.sha256).toMatch(/^[a-f0-9]{64}$/u)
  }
  const dir = await mkdtemp(join(tmpdir(), 'phonon-'))
  const fetched: string[] = []
  const service = desktopPhonon('missing', dir, async url => {
    fetched.push(url)
    return new Response(new Uint8Array(PHONON_MODEL.files[0]!.size))
  })
  try {
    expect(await service.prepare()).toBe(false)
    expect(fetched).toEqual(['https://huggingface.co/gradium/phonon-31m-en/resolve/' + PHONON_MODEL.revision + '/config.json'])
    expect(await service.read('x', 'Run the tests.')).toBeNull()
    expect(service.progress().loaded).toBe(0)
  } finally { service.close(); await rm(dir, { recursive: true, force: true }) }
})

test('native voice selection skips a redundant Kokoro download and probes Apple only on fallback', async () => {
  let probes = 0
  const probe = async () => { probes++; return true }
  expect(await selectDesktopSpeech(true, probe)).toEqual({ phonon: true, native: true, recognitionOnly: true, engine: 'phonon' })
  expect(probes).toBe(0)
  expect(await selectDesktopSpeech(false, probe, 'This build has no Phonon voice helper.'))
    .toEqual({ phonon: false, native: true, recognitionOnly: true, engine: 'apple', reason: 'This build has no Phonon voice helper.' })
  expect(probes).toBe(1)
  const fallback = await selectDesktopSpeech(false, null)
  expect(fallback.recognitionOnly).toBe(false)
  expect(fallback.engine).toBe('fallback')
  expect(fallback.reason).toBe('Phonon voice unavailable.')
  expect((await selectDesktopSpeech(false, async () => { throw new Error() })).recognitionOnly).toBe(false)
})

test('Phonon reports why it was not selected: missing helper versus failed verification', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'phonon-why-'))
  const absent = desktopPhonon(null, dir)
  const corrupt = desktopPhonon('missing', dir, async () => new Response(new Uint8Array(PHONON_MODEL.files[0]!.size)))
  try {
    expect(await absent.prepare()).toBe(false)
    expect(absent.failure()).toBe('This build has no Phonon voice helper.')
    expect(await corrupt.prepare()).toBe(false)
    expect(corrupt.failure()).toContain('could not be downloaded or verified')
  } finally { absent.close(); corrupt.close(); await rm(dir, { recursive: true, force: true }) }
})

test('the bundled helper must be a regular executable file; otherwise Phonon reports why and is never ready', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'phonon-helper-'))
  try {
    const missing = join(dir, 'absent'), folder = join(dir, 'folder'), plain = join(dir, 'plain'), ready = join(dir, 'ready')
    await mkdir(folder); await writeFile(plain, 'x'); await chmod(plain, 0o644); await writeFile(ready, '#!/bin/sh\n'); await chmod(ready, 0o755)
    expect(phononHelperProblem(missing)).toContain('no Phonon voice helper')
    expect(phononHelperProblem(folder)).toContain('not a regular file')
    expect(phononHelperProblem(plain)).toContain('not executable')
    expect(phononHelperProblem(ready)).toBeUndefined()
    const reason = phononHelperProblem(plain)!
    const speaker = desktopPhonon(null, dir, undefined, undefined, reason)
    try {
      expect(await speaker.prepare()).toBe(false)
      expect(speaker.failure()).toBe(reason)
      expect(speaker.progress().total).toBe(0)
      const selection = await selectDesktopSpeech(false, null, speaker.failure())
      expect(selection).toMatchObject({ phonon: false, engine: 'fallback', reason })
    } finally { speaker.close() }
  } finally { await rm(dir, { recursive: true, force: true }) }
})

test('a failed first packet selects the existing desktop voice without retrying each sentence', async () => {
  let attempts = 0
  const stream = phononSpeech(async name => { if (name === 'call-phonon') attempts++; return null }, fallback)
  for (const text of ['Hello.', 'Done.']) {
    const frames = []
    for await (const frame of stream(text, new AbortController().signal)) frames.push(frame.sampleRate)
    expect(frames).toEqual([22050])
  }
  expect(attempts).toBe(1)
})

test('streamed playback starts before completion, schedules contiguous packets and aborts the producer and every source', async () => {
  const starts: number[] = [], delays: number[] = [], ids: unknown[] = []
  const hold = Promise.withResolvers<void>()
  let stops = 0, requests = 0, cancelled = false
  const stream = phononSpeech(async (action, p) => {
    ids.push(p.id)
    if (action === 'call-phonon-stop') { cancelled = true; hold.resolve(); return true }
    expect(p.text).toBe(requests === 0 ? 'Speak.' : undefined)
    if (++requests === 3) await hold.promise
    return { samples }
  }, fallback)
  const output = browserCallOutput({
    state: 'running', currentTime: 42, destination: {},
    createBuffer() { return { getChannelData: () => new Float32Array(1920) } },
    createBufferSource() { return { connect() {}, disconnect() {}, start(at: number) { starts.push(at) }, stop() { stops++ } } },
  } as unknown as AudioContext)
  const controller = new AbortController()
  const playing = output.playStream!(stream('Speak.', controller.signal), controller.signal, (chunk, delay) => {
    expect(chunk.sampleRate).toBe(24000)
    delays.push(delay)
  })
  await waitUntil(() => requests === 3)
  expect(starts).toEqual([42, 42.08])
  expect(delays[1]).toBeCloseTo(80)
  controller.abort()
  expect(stops).toBe(2)
  expect(cancelled).toBe(true)
  await playing
  expect(starts).toHaveLength(2)
  expect(new Set(ids).size).toBe(1)
})

test('echo follows the scheduled PCM across packet boundaries and discards never-played future frames', () => {
  let now = 0, seed = 41
  const pcm = Float32Array.from({ length: 2560 }, () => (seed = seed * 16807 % 2147483647) / 2147483647 - 0.5)
  const guard = new PlaybackGuard(() => now)
  guard.start({ samples: pcm.slice(0, 1280), sampleRate: 16000 })
  now = 5
  guard.append({ samples: pcm.slice(1280), sampleRate: 16000 }, 75)
  now = 106
  guard.stop()
  now = 202
  expect(guard.matches(pcm.slice(1031, 1543).map(x => x * 0.21))).toBe(true)
  expect(guard.matches(pcm.slice(1973, 2485))).toBe(false)
})
