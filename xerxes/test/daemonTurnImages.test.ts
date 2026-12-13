// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { ValidationError } from '../src/core/errors.js'
import {
  MAX_TRANSCRIPT_INLINE_IMAGE_BYTES, MAX_TRANSCRIPT_TOTAL_INLINE_IMAGE_BYTES, MAX_TURN_IMAGE_BYTES, MAX_TURN_IMAGES, MAX_TURN_IMAGES_TOTAL_BYTES,
  imageUrlContentParts, validateTurnImages,
} from '../src/daemon/images.js'
import { AgentTurnRunner } from '../src/daemon/turnRunner.js'
import type { CompletionRequest, LlmClient, LlmDelta } from '../src/llms/client.js'
import { DAEMON_SESSION_SCHEMA_VERSION, DaemonTranscriptStore, daemonTranscriptRecord } from '../src/session/daemonTranscript.js'
import { eventFrame, withInMemoryDaemon } from './support/daemonHarness.js'
import { waitUntil, withTempDir } from './support/tempWorkspace.js'

const PNG_BYTES = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 1, 2, 3, 4])
const JPEG_BYTES = new Uint8Array([0xff, 0xd8, 0xff, 0xe0, 0, 16, 1, 2])
const PNG_B64 = Buffer.from(PNG_BYTES).toString('base64')
const JPEG_B64 = Buffer.from(JPEG_BYTES).toString('base64')
const pngUrl = (b64 = PNG_B64) => `data:image/png;base64,${b64}`

test('validateTurnImages accepts a well-formed attachment and canonicalizes it', () => {
  const images = validateTurnImages([{ media_type: 'image/png', data: ` ${PNG_B64}\n` }]); expect(images).toEqual([{ data: PNG_B64, mediaType: 'image/png' }])
  expect(imageUrlContentParts(images)).toEqual([{ type: 'image_url', image_url: { url: pngUrl() } }]); expect(validateTurnImages(undefined)).toEqual([])
})

test('validateTurnImages rejects malformed entries with typed errors', () => {
  expect(() => validateTurnImages('not-an-array')).toThrow(ValidationError)
  expect(() => validateTurnImages([{ media_type: 'image/png', data: '!!!not-base64!!!' }])).toThrow(/valid base64/)
  expect(() => validateTurnImages([{ media_type: 'image/png', data: '' }])).toThrow(ValidationError)
  expect(() => validateTurnImages([{ media_type: 'image/png', data: Buffer.from('hello world').toString('base64') }])).toThrow(/magic-byte/)
  expect(() => validateTurnImages([{ media_type: 'image/webp', data: PNG_B64 }])).toThrow(/sniffs as/)
  expect(() => validateTurnImages(Array.from({ length: MAX_TURN_IMAGES + 1 }, () => ({ media_type: 'image/png', data: PNG_B64 })))).toThrow(/at most/)
})

test('validateTurnImages enforces per-image and per-turn byte caps without truncation', () => {
  const oversized = new Uint8Array(MAX_TURN_IMAGE_BYTES + 1); oversized.set(PNG_BYTES)
  expect(() => validateTurnImages([{ media_type: 'image/png', data: Buffer.from(oversized).toString('base64') }])).toThrow(/per-image limit/)
  const each = new Uint8Array(Math.floor(MAX_TURN_IMAGES_TOTAL_BYTES / 3) + 1); each.set(PNG_BYTES); const encoded = Buffer.from(each).toString('base64'); expect(each.byteLength).toBeLessThanOrEqual(MAX_TURN_IMAGE_BYTES)
  expect(() => validateTurnImages(Array.from({ length: 3 }, () => ({ media_type: 'image/png', data: encoded })))).toThrow(/combined turn limit/)
})

test('daemon turn.submit rejects invalid images at the RPC boundary', () =>
  withInMemoryDaemon(async ({ client }) => {
    const rejected = await client.call('turn.submit', { session_key: 'images-session', text: 'look at this', images: [{ media_type: 'image/png', data: Buffer.from('not an image').toString('base64') }] })
    expect(rejected.ok).toBe(false); expect(String(rejected.error)).toMatch(/magic-byte/)
    const malformed = await client.call('turn.submit', { session_key: 'images-session', text: 'look at this', images: 'nope' })
    expect(malformed.ok).toBe(false); expect(String(malformed.error)).toMatch(/must be an array/)
  }, { prefix: 'xerxes-turn-images-', runtimeOptions: { model: 'protocol-model' } }))

test('turn.submit images reach the provider as image_url parts and round-trip the transcript', () => {
  const requests: CompletionRequest[] = []
  const llm: LlmClient = { async *stream(request): AsyncGenerator<LlmDelta> { requests.push(request); yield { content: 'I see the image.', usage: { inputTokens: 3, outputTokens: 2 } } } }
  return withTempDir(async directory => {
    const transcriptStore = new DaemonTranscriptStore({ currentProjectDirectory: directory, directory: join(directory, 'sessions') })
    await withInMemoryDaemon(async ({ client, runtime }) => {
      const r1 = await client.call('turn.submit', { session_key: 'vision-session', text: 'what is in these images?', images: [{ media_type: 'image/png', data: PNG_B64 }, { media_type: 'image/jpeg', data: JPEG_B64 }] })
      expect(r1).toMatchObject({ ok: true }); await client.next(eventFrame('turn_begin')); await client.next(eventFrame('turn_end'))
      expect(requests).toHaveLength(1); const userMessage = requests[0]!.messages.findLast(m => m.role === 'user')
      expect(userMessage?.content).toEqual([
        { type: 'text', text: 'what is in these images?' },
        { type: 'image_url', image_url: { url: pngUrl() } }, { type: 'image_url', image_url: { url: `data:image/jpeg;base64,${JPEG_B64}` } },
      ])
      const session = runtime.sessionStatus('vision-session'); expect(session).toBeDefined(); const persisted = await transcriptStore.load(session!.id); expect(persisted).toBeDefined()
      expect(persisted!.messages.find(m => m.role === 'user')?.content).toEqual(userMessage?.content); const before = client.eventsOf('turn_end').length
      expect(await client.call('turn.submit', { session_key: session!.id, text: 'and now?' })).toMatchObject({ ok: true })
      await waitUntil(() => client.eventsOf('turn_end').length > before); expect(requests).toHaveLength(2)
      expect(requests[1]!.messages.find(m => m.role === 'user' && Array.isArray(m.content))?.content).toEqual(userMessage?.content)
    }, { prefix: 'xerxes-turn-images-e2e-', runner: new AgentTurnRunner({ llm, model: 'vision-model' }), runtimeOptions: { model: 'vision-model', transcriptStore } })
  }, 'xerxes-turn-images-store-')
})

test('transcript store round-trips structured content and still loads legacy plain-text transcripts', () =>
  withTempDir(async directory => {
    const store = new DaemonTranscriptStore({ currentProjectDirectory: directory, directory })
    const parts = [{ type: 'text', text: 'with image' }, { type: 'image_url', image_url: { url: pngUrl() } }]
    const record = daemonTranscriptRecord({
      agentId: 'default', cwd: directory, extra: {}, format: 'bun-v2', interactionMode: 'code', key: 'aabbccdd',
      messages: [{ role: 'user', content: 'legacy plain text' }, { role: 'assistant', content: 'reply' }, { role: 'user', content: parts, text: 'with image' }],
      metadata: {}, pendingResumeReplays: [], planMode: false, schemaVersion: DAEMON_SESSION_SCHEMA_VERSION, sessionId: 'aabbccdd', thinkingContent: [],
      toolExecutions: [], totalInputTokens: 0, totalOutputTokens: 0, turnCount: 2, updatedAt: new Date().toISOString(), workspace: directory,
    })
    expect(record.schema_version).toBe(DAEMON_SESSION_SCHEMA_VERSION); await writeFile(store.pathFor('aabbccdd'), JSON.stringify(record))
    const loaded = await store.load('aabbccdd'); expect(loaded).toBeDefined(); expect(loaded!.messages[0]?.content).toBe('legacy plain text')
    expect(loaded!.messages[2]?.content).toEqual(parts); expect(loaded!.messages[2]?.text).toBe('with image')
    await writeFile(store.pathFor('bbccddee'), JSON.stringify({ session_id: 'bbccddee', cwd: directory, messages: [{ role: 'user', content: 'old plain user message' }, { role: 'assistant', content: 'old reply' }], turn_count: 1 }))
    const legacy = await store.load('bbccddee'); expect(legacy).toBeDefined(); expect(legacy!.format).toBe('legacy-v1')
    expect(legacy!.messages[0]?.content).toBe('old plain user message')
  }, 'xerxes-transcript-parts-'))

test('session payloads omit oversized inline images but keep provider-facing parts intact', () =>
  withInMemoryDaemon(async ({ client, dir, runtime }) => {
    await client.call('initialize', { session_key: 'image-echo', project_dir: dir }); await client.next(eventFrame('init_done')); await client.next(eventFrame('status_update'))
    const hugeBytes = new Uint8Array(Math.ceil(MAX_TRANSCRIPT_INLINE_IMAGE_BYTES * 0.85)); hugeBytes.set(PNG_BYTES)
    const hugeB64 = Buffer.from(hugeBytes).toString('base64'), session = runtime.sessionStatus('image-echo')!
    session.messages.push(
      { role: 'user', content: [{ type: 'text', text: 'look at this' }, { type: 'image_url', image_url: { url: pngUrl() } }, { type: 'image_url', image_url: { url: pngUrl(hugeB64) } }], text: 'look at this' },
      { role: 'assistant', content: 'I see it.' },
    )
    const opened = await client.call('session.open', { session_key: 'image-echo' }); expect(opened.ok).toBe(true)
    const echoed = opened.session as Record<string, unknown>; expect(echoed.message_count).toBe(2)
    const transcript = echoed.transcript as Array<Record<string, unknown>>; expect(transcript).toHaveLength(2)
    const userParts = transcript[0]?.content as Array<Record<string, unknown>>; expect(userParts).toHaveLength(3)
    expect(userParts[1]).toEqual({ type: 'image_url', image_url: { url: pngUrl() } }); expect(userParts[2]?.type).toBe('text')
    expect(String(userParts[2]?.text)).toMatch(/^\[image omitted: \d+ KB\]$/); expect(echoed.transcript_images_omitted).toBe(1)
    expect(JSON.stringify(opened)).not.toContain(hugeB64.slice(0, 64))
    expect((session.messages[0]?.content as Array<Record<string, unknown>>)[2]).toEqual({ type: 'image_url', image_url: { url: pngUrl(hugeB64) } })
  }, { prefix: 'xerxes-transcript-omit-', runtimeOptions: { model: 'vision-model' } }))

test('a whole-projection ceiling keeps many legal per-turn images from wedging session.open', () =>
  withInMemoryDaemon(async ({ client, dir, runtime }) => {
    await client.call('initialize', { session_key: 'image-flood', project_dir: dir }); await client.next(eventFrame('init_done')); await client.next(eventFrame('status_update')); const heavyBytes = new Uint8Array(100_000); heavyBytes.set(PNG_BYTES)
    const heavyUrl = pngUrl(Buffer.from(heavyBytes).toString('base64')), urlBytes = Buffer.byteLength(heavyUrl, 'utf8')
    expect(urlBytes).toBeLessThanOrEqual(MAX_TRANSCRIPT_INLINE_IMAGE_BYTES); const turnCount = 20, session = runtime.sessionStatus('image-flood')!
    for (let i = 0; i < turnCount; i += 1) {
      session.messages.push({ role: 'user', content: [{ type: 'text', text: `turn ${i} screenshot` }, { type: 'image_url', image_url: { url: heavyUrl } }], text: `turn ${i} screenshot` })
    }
    const opened = await client.call('session.open', { session_key: 'image-flood' }); expect(opened.ok).toBe(true)
    const expectedKept = Math.floor(MAX_TRANSCRIPT_TOTAL_INLINE_IMAGE_BYTES / urlBytes); expect(expectedKept).toBeGreaterThan(0); expect(expectedKept).toBeLessThan(turnCount); const echoed = opened.session as Record<string, unknown>
    expect(Number(echoed.message_count ?? -1)).toBe(turnCount); expect(echoed.transcript_images_omitted).toBe(turnCount - expectedKept)
    const transcript = echoed.transcript as Array<Record<string, unknown>>; const oldestParts = transcript[0]?.content as Array<Record<string, unknown>>; expect(oldestParts[1]?.type).toBe('text')
    expect(String(oldestParts[1]?.text)).toMatch(/^\[image omitted: \d+ KB\]$/)
    expect((transcript[turnCount - 1]?.content as Array<Record<string, unknown>>)[1]).toEqual({ type: 'image_url', image_url: { url: heavyUrl } })
    expect(JSON.stringify(opened).length).toBeLessThan(MAX_TRANSCRIPT_TOTAL_INLINE_IMAGE_BYTES * 2)
    for (const m of session.messages) expect((m.content as Array<{ image_url?: { url?: string } }>)[1]?.image_url?.url).toBe(heavyUrl)
  }, { prefix: 'xerxes-transcript-total-cap-', runtimeOptions: { model: 'vision-model' } }))

test('a single message carrying 3 ~140 KB screenshots keeps all 3 inline images without omitting #2 and #3', () =>
  withInMemoryDaemon(async ({ client, dir, runtime }) => {
    await client.call('initialize', { session_key: 'three-shots', project_dir: dir }); await client.next(eventFrame('init_done')); await client.next(eventFrame('status_update')); const shotBytes = new Uint8Array(105_000); shotBytes.set(PNG_BYTES)
    const shotUrl = pngUrl(Buffer.from(shotBytes).toString('base64')), session = runtime.sessionStatus('three-shots')!
    session.messages.push({
      role: 'user', text: 'all three screenshots',
      content: [{ type: 'text', text: 'all three screenshots' }, { type: 'image_url', image_url: { url: shotUrl } }, { type: 'image_url', image_url: { url: shotUrl } }, { type: 'image_url', image_url: { url: shotUrl } }],
    })
    const echoed = (await client.call('session.open', { session_key: 'three-shots' })).session as Record<string, unknown>
    expect(echoed.transcript_images_omitted).toBeUndefined()
    const parts = ((echoed.transcript as Array<Record<string, unknown>>)[0]?.content ?? []) as Array<{ type?: string }>
    expect(parts.filter(p => p.type === 'image_url')).toHaveLength(3)
  }, { prefix: 'xerxes-three-shots-', runtimeOptions: { model: 'vision-model' } }))
