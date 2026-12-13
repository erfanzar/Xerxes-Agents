// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, beforeEach, describe, expect, test } from 'bun:test'
import { createHash } from 'node:crypto'
import { mkdtemp, readdir, rm, stat, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { DownloadError, ensureModelFile, useExistingModelFile, type FetchPort } from '../src/local/download.js'

let dir: string
beforeEach(async () => { dir = await mkdtemp(join(tmpdir(), 'xerxes-local-dl-')) })
afterEach(async () => { await rm(dir, { recursive: true, force: true }) })

const sha = (bytes: Uint8Array) => createHash('sha256').update(bytes).digest('hex')
const payload = new TextEncoder().encode('GGUF-fake-model-bytes'.repeat(100))
const files = async () => (await readdir(dir)).sort()
const failOf = (p: Promise<unknown>) => p.catch((e: unknown) => e) as Promise<DownloadError>

function chunked(bytes: Uint8Array, size = 256): ReadableStream<Uint8Array> {
  let offset = 0
  return new ReadableStream({ pull(c) { if (offset >= bytes.byteLength) return c.close(); c.enqueue(bytes.slice(offset, offset + size)); offset += size } })
}

function fetchOf(bytes: Uint8Array, headers: Record<string, string> = {}): { port: FetchPort; urls: string[] } {
  const urls: string[] = []
  return { urls, port: async url => { urls.push(url); return new Response(chunked(bytes), { status: 200, headers }) } }
}

describe('ensureModelFile', () => {
  test('streams, verifies and publishes atomically, reporting progress', async () => {
    const { port } = fetchOf(payload, { 'content-length': String(payload.byteLength) }), seen: number[] = []
    const file = await ensureModelFile({ destDir: dir, fileName: 'm.gguf', source: { url: 'https://models.test/m.gguf', sha256: sha(payload), bytes: payload.byteLength }, fetch: port, onProgress: p => seen.push(p.receivedBytes) })
    expect(file).toMatchObject({ path: join(dir, 'm.gguf'), bytes: payload.byteLength, reused: false })
    expect((await stat(join(dir, 'm.gguf'))).size).toBe(payload.byteLength); expect(seen.length).toBeGreaterThan(1)
    expect(seen.at(-1)).toBe(payload.byteLength); expect((await files()).filter(n => n.includes('.part-'))).toEqual([])
  })

  test('an already verified file is reused without any request', async () => {
    const source = { url: 'https://models.test/m.gguf', sha256: sha(payload), bytes: payload.byteLength }
    await ensureModelFile({ destDir: dir, fileName: 'm.gguf', source, fetch: fetchOf(payload).port })
    const second = fetchOf(new Uint8Array([1]))
    expect((await ensureModelFile({ destDir: dir, fileName: 'm.gguf', source, fetch: second.port })).reused).toBe(true); expect(second.urls).toEqual([])
  })

  test('hash mismatch publishes nothing and leaves no temp file', async () => {
    const err = await failOf(ensureModelFile({ destDir: dir, fileName: 'm.gguf', source: { url: 'https://models.test/m.gguf', sha256: 'f'.repeat(64) }, fetch: fetchOf(payload).port }))
    expect(err).toBeInstanceOf(DownloadError); expect(err.code).toBe('HASH_MISMATCH'); expect(await files()).toEqual([])
  })

  test('a body larger than the declared size is refused mid-stream', async () => {
    const err = await failOf(ensureModelFile({ destDir: dir, fileName: 'm.gguf', source: { url: 'https://models.test/m.gguf', sha256: sha(payload), bytes: 100 }, fetch: fetchOf(payload).port }))
    expect(err.code).toBe('TOO_LARGE'); expect(await files()).toEqual([])
  })

  test('an oversize content-length is refused before reading the body', async () => {
    const err = await failOf(ensureModelFile({ destDir: dir, fileName: 'm.gguf', source: { url: 'https://models.test/m.gguf', sha256: sha(payload), bytes: payload.byteLength }, fetch: fetchOf(payload, { 'content-length': '999999999' }).port }))
    expect(err.code).toBe('TOO_LARGE'); expect(await files()).toEqual([])
  })

  test('a short body is a size mismatch', async () => {
    const err = await failOf(ensureModelFile({ destDir: dir, fileName: 'm.gguf', source: { url: 'https://models.test/m.gguf', sha256: sha(payload), bytes: payload.byteLength + 10 }, fetch: fetchOf(payload).port }))
    expect(err.code).toBe('SIZE_MISMATCH'); expect(await files()).toEqual([])
  })

  test('non-https sources are refused without any request', async () => {
    const { port, urls } = fetchOf(payload)
    const err = await failOf(ensureModelFile({ destDir: dir, fileName: 'm.gguf', source: { url: 'http://models.test/m.gguf', sha256: sha(payload) }, fetch: port }))
    expect(err.code).toBe('INSECURE_URL'); expect(urls).toEqual([])
  })

  test('a redirect to http is refused', async () => {
    const err = await failOf(ensureModelFile({ destDir: dir, fileName: 'm.gguf', source: { url: 'https://models.test/m.gguf', sha256: sha(payload) }, fetch: async () => new Response(null, { status: 302, headers: { location: 'http://evil.test/m.gguf' } }) }))
    expect(err.code).toBe('INSECURE_URL')
  })

  test('an https redirect is followed and non-200 is an actionable error', async () => {
    const calls: string[] = []
    const port: FetchPort = async url => { calls.push(url); return url === 'https://models.test/m.gguf' ? new Response(null, { status: 302, headers: { location: 'https://cdn.test/blob' } }) : new Response(chunked(payload), { status: 200 }) }
    const file = await ensureModelFile({ destDir: dir, fileName: 'm.gguf', source: { url: 'https://models.test/m.gguf', sha256: sha(payload) }, fetch: port })
    expect(calls).toEqual(['https://models.test/m.gguf', 'https://cdn.test/blob']); expect(file.bytes).toBe(payload.byteLength)
    const err = await failOf(ensureModelFile({ destDir: dir, fileName: 'other.gguf', source: { url: 'https://models.test/x.gguf', sha256: sha(payload) }, fetch: async () => new Response('no', { status: 404 }) }))
    expect(err.code).toBe('HTTP_STATUS'); expect(err.message).toContain('local.models')
  })

  test('a network failure is typed', async () => {
    const err = await failOf(ensureModelFile({ destDir: dir, fileName: 'm.gguf', source: { url: 'https://models.test/m.gguf', sha256: sha(payload) }, fetch: async () => { throw new Error('ECONNRESET') } }))
    expect(err.code).toBe('NETWORK')
  })
})

describe('useExistingModelFile', () => {
  test('accepts a real GGUF file', async () => {
    const path = join(dir, 'mine.gguf')
    await writeFile(path, Buffer.concat([Buffer.from('GGUF'), Buffer.alloc(16)]))
    expect(await useExistingModelFile(path)).toEqual({ path, bytes: 20 })
  })

  test('rejects missing files and non-GGUF content', async () => {
    expect((await failOf(useExistingModelFile(join(dir, 'nope.gguf')))).code).toBe('FILE_NOT_FOUND')
    const fake = join(dir, 'fake.gguf'); await writeFile(fake, 'not a model')
    expect((await failOf(useExistingModelFile(fake))).code).toBe('NOT_GGUF')
  })
})
