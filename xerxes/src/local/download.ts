// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { randomBytes } from 'node:crypto'
import { mkdir, open, readdir, rename, rm, stat } from 'node:fs/promises'
import { basename, dirname, join, resolve } from 'node:path'

import { XerxesError } from '../core/errors.js'
import { errorMessage, isRecord } from '../core/parse.js'
import type { ModelSource } from './catalog.js'
import { readStateJson, writePrivateJson } from './shared.js'

export type DownloadErrorCode =
  | 'BAD_SOURCE' | 'INSECURE_URL' | 'HTTP_STATUS' | 'NETWORK'
  | 'TOO_LARGE' | 'SIZE_MISMATCH' | 'HASH_MISMATCH' | 'ABORTED' | 'FILE_NOT_FOUND' | 'NOT_GGUF'

export class DownloadError extends XerxesError {
  readonly code: DownloadErrorCode
  constructor(code: DownloadErrorCode, message: string, details: Record<string, unknown> = {}, cause?: unknown) {
    super(message, { code, ...details }, cause === undefined ? {} : { cause })
    this.code = code
  }
}

export type FetchPort = (url: string, init: { readonly signal?: AbortSignal; readonly redirect: 'manual'; readonly headers?: Readonly<Record<string, string>> }) => Promise<Response>
export interface DownloadProgress { readonly receivedBytes: number; readonly totalBytes?: number }
export interface EnsureModelOptions {
  readonly destDir: string; readonly fileName: string; readonly source: ModelSource; readonly fetch: FetchPort
  readonly onProgress?: (progress: DownloadProgress) => void; readonly signal?: AbortSignal; readonly maxRedirects?: number
}
export interface ModelFile { readonly path: string; readonly bytes: number; readonly sha256: string; readonly reused: boolean }

interface Sidecar { readonly sha256: string; readonly size: number; readonly mtimeMs: number }
const SHA256_PATTERN = /^[0-9a-f]{64}$/i, DEFAULT_MAX_REDIRECTS = 5
const isSidecar = (v: unknown): v is Sidecar => isRecord(v) && typeof v.sha256 === 'string' && typeof v.size === 'number' && typeof v.mtimeMs === 'number'

function assertHttps(url: string): URL {
  let parsed: URL
  try { parsed = new URL(url) } catch { throw new DownloadError('BAD_SOURCE', `Model URL is not a valid URL: ${url}`) }
  if (parsed.protocol !== 'https:') throw new DownloadError('INSECURE_URL', `Refusing to download a model over ${parsed.protocol.replace(':', '')}; the URL must use https (got ${parsed.origin}).`, { url: parsed.origin })
  return parsed
}

async function writeSidecar(file: string, sha256: string): Promise<void> {
  const { size, mtimeMs } = await stat(file)
  await writePrivateJson(`${file}.verified`, { sha256, size, mtimeMs })
}

export async function hashFile(path: string): Promise<string> {
  const hash = new Bun.CryptoHasher('sha256'), reader = Bun.file(path).stream().getReader()
  try {
    for (;;) { const { done, value } = await reader.read(); if (done) return hash.digest('hex'); hash.update(value) }
  } finally { reader.releaseLock() }
}

export async function verifyModelFile(path: string, source: ModelSource): Promise<{ present: boolean; verified: boolean; bytes?: number }> {
  let info
  try { info = await stat(path) } catch { return { present: false, verified: false } }
  if (!info.isFile()) return { present: false, verified: false }
  const expected = source.sha256.toLowerCase()
  if (source.bytes !== undefined && info.size !== source.bytes) return { present: true, verified: false, bytes: info.size }
  const sc = await readStateJson(`${path}.verified`, isSidecar)
  if (sc && sc.sha256 === expected && sc.size === info.size && sc.mtimeMs === info.mtimeMs) return { present: true, verified: true, bytes: info.size }
  const actual = await hashFile(path)
  if (actual !== expected) return { present: true, verified: false, bytes: info.size }
  await writeSidecar(path, actual)
  return { present: true, verified: true, bytes: info.size }
}

/**
 * Partial downloads are named for the process writing them. One left by a cancel, a lost connection or a crash is taken
 * over by renaming it, so two processes never write to the same file.
 */
async function claimPartial(dest: string, mine: string): Promise<number> {
  const prefix = `${basename(dest)}.part-`, folder = dirname(dest)
  let best: { path: string; size: number } | undefined
  for (const name of await readdir(folder)) {
    if (!name.startsWith(prefix)) continue
    const owner = Number(/^(\d+)-/.exec(name.slice(prefix.length))?.[1] ?? 0)
    if (owner > 0 && isAlive(owner)) continue
    const path = join(folder, name), size = (await stat(path).catch(() => undefined))?.size ?? 0
    if (best === undefined || size > best.size) { if (best) await rm(best.path, { force: true }); best = { path, size } } else await rm(path, { force: true })
  }
  if (best === undefined || best.size === 0) { if (best) await rm(best.path, { force: true }); return 0 }
  try { await rename(best.path, mine); return best.size } catch { return 0 }
}
const isAlive = (pid: number): boolean => { try { process.kill(pid, 0); return true } catch (e) { return (e as NodeJS.ErrnoException).code === 'EPERM' } }

async function openResponse(options: EnsureModelOptions, from = 0): Promise<Response> {
  const max = options.maxRedirects ?? DEFAULT_MAX_REDIRECTS
  let url = assertHttps(options.source.url).toString()
  for (let hop = 0; hop <= max; hop += 1) {
    let res: Response
    try { res = await options.fetch(url, { redirect: 'manual', ...(from > 0 ? { headers: { range: `bytes=${from}-` } } : {}), ...(options.signal === undefined ? {} : { signal: options.signal }) }) }
    catch (error) {
      if (options.signal?.aborted) throw new DownloadError('ABORTED', 'Model download was cancelled.', {}, error)
      const host = new URL(url).host
      throw new DownloadError('NETWORK', `Could not reach ${host}: ${errorMessage(error)}. Check your connection and retry.`, { host }, error)
    }
    if (res.status >= 300 && res.status < 400) {
      const loc = res.headers.get('location')
      await res.body?.cancel()
      if (loc === null) throw new DownloadError('HTTP_STATUS', `Redirect (${res.status}) from ${new URL(url).host} had no Location header.`)
      url = assertHttps(new URL(loc, url).toString()).toString(); continue
    }
    if (res.status !== 200 && !(from > 0 && (res.status === 206 || res.status === 416))) {
      await res.body?.cancel()
      throw new DownloadError('HTTP_STATUS', `Model server ${new URL(url).host} answered HTTP ${res.status}. Check local.models.<id>.url in your config.`, { status: res.status })
    }
    return res
  }
  throw new DownloadError('HTTP_STATUS', `Too many redirects (more than ${max}) while downloading the model.`)
}

export async function ensureModelFile(options: EnsureModelOptions): Promise<ModelFile> {
  const { source, destDir, fileName } = options
  assertHttps(source.url)
  if (!SHA256_PATTERN.test(source.sha256)) throw new DownloadError('BAD_SOURCE', 'Model sha256 must be 64 hexadecimal characters.')
  if (fileName === '' || basename(fileName) !== fileName) throw new DownloadError('BAD_SOURCE', `Invalid model file name: ${fileName}`)
  const expected = source.sha256.toLowerCase(), dest = join(destDir, fileName)
  await mkdir(destDir, { recursive: true, mode: 0o700 })
  const existing = await verifyModelFile(dest, source)
  if (existing.verified && existing.bytes !== undefined) return { path: dest, bytes: existing.bytes, sha256: expected, reused: true }

  const tmp = `${dest}.part-${process.pid}-${randomBytes(4).toString('hex')}`
  let from = await claimPartial(dest, tmp)
  // Kept under a name no live process owns, so the next setup continues it.
  const keep = () => rename(tmp, `${dest}.part-0-${randomBytes(4).toString('hex')}`).catch(() => undefined)
  let res: Response
  try {
    res = await openResponse(options, from)
    const start = Number(/^bytes (\d+)-/.exec(res.headers.get('content-range') ?? '')?.[1] ?? Number.NaN)
    if (from > 0 && (res.status !== 206 || start !== from)) {
      // The server sent the whole file, or cannot continue this one: start again.
      await rm(tmp, { force: true }); from = 0
      if (res.status !== 200) { await res.body?.cancel(); res = await openResponse(options) }
    }
  } catch (error) { if (from > 0) await keep(); throw error }
  const remaining = Number(res.headers.get('content-length') ?? ''), declared = remaining + from
  const totalBytes = Number.isFinite(remaining) && remaining > 0 ? declared : source.bytes
  if (source.bytes !== undefined && Number.isFinite(declared) && declared > source.bytes) {
    await res.body?.cancel()
    throw new DownloadError('TOO_LARGE', `Model server announced ${declared} bytes but the expected size is ${source.bytes}; refusing to download.`, { declared, expected: source.bytes })
  }
  if (res.body === null) throw new DownloadError('NETWORK', 'Model server returned an empty response body.')

  const handle = await open(tmp, from > 0 ? 'a' : 'wx', 0o600)
  const hash = new Bun.CryptoHasher('sha256'), reader = res.body.getReader()
  let received = from
  try {
    if (from > 0) {
      const have = Bun.file(tmp).stream().getReader()
      try { for (;;) { const { done, value } = await have.read(); if (done) break; hash.update(value) } } finally { have.releaseLock() }
      options.onProgress?.({ receivedBytes: received, ...(totalBytes === undefined ? {} : { totalBytes }) })
    }
    for (;;) {
      if (options.signal?.aborted) { await reader.cancel(); throw new DownloadError('ABORTED', 'Model download was cancelled.') }
      let step: Awaited<ReturnType<typeof reader.read>>
      try { step = await reader.read() }
      catch (e) { throw new DownloadError('NETWORK', `Download interrupted after ${received} bytes: ${errorMessage(e)}. Try again to continue from there.`, { received }, e) }
      if (step.done) break
      received += step.value.byteLength
      if (source.bytes !== undefined && received > source.bytes) {
        await reader.cancel()
        throw new DownloadError('TOO_LARGE', `Download exceeded the expected ${source.bytes} bytes; refusing to continue and discarding the partial file.`, { expected: source.bytes })
      }
      hash.update(step.value); await handle.write(step.value)
      options.onProgress?.({ receivedBytes: received, ...(totalBytes === undefined ? {} : { totalBytes }) })
    }
    await handle.sync(); await handle.close()
    if (source.bytes !== undefined && received !== source.bytes) throw new DownloadError('SIZE_MISMATCH', `Downloaded ${received} bytes but expected ${source.bytes}; the file was discarded.`, { received, expected: source.bytes })
    const actual = hash.digest('hex')
    if (actual !== expected) throw new DownloadError('HASH_MISMATCH', `sha256 mismatch: expected ${expected} but downloaded ${actual}. The file was discarded; check local.models.<id>.sha256 and url.`, { expected, actual })
    await rename(tmp, dest); await writeSidecar(dest, actual)
    return { path: dest, bytes: received, sha256: actual, reused: false }
  } catch (error) {
    await handle.close().catch(() => undefined)
    // A cancel or a lost connection keeps what arrived; anything else means the bytes are wrong.
    if (received > 0 && error instanceof DownloadError && (error.code === 'ABORTED' || error.code === 'NETWORK')) await keep()
    else await rm(tmp, { force: true })
    throw error
  }
}

export async function useExistingModelFile(path: string): Promise<{ path: string; bytes: number }> {
  const resolved = resolve(path)
  let info
  try { info = await stat(resolved) } catch { throw new DownloadError('FILE_NOT_FOUND', `Model file not found: ${resolved}`, { path: resolved }) }
  if (!info.isFile()) throw new DownloadError('FILE_NOT_FOUND', `Not a regular file: ${resolved}`, { path: resolved })
  const handle = await open(resolved, 'r')
  try {
    const magic = Buffer.alloc(4)
    await handle.read(magic, 0, 4, 0)
    if (!resolved.toLowerCase().endsWith('.gguf') || magic.toString('latin1') !== 'GGUF') {
      throw new DownloadError('NOT_GGUF', `${resolved} is not a GGUF model (needs a .gguf extension and GGUF header). llama-server only loads GGUF files.`, { path: resolved })
    }
  } finally { await handle.close() }
  return { path: resolved, bytes: info.size }
}

export const modelPathFor = (modelsDir: string, fileName: string): string => join(modelsDir, fileName)
export const parentDirectory = (path: string): string => dirname(path)
