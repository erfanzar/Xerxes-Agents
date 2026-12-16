// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash } from 'node:crypto'
import { createReadStream } from 'node:fs'
import { chmod, lstat, mkdir, open, rename, unlink } from 'node:fs/promises'
import type { BunFile } from 'bun'
import { dirname, join } from 'node:path'
import { VOICE_MODELS, VOICE_MODEL_TIERS, resolveVoiceModelFile, type ResolvedVoiceModelFile, type VoiceModel, type VoiceModelId, type VoiceModelTier } from '../../client/voiceModelManifest.js'

export type VoiceModelFetch = (url: string, init: RequestInit) => Promise<Response>
export interface HubVoiceModelStoreOptions {
  readonly stateDir: string; readonly environment?: Readonly<Record<string, string | undefined>>
  readonly fetch?: VoiceModelFetch; readonly models?: Readonly<Record<VoiceModelId, VoiceModel>>
  readonly resolveFile?: (relative: string) => ResolvedVoiceModelFile | undefined
  readonly onDownload?: (file: ResolvedVoiceModelFile, bytes: number) => void
  readonly timeoutMs?: number; readonly onError?: (error: VoiceModelsUnavailable, context: string) => void
}
export interface VoiceModelReadiness { readonly bytes: number; readonly ready: boolean }
export interface HubVoiceModelStatus { readonly enabled: boolean; readonly tiers: Readonly<Record<VoiceModelTier, VoiceModelReadiness>>; readonly models: Readonly<Record<VoiceModelId, VoiceModelReadiness>> }

/** Only fixed, public-safe reasons cross the HTTP/CLI boundary. */
export class VoiceModelsUnavailable extends Error {
  constructor(readonly reason = 'Model storage or download failed.', cause = 'storage or network failure') {
    super(reason, { cause }); this.name = 'VoiceModelsUnavailable'
  }
}

export const PREFETCH_BACKOFF_MS: readonly number[] = Object.freeze([30_000, 120_000, 600_000, 3_600_000])
const REDIRECTS = new Set([301, 302, 303, 307, 308])
const isMissing = (e: unknown): boolean => e !== null && typeof e === 'object' && 'code' in e && e.code === 'ENOENT'
const fpOf = (s: { dev: number; ino: number; size: number; mtimeMs: number; ctimeMs: number }): string => `${s.dev}:${s.ino}:${s.size}:${s.mtimeMs}:${s.ctimeMs}`
const unavail = (r?: string, c?: string): VoiceModelsUnavailable => new VoiceModelsUnavailable(r, c)
const dropMissing = (e: unknown): undefined => { if (isMissing(e)) return undefined; throw e }

function abortable<T>(promise: Promise<T>, signal: AbortSignal): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const onAbort = (): void => { signal.removeEventListener('abort', onAbort); reject(unavail('Model download was interrupted or timed out.', 'cancelled or deadline exceeded')) }
    signal.addEventListener('abort', onAbort, { once: true })
    promise.then(resolve, reject).finally(() => signal.removeEventListener('abort', onAbort))
    if (signal.aborted) onAbort()
  })
}

function pause(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise(resolve => {
    if (signal.aborted) { resolve(); return }
    const done = (): void => { clearTimeout(timer); signal.removeEventListener('abort', done); resolve() }
    const timer = setTimeout(done, ms); timer.unref?.(); signal.addEventListener('abort', done, { once: true })
  })
}

// Electron and Bun share the exact same pinned download and cache checks.
async function hashFile(path: string, signal: AbortSignal): Promise<string> {
  const hash = createHash('sha256')
  for await (const chunk of createReadStream(path, { signal })) hash.update(chunk)
  return hash.digest('hex')
}

async function hashStream(stream: ReadableStream<Uint8Array>, signal: AbortSignal, onChunk?: (chunk: Uint8Array) => Promise<void>): Promise<string> {
  const reader = stream.getReader(), hash = createHash('sha256')
  try {
    for (;;) {
      const c = await abortable(reader.read(), signal)
      if (c.done) return hash.digest('hex')
      if (onChunk) await onChunk(c.value)
      hash.update(c.value)
    }
  } finally {
    try { void reader.cancel().catch(() => undefined) } catch { /* detached */ }
    try { reader.releaseLock() } catch { /* never block fd close / unlink */ }
  }
}

/** Disk-backed, pinned allowlist. No provider credentials, URL input or arbitrary paths accepted. */
export class HubVoiceModelStore {
  readonly enabled: boolean
  private readonly models: Readonly<Record<VoiceModelId, VoiceModel>>
  private readonly fetchPort: VoiceModelFetch; private readonly baseUrl: string; private readonly timeoutMs: number
  private readonly pending = new Map<string, Promise<string>>(); private readonly verified = new Map<string, string>()
  private readonly shutdown = new AbortController(); private readonly waiters = new Set<() => void>()
  private active = 0; private prefetching: Promise<void> | undefined

  constructor(private readonly options: HubVoiceModelStoreOptions) {
    const env = options.environment ?? process.env
    this.enabled = env.XERXES_HUB_VOICE_MODELS !== 'off'
    this.baseUrl = env.XERXES_HUB_VOICE_MODELS_URL ?? 'https://huggingface.co'
    this.models = options.models ?? VOICE_MODELS
    this.fetchPort = options.fetch ?? ((url, init) => fetch(url, init))
    this.timeoutMs = options.timeoutMs ?? 5 * 60_000
    if (!Number.isSafeInteger(this.timeoutMs) || this.timeoutMs < 1 || this.timeoutMs > 5 * 60_000) throw new RangeError('Invalid model download timeout')
  }

  resolve(relative: string): ResolvedVoiceModelFile | undefined {
    return relative.length > 300 || /[\0\\]|(^|\/)\.\.?(\/|$)/u.test(relative) ? undefined : (this.options.resolveFile ?? resolveVoiceModelFile)(relative)
  }

  files(tier: VoiceModelTier | 'all'): readonly ResolvedVoiceModelFile[] {
    const ids = tier === 'all' ? Object.keys(this.models) as VoiceModelId[] : VOICE_MODEL_TIERS[tier]
    return ids.flatMap(id => this.models[id].files.map(file => ({ id, model: this.models[id], file })))
  }

  private filePath(r: ResolvedVoiceModelFile): string {
    const m = this.models[r.id], f = m?.files.find(e => e.path === r.file.path && e.sha256 === r.file.sha256 && e.size === r.file.size)
    if (!m || !f || m.repo !== r.model.repo || m.revision !== r.model.revision || !/^[A-Za-z0-9._-]+\/[A-Za-z0-9._-]+$/u.test(m.repo) || !/^[0-9a-f]{40}$/u.test(m.revision)
      || !/^[A-Za-z0-9._/-]+$/u.test(f.path) || f.path.startsWith('/') || /(^|\/)\.\.?(\/|$)/u.test(`${m.repo}/${f.path}`) || !Number.isSafeInteger(f.size) || f.size < 0 || !/^[0-9a-f]{64}$/u.test(f.sha256)) {
      throw unavail('Model is not in the pinned manifest.')
    }
    return join(this.options.stateDir, 'voice-models', m.repo, m.revision, f.path)
  }

  async status(): Promise<HubVoiceModelStatus> {
    const entries = await Promise.all((Object.keys(this.models) as VoiceModelId[]).map(async id => {
      const m = this.models[id]
      const ready = await Promise.all(m.files.map(async file => {
        const st = await lstat(this.filePath({ id, model: m, file })).catch((e: unknown) => { if (isMissing(e)) return undefined; throw unavail() })
        return st?.isFile() === true && st.size === file.size
      }))
      return [id, { bytes: m.files.reduce((s, f) => s + f.size, 0), ready: ready.every(Boolean) }] as const
    }))
    const models = Object.fromEntries(entries) as Record<VoiceModelId, VoiceModelReadiness>
    const tier = (t: VoiceModelTier): VoiceModelReadiness => ({ bytes: VOICE_MODEL_TIERS[t].reduce((s, id) => s + models[id].bytes, 0), ready: VOICE_MODEL_TIERS[t].every(id => models[id].ready) })
    return { enabled: this.enabled, models, tiers: { standard: tier('standard'), light: tier('light') } }
  }

  get(resolved: ResolvedVoiceModelFile): Promise<string> {
    if (!this.enabled) return Promise.reject(unavail('Model downloads are disabled.'))
    if (this.shutdown.signal.aborted) return Promise.reject(unavail('Model store is closed.'))
    const path = this.filePath(resolved), existing = this.pending.get(path)
    if (existing) return existing
    const { signal, clear } = this.deadline()
    const job = this.withSlot(signal, () => this.prepare(resolved, path, signal)).catch((e: unknown) => {
      const sanitized = e instanceof VoiceModelsUnavailable ? e : unavail()
      if (!this.shutdown.signal.aborted) this.options.onError?.(sanitized, 'voice model download')
      throw sanitized
    }).finally(() => { clear(); this.pending.delete(path) })
    this.pending.set(path, job); return job
  }

  async openFile(resolved: ResolvedVoiceModelFile): Promise<BunFile> {
    if (!this.enabled) throw unavail('Model downloads are disabled.')
    const { signal, clear } = this.deadline()
    try {
      await abortable(this.get(resolved), signal)
      return await this.withSlot(signal, async () => {
        const path = this.filePath(resolved)
        for (let attempt = 0; attempt < 2; attempt += 1) {
          await this.prepare(resolved, path, signal)
          const file = Bun.file(path)
          try {
            const st = await file.stat()
            if (!st.isFile() || st.size !== resolved.file.size) throw unavail('Model storage or download failed.', 'cached size changed')
            return file
          } catch (e) { if (isMissing(e) && attempt === 0) continue; throw e }
        }
        throw unavail()
      })
    } catch (e) { throw e instanceof VoiceModelsUnavailable ? e : unavail() } finally { clear() }
  }

  prefetch(tier: VoiceModelTier | 'all' = 'all', backoffMs: readonly number[] = PREFETCH_BACKOFF_MS): Promise<void> {
    if (!this.enabled || this.shutdown.signal.aborted || backoffMs.length === 0) return Promise.resolve()
    return (this.prefetching ??= (async () => {
      for (let attempt = 0; ; attempt += 1) {
        let failed = false
        for (const r of this.files(tier)) { if (this.shutdown.signal.aborted) return; try { await this.get(r) } catch { failed = true } }
        if (!failed || this.shutdown.signal.aborted) return
        await pause(backoffMs[Math.min(attempt, backoffMs.length - 1)]!, this.shutdown.signal)
      }
    })().finally(() => { this.prefetching = undefined }))
  }

  async close(): Promise<void> {
    this.shutdown.abort()
    await Promise.allSettled([...this.pending.values(), ...(this.prefetching ? [this.prefetching] : [])])
  }

  private deadline(): { signal: AbortSignal; clear: () => void } {
    const ctrl = new AbortController(), timer = setTimeout(() => ctrl.abort(), this.timeoutMs); timer.unref?.()
    return { signal: AbortSignal.any([this.shutdown.signal, ctrl.signal]), clear: () => clearTimeout(timer) }
  }

  private async withSlot<T>(signal: AbortSignal, run: () => Promise<T>): Promise<T> {
    if (this.active >= 2) await new Promise<void>((resolve, reject) => {
      const acquired = (): void => { signal.removeEventListener('abort', onAbort); resolve() }
      const onAbort = (): void => { this.waiters.delete(acquired); signal.removeEventListener('abort', onAbort); reject(unavail('Model download was interrupted or timed out.', 'queue deadline exceeded or cancelled')) }
      this.waiters.add(acquired); signal.addEventListener('abort', onAbort, { once: true }); if (signal.aborted) onAbort()
    })
    else this.active += 1
    try {
      if (signal.aborted) throw unavail('Model download was interrupted or timed out.', 'cancelled or deadline exceeded')
      return await run()
    } finally { const next = this.waiters.values().next().value; if (next) { this.waiters.delete(next); next() } else this.active -= 1 }
  }

  private async prepare(r: ResolvedVoiceModelFile, path: string, signal: AbortSignal): Promise<string> {
    const st = await lstat(path).catch(dropMissing)
    if (st !== undefined) {
      const fp = fpOf(st)
      try {
        if (st.isFile() && st.size === r.file.size && (this.verified.get(path) === fp || await hashFile(path, signal) === r.file.sha256)) { this.verified.set(path, fp); return path }
      } catch (e) { if (!isMissing(e)) throw e }
      this.verified.delete(path); await unlink(path).catch(dropMissing)
    }
    await this.download(r, path, signal); return path
  }

  private async download(r: ResolvedVoiceModelFile, path: string, signal: AbortSignal): Promise<void> {
    let parent = join(this.options.stateDir, 'voice-models')
    for (const seg of ['', ...`${r.model.repo}/${r.model.revision}/${dirname(r.file.path)}`.split('/').filter(p => p !== '.')]) {
      if (seg) parent = join(parent, seg)
      await mkdir(parent, { recursive: true, mode: 0o700 }); await chmod(parent, 0o700)
    }
    const tmp = `${path}.${crypto.randomUUID()}.tmp`
    let handle: Awaited<ReturnType<typeof open>> | undefined
    try {
      let url: URL
      try {
        const base = new URL(this.baseUrl); if (base.search || base.hash) throw new Error('bad')
        url = new URL(`${this.baseUrl.replace(/\/+$/u, '')}/${r.model.repo}/resolve/${r.model.revision}/${r.file.path}`)
      } catch { throw unavail('Model mirror configuration is invalid.') }
      if (url.protocol !== 'https:' || url.username || url.password || url.search || url.hash) throw unavail('Model mirror must use HTTPS without credentials.')
      const res = await this.fetchPinned(url, signal)
      if (!res.ok || !res.body) { void res.body?.cancel().catch(() => undefined); throw unavail('Model download was refused by the upstream server.', `upstream status ${res.status}`) }
      handle = await open(tmp, 'wx', 0o600)
      let size = 0
      const digest = await hashStream(res.body, signal, async chunk => {
        if ((size += chunk.byteLength) > r.file.size) throw unavail('Model size exceeded the pinned manifest.', 'size exceeded')
        this.options.onDownload?.(r, size)
        for (let off = 0; off < chunk.byteLength; ) {
          const { bytesWritten } = await handle!.write(chunk, off, chunk.byteLength - off)
          if (bytesWritten < 1) throw unavail('Model storage or download failed.', 'file write made no progress')
          off += bytesWritten
        }
      })
      if (size !== r.file.size) throw unavail('Model verification did not match the pinned manifest.', 'size mismatch')
      if (digest !== r.file.sha256) throw unavail('Model verification did not match the pinned manifest.', 'hash mismatch')
      signal.throwIfAborted(); await handle.sync(); await handle.close(); handle = undefined
      await rename(tmp, path); this.verified.set(path, fpOf(await lstat(path)))
    } finally { try { await handle?.close() } finally { await unlink(tmp).catch(dropMissing) } }
  }

  private async fetchPinned(initial: URL, signal: AbortSignal): Promise<Response> {
    let url = initial
    for (let i = 0; i <= 5; i += 1) {
      const res = await abortable(this.fetchPort(url.href, { redirect: 'manual', signal, credentials: 'omit', referrerPolicy: 'no-referrer' }), signal)
      if (!REDIRECTS.has(res.status)) return res
      void res.body?.cancel().catch(() => undefined)
      const loc = res.headers.get('location')
      if (!loc) throw unavail('Model download returned an invalid redirect.', 'invalid redirect')
      try { url = new URL(loc, url) } catch { throw unavail('Model download returned an invalid redirect.', 'invalid redirect') }
      if (url.protocol !== 'https:' || url.username || url.password) throw unavail('Model redirect was not secure.', 'insecure redirect')
    }
    throw unavail('Model download exceeded the redirect limit.')
  }
}
