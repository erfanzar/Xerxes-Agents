// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, describe, expect, spyOn, test } from 'bun:test'
import { createHash } from 'node:crypto'
import { mkdir, readdir, stat, unlink } from 'node:fs/promises'
import { dirname, join } from 'node:path'

import { VOICE_MODELS, resolveVoiceModelFile, voiceModelFileUrlPath, type ResolvedVoiceModelFile, type VoiceModel, type VoiceModelId } from '../src/client/voiceModelManifest.js'
import { runHubCli } from '../src/hub/cli.js'
import { ensureHubDirectories, hubPaths } from '../src/hub/paths.js'
import { createHubService } from '../src/hub/service.js'
import { HubVoiceModelStore, type HubVoiceModelStoreOptions, type VoiceModelFetch } from '../src/hub/voice/modelStore.js'
import { FakeIdentity, disposeAll, registerCleanup, standardUsers, startFixture, tempDir, testSigner, until } from './hubHarness.js'

afterEach(disposeAll)

const bytes = new TextEncoder().encode('{"test":true}'), hash = createHash('sha256').update(bytes).digest('hex')
const fixtureModel = (m: VoiceModel): VoiceModel => ({ ...m, files: m.files.map(f => ({ ...f, size: bytes.length, sha256: hash })) })
const models: Record<VoiceModelId, VoiceModel> = { vad: fixtureModel(VOICE_MODELS.vad), stt_base: fixtureModel(VOICE_MODELS.stt_base), stt_tiny: fixtureModel(VOICE_MODELS.stt_tiny), tts: fixtureModel(VOICE_MODELS.tts) }
const headers = { cookie: 'who=alice' }
const relativeOf = (e: ResolvedVoiceModelFile, rev = e.model.revision) => `${e.model.repo}/resolve/${rev}/${e.file.path}`
const publishedFiles = (stateDir: string) => readdir(join(stateDir, 'voice-models'), { recursive: true }).catch(() => [] as string[])

function resolveFixture(relative: string): ResolvedVoiceModelFile | undefined {
  const resolved = resolveVoiceModelFile(relative)
  if (!resolved) return undefined
  const model = models[resolved.id], file = model.files.find(e => e.path === resolved.file.path)
  return file ? { id: resolved.id, model, file } : undefined
}

async function fixtureStore(options: Partial<HubVoiceModelStoreOptions> = {}) {
  const stateDir = await tempDir('xh-models-'), calls: string[] = []
  const store = new HubVoiceModelStore({ stateDir, models, resolveFile: resolveFixture, environment: {}, fetch: async url => { calls.push(url); return new Response(bytes) }, ...options })
  registerCleanup(() => store.close())
  const resolved = store.files('all')[0]!, path = join(stateDir, 'voice-models', resolved.model.repo, resolved.model.revision, resolved.file.path)
  return { store, stateDir, calls, resolved, path }
}

async function runVoiceCli(f: Awaited<ReturnType<typeof fixtureStore>>, args: string[]) {
  const stdout: string[] = [], stderr: string[] = []
  const code = await runHubCli(['voice-models', ...args], { paths: hubPaths({ XERXES_HOME: f.stateDir }), voiceModels: f.store, stdout: l => stdout.push(l), stderr: l => stderr.push(l), lifecycle: { environment: {} } })
  return { code, stdout, stderr }
}

describe('Hub voice model store', () => {
  test('streams verified chunks to private storage, then reuses the verified cache', async () => {
    const f = await fixtureStore({ fetch: async () => new Response(new ReadableStream<Uint8Array>({ start(c) { c.enqueue(bytes.slice(0, 3)); c.enqueue(bytes.slice(3)); c.close() } })) })
    expect(await f.store.get(f.resolved)).toBe(f.path); expect(new Uint8Array(await Bun.file(f.path).arrayBuffer())).toEqual(bytes)
    expect((await stat(dirname(f.path))).mode & 0o777).toBe(0o700); expect((await stat(f.path)).mode & 0o777).toBe(0o600)
    const fresh = new HubVoiceModelStore({ stateDir: f.stateDir, models, resolveFile: resolveFixture, environment: {}, fetch: async () => { throw new Error('network must not be used') } })
    registerCleanup(() => fresh.close())
    expect(await fresh.get(f.resolved)).toBe(f.path); expect(await fresh.get(f.resolved)).toBe(f.path)
  })

  test('size overflow is refused while streaming and no file or temporary is published', async () => {
    const f = await fixtureStore({ fetch: async () => new Response(new ReadableStream<Uint8Array>({ start(c) { c.enqueue(bytes); c.enqueue(new Uint8Array([1])); c.close() } })) })
    await expect(f.store.get(f.resolved)).rejects.toThrow('size exceeded')
    expect(await Bun.file(f.path).exists()).toBe(false); expect((await publishedFiles(f.stateDir)).some(p => p.endsWith('.tmp'))).toBe(false)
  })

  test('verification counts decoded bytes instead of trusting an encoded Content-Length', async () => {
    const f = await fixtureStore({ fetch: async () => new Response(bytes, { headers: { 'content-length': '999', 'content-encoding': 'gzip' } }) })
    expect(await f.store.get(f.resolved)).toBe(f.path); expect(new Uint8Array(await Bun.file(f.path).arrayBuffer())).toEqual(bytes)
  })

  test('hash mismatch and short downloads publish nothing', async () => {
    for (const bad of [new Uint8Array(bytes.length), bytes.slice(1)]) {
      const f = await fixtureStore({ fetch: async () => new Response(bad) })
      await expect(f.store.get(f.resolved)).rejects.toThrow('verification')
      expect(await Bun.file(f.path).exists()).toBe(false); expect((await publishedFiles(f.stateDir)).some(p => p.endsWith('.tmp'))).toBe(false)
    }
  })

  test('a corrupt cached file is removed and refetched, including same-sized corruption', async () => {
    for (const bad of [new Uint8Array(bytes.length), bytes.slice(1)]) {
      const f = await fixtureStore(); await mkdir(dirname(f.path), { recursive: true }); await Bun.write(f.path, bad)
      expect(await f.store.get(f.resolved)).toBe(f.path); expect(f.calls).toHaveLength(1); expect(new Uint8Array(await Bun.file(f.path).arrayBuffer())).toEqual(bytes)
    }
  })

  test('N requests for one file share one fetch; main always downloads the pinned revision', async () => {
    const seen: string[] = [], f = await fixtureStore({ fetch: async url => { seen.push(url); await Bun.sleep(10); return new Response(bytes) } })
    const alias = f.store.resolve(relativeOf(f.resolved, 'main'))!
    expect(new Set(await Promise.all(Array.from({ length: 12 }, () => f.store.get(alias))))).toEqual(new Set([f.path]))
    expect(seen).toEqual([`https://huggingface.co/${relativeOf(f.resolved)}`])
  })

  test('at most two distinct model downloads run simultaneously', async () => {
    let active = 0, peak = 0, total = 0
    const fetchPort: VoiceModelFetch = async () => { active += 1; total += 1; peak = Math.max(peak, active); await Bun.sleep(10); active -= 1; return new Response(bytes) }
    const f = await fixtureStore({ fetch: fetchPort }); await Promise.all(f.store.files('all').map(e => f.store.get(e)))
    expect(peak).toBe(2); expect(total).toBe(f.store.files('all').length)
  })

  test('uses the configured HTTPS mirror and only follows HTTPS redirects manually', async () => {
    const calls: Array<{ url: string; redirect: RequestRedirect | undefined }> = []
    const f = await fixtureStore({ environment: { XERXES_HUB_VOICE_MODELS_URL: 'https://mirror.example/models/' }, fetch: async (url, init) => { calls.push({ url, redirect: init.redirect }); return calls.length === 1 ? new Response(null, { status: 302, headers: { location: 'https://cdn.example/pinned' } }) : new Response(bytes) } })
    await f.store.get(f.resolved)
    expect(calls).toEqual([{ url: `https://mirror.example/models/${relativeOf(f.resolved)}`, redirect: 'manual' }, { url: 'https://cdn.example/pinned', redirect: 'manual' }])
  })

  test('refuses downgrade redirects without contacting the insecure target', async () => {
    const calls: string[] = [], f = await fixtureStore({ fetch: async url => { calls.push(url); return new Response(null, { status: 302, headers: { location: 'http://insecure.example/model' } }) } })
    await expect(f.store.get(f.resolved)).rejects.toThrow('not secure'); expect(calls).toHaveLength(1); expect(await Bun.file(f.path).exists()).toBe(false)
  })

  test('bounds stalled fetches and body reads, cleans temporary files, and allows a retry', async () => {
    for (const port of [async () => new Promise<Response>(() => undefined), async () => new Response(new ReadableStream<Uint8Array>())]) {
      const f = await fixtureStore({ timeoutMs: 20, fetch: port })
      await expect(f.store.get(f.resolved)).rejects.toThrow('timed out')
      expect(await Bun.file(f.path).exists()).toBe(false); expect((await publishedFiles(f.stateDir)).some(p => p.endsWith('.tmp'))).toBe(false)
      await expect(f.store.get(f.resolved)).rejects.toThrow('timed out')
    }
  })

  test('the file deadline includes time waiting for a download slot', async () => {
    const f = await fixtureStore({ timeoutMs: 80, fetch: async () => { await Bun.sleep(45); return new Response(bytes) } }), selected = f.store.files('all').slice(0, 3)
    const outcomes = await Promise.allSettled(selected.map(e => f.store.get(e)))
    expect(outcomes.slice(0, 2).every(r => r.status === 'fulfilled')).toBe(true); expect(outcomes[2]?.status).toBe('rejected')
    if (outcomes[2]?.status === 'rejected') expect(String(outcomes[2].reason)).toContain('timed out')
    const last = selected[2]!; expect(await Bun.file(join(f.stateDir, 'voice-models', last.model.repo, last.model.revision, last.file.path)).exists()).toBe(false)
  })

  test('a throwing reader releaseLock cannot skip fd close and temporary-file removal', async () => {
    const f = await fixtureStore({ fetch: async () => {
      const stream = new ReadableStream<Uint8Array>({ start(c) { c.enqueue(new Uint8Array(bytes.length + 1)); c.close() } }), orig = stream.getReader.bind(stream)
      Object.defineProperty(stream, 'getReader', { value: () => { const r = orig(); const spy = spyOn(r, 'releaseLock').mockImplementation(() => { throw new Error('synthetic lock error') }); registerCleanup(() => spy.mockRestore()); return r } })
      return new Response(stream)
    } })
    await expect(f.store.get(f.resolved)).rejects.toThrow('size exceeded')
    expect(await Bun.file(f.path).exists()).toBe(false); expect((await publishedFiles(f.stateDir)).some(p => p.endsWith('.tmp'))).toBe(false)
  })

  test('a redirect without Location is invalid, not a redirect-limit error', async () => {
    const f = await fixtureStore({ fetch: async () => new Response(null, { status: 302 }) })
    await expect(f.store.get(f.resolved)).rejects.toThrow('invalid redirect'); expect(await Bun.file(f.path).exists()).toBe(false)
  })

  test('failure observers receive sanitized causes for upstream, overflow and hash errors', async () => {
    for (const [response, cause] of [[new Response(null, { status: 503 }), 'upstream status 503'], [new Response(new Uint8Array(bytes.length + 1)), 'size exceeded'], [new Response(new Uint8Array(bytes.length)), 'hash mismatch']] as const) {
      const errors: Error[] = [], f = await fixtureStore({ fetch: async () => response, onError: e => { errors.push(e) } })
      await expect(f.store.get(f.resolved)).rejects.toThrow(); expect(errors).toHaveLength(1); expect(errors[0]?.cause).toBe(cause); expect(JSON.stringify(errors)).not.toMatch(/https?:|\//u)
    }
  })

  test('close cancels active and queued downloads without publishing partial bytes', async () => {
    const signals: AbortSignal[] = []
    const f = await fixtureStore({ fetch: async (_u, init) => { signals.push(init.signal as AbortSignal); return new Response(new ReadableStream<Uint8Array>({ start(c) { c.enqueue(bytes.slice(0, 1)) } })) } })
    const outcomes = Promise.allSettled(f.store.files('all').slice(0, 6).map(e => f.store.get(e)))
    await until(() => signals.length === 2); await f.store.close()
    expect((await outcomes).every(r => r.status === 'rejected')).toBe(true); expect(signals.every(s => s.aborted)).toBe(true)
    expect((await publishedFiles(f.stateDir)).some(p => p.endsWith('.tmp') || p.endsWith('.onnx') || p.endsWith('.json'))).toBe(false)
  })
})

describe('Hub same-origin voice model HTTP', () => {
  test('requires a signed-in cookie for models and readiness; missing identity fails closed', async () => {
    const f = await fixtureStore(), hub = await startFixture({ server: { voiceModels: f.store } })
    for (const p of [`/voice-models/${relativeOf(f.resolved)}`, '/api/hub/v1/voice/models']) {
      expect((await fetch(hub.url(p))).status).toBe(401); expect((await fetch(hub.url(p), { headers: { cookie: 'who=nobody' } })).status).toBe(401)
    }
    expect(f.calls).toHaveLength(0)
    const closed = await startFixture({ identity: false, server: { voiceModels: f.store } })
    expect((await fetch(closed.url(`/voice-models/${relativeOf(f.resolved)}`), { headers })).status).toBe(503)
  })

  test('disables the HTTP idle timeout only after authentication and manifest resolution for GET or HEAD', async () => {
    const f = await fixtureStore(), timeouts: Array<{ method: string; path: string; seconds: number }> = [], path = `/voice-models/${relativeOf(f.resolved)}`
    const hub = await startFixture({ server: { voiceModels: f.store, setRequestTimeout: (req, seconds) => { timeouts.push({ method: req.method, path: new URL(req.url).pathname, seconds }) } } })
    expect((await fetch(hub.url(path))).status).toBe(401); expect((await fetch(hub.url('/api/hub/v1/voice/models'), { headers })).status).toBe(200)
    expect((await fetch(hub.url('/voice-models/not-allowed'), { headers })).status).toBe(404); expect((await fetch(hub.url(path), { method: 'POST', headers })).status).toBe(405)
    expect(timeouts).toEqual([]); expect((await fetch(hub.url(path), { headers })).status).toBe(200); expect((await fetch(hub.url(path), { method: 'HEAD', headers })).status).toBe(200)
    expect(timeouts).toEqual([{ method: 'GET', path, seconds: 0 }, { method: 'HEAD', path, seconds: 0 }])
  })

  test('retries ENOENT when the cache path disappears during Bun.file stat inside admission', async () => {
    const f = await fixtureStore(), probe = Bun.file(f.path), proto = Object.getPrototypeOf(probe) as { stat: typeof probe.stat }, origStat = proto.stat
    let removed = false
    const spy = spyOn(proto, 'stat').mockImplementation(async function (this: typeof probe) { if (this.name === f.path && !removed) { removed = true; await unlink(f.path) }; return origStat.call(this) })
    registerCleanup(() => spy.mockRestore())
    const hub = await startFixture({ server: { voiceModels: f.store } }), res = await fetch(hub.url(`/voice-models/${relativeOf(f.resolved)}`), { headers })
    expect(res.status).toBe(200); expect(new Uint8Array(await res.arrayBuffer())).toEqual(bytes); expect(removed).toBe(true); expect(f.calls).toHaveLength(2)
  })

  test('main, pinned GET, HEAD and conditional GET serve exact bytes and private immutable headers', async () => {
    const f = await fixtureStore(), hub = await startFixture({ server: { voiceModels: f.store } }), url = hub.url(`/voice-models/${relativeOf(f.resolved, 'main')}`)
    const res = await fetch(url, { headers })
    expect(res.status).toBe(200); expect(new Uint8Array(await res.arrayBuffer())).toEqual(bytes)
    expect(res.headers.get('content-length')).toBe(String(bytes.length)); expect(res.headers.get('content-type')).toBe('application/octet-stream')
    expect(res.headers.get('etag')).toBe(`"${hash}"`); expect(res.headers.get('cache-control')).toBe('private, max-age=31536000, immutable'); expect(res.headers.get('x-content-type-options')).toBe('nosniff')
    const head = await fetch(hub.url(voiceModelFileUrlPath(f.resolved.model, f.resolved.file.path)), { method: 'HEAD', headers })
    expect(head.status).toBe(200); expect(head.headers.get('content-length')).toBe(String(bytes.length)); expect(await head.text()).toBe('')
    const cached = await fetch(url, { headers: { ...headers, 'if-none-match': `"${hash}"` } }); expect(cached.status).toBe(304); expect(await cached.text()).toBe('')
    const config = f.store.files('all').find(e => e.file.path === 'config.json')!
    expect((await fetch(hub.url(voiceModelFileUrlPath(config.model, config.file.path)), { headers })).headers.get('content-type')).toBe('application/json')
    expect(f.calls[0]).toBe(`https://huggingface.co/${relativeOf(f.resolved)}`); expect(f.calls).toHaveLength(2)
  })

  test('unlisted files, revisions and traversal attempts are 404 and never fetched', async () => {
    const f = await fixtureStore(), hub = await startFixture({ server: { voiceModels: f.store } }), base = `/voice-models/${f.resolved.model.repo}/resolve/main/`
    for (const p of [base + 'secret.bin', base + '../secret.bin', base + '%2e%2e/secret.bin', base + '..%2fsecret.bin', base + '%2e%2e%2fsecret.bin', base + 'onnx%5cmodel_int8.onnx', base + '%00', base + '%zz', `/voice-models/${relativeOf(f.resolved, 'a'.repeat(40))}`]) {
      expect((await fetch(hub.url(p), { headers })).status).toBe(404)
    }
    expect(f.calls).toHaveLength(0)
  })

  test('disabled models return safe 503 JSON; status remains available with enabled false', async () => {
    const f = await fixtureStore({ environment: { XERXES_HUB_VOICE_MODELS: 'off' } }), hub = await startFixture({ server: { voiceModels: f.store } })
    const res = await fetch(hub.url(`/voice-models/${relativeOf(f.resolved)}`), { headers })
    expect(res.status).toBe(503); expect(await res.json()).toEqual({ error: 'voice_models_unavailable', reason: 'Model downloads are disabled.' })
    const status = await fetch(hub.url('/api/hub/v1/voice/models'), { headers })
    expect(status.status).toBe(200); expect(await status.json()).toMatchObject({ enabled: false, tiers: { standard: { ready: false }, light: { ready: false } } }); expect(f.calls).toHaveLength(0)
  })

  test('download failures return no URL, path or raw upstream message', async () => {
    const f = await fixtureStore({ fetch: async () => { throw new Error('https://secret.example/token /private/secret') } }), errors: Error[] = []
    const hub = await startFixture({ server: { voiceModels: f.store, onError: e => { if (e instanceof Error) errors.push(e) } } })
    const res = await fetch(hub.url(`/voice-models/${relativeOf(f.resolved)}`), { headers })
    expect(res.status).toBe(503); expect(await res.json()).toEqual({ error: 'voice_models_unavailable', reason: 'Model storage or download failed.' })
    expect(errors).toHaveLength(1); expect(errors[0]?.cause).toBe('storage or network failure'); expect(JSON.stringify(errors)).not.toMatch(/secret|https?:|\//u)
  })

  test('HTTP overflow and hash mismatch fail with safe 503 and no cached bytes', async () => {
    for (const bad of [new Uint8Array(bytes.length + 1), new Uint8Array(bytes.length)]) {
      const f = await fixtureStore({ fetch: async () => new Response(bad) }), hub = await startFixture({ server: { voiceModels: f.store } })
      const res = await fetch(hub.url(`/voice-models/${relativeOf(f.resolved)}`), { headers }); expect(res.status).toBe(503)
      const err = await res.json() as { error: string; reason: string }; expect(err.error).toBe('voice_models_unavailable'); expect(err.reason).not.toMatch(/https?:|\//u)
      expect(await Bun.file(f.path).exists()).toBe(false); expect((await publishedFiles(f.stateDir)).some(p => p.endsWith('.tmp'))).toBe(false)
    }
  })

  test('service mounts model routes without provider-backed voice and leaves an injected store caller-owned', async () => {
    const f = await fixtureStore(), paths = hubPaths({ XERXES_HOME: f.stateDir }); await ensureHubDirectories(paths)
    const service = createHubService({ paths, signer: testSigner(), identity: standardUsers(new FakeIdentity()), exposure: { port: 0 }, voiceModels: f.store, registryPollMs: 0, onError: e => { throw e } })
    registerCleanup(() => service.stop()); const url = `http://127.0.0.1:${(await service.start()).port}`
    expect((await fetch(`${url}/api/hub/v1/voice/models`, { headers })).status).toBe(200); expect((await fetch(`${url}/voice-models/${relativeOf(f.resolved)}`, { headers })).status).toBe(200)
    await service.stop(); expect(await f.store.get(f.resolved)).toBe(f.path); await f.store.close(); await expect(f.store.get(f.resolved)).rejects.toThrow('closed')
  })

  test('service closes its own model store and forwards the configured model environment', async () => {
    const paths = hubPaths({ XERXES_HOME: await tempDir('xh-owned-models-') }); await ensureHubDirectories(paths)
    const closeSpy = spyOn(HubVoiceModelStore.prototype, 'close'); registerCleanup(() => closeSpy.mockRestore())
    const service = createHubService({ paths, signer: testSigner(), identity: standardUsers(new FakeIdentity()), exposure: { port: 0 }, voiceModelsEnvironment: { XERXES_HUB_VOICE_MODELS: 'off' }, registryPollMs: 0 })
    registerCleanup(() => service.stop()); const info = await service.start()
    expect(await (await fetch(`http://127.0.0.1:${info.port}/api/hub/v1/voice/models`, { headers })).json()).toMatchObject({ enabled: false })
    expect(closeSpy).not.toHaveBeenCalled(); await service.stop(); expect(closeSpy).toHaveBeenCalledTimes(1)
  })

  test('readiness is size-only, reports exact tier totals, and never downloads', async () => {
    const f = await fixtureStore(), hub = await startFixture({ server: { voiceModels: f.store } })
    expect(await (await fetch(hub.url('/api/hub/v1/voice/models'), { headers })).json()).toMatchObject({ enabled: true, models: { vad: { ready: false, bytes: bytes.length } } }); expect(f.calls).toHaveLength(0)
    await Promise.all(f.store.files('light').map(e => f.store.get(e)))
    expect(await (await fetch(hub.url('/api/hub/v1/voice/models'), { headers })).json()).toMatchObject({ tiers: { standard: { ready: false }, light: { ready: true, bytes: f.store.files('light').length * bytes.length } }, models: { vad: { ready: true }, stt_tiny: { ready: true }, tts: { ready: false } } })
    await Bun.write(f.path, new Uint8Array(bytes.length)); expect((await f.store.status()).models.vad.ready).toBe(true)
  })

  test('phone CSP allows same-origin wasm and workers, without third-party origins or COEP', async () => {
    const f = await fixtureStore(), root = await tempDir('xh-model-shell-'); await Bun.write(join(root, 'index.html'), '<html>phone</html>')
    const hub = await startFixture({ staticRoot: root, server: { voiceModels: f.store } }), res = await fetch(hub.url('/')), csp = res.headers.get('content-security-policy')!
    expect(res.status).toBe(200)
    for (const s of ["script-src 'self' 'wasm-unsafe-eval'", "worker-src 'self'", `connect-src 'self' ws://127.0.0.1:${hub.port}`]) expect(csp).toContain(s)
    for (const s of ['https://', 'huggingface', "'unsafe-eval'"]) expect(csp).not.toContain(s)
    expect(res.headers.get('permissions-policy')).toBe('microphone=(self)'); expect(res.headers.get('cross-origin-opener-policy')).toBe('same-origin'); expect(res.headers.has('cross-origin-embedder-policy')).toBe(false)
  })
})

describe('Hub voice-models CLI', () => {
  test('status --json emits exactly one object without touching the network', async () => {
    const f = await fixtureStore(), { code, stdout, stderr } = await runVoiceCli(f, ['status', '--json'])
    expect(code).toBe(0); expect(stdout).toHaveLength(1); expect(JSON.parse(stdout[0]!)).toEqual(await f.store.status()); expect(stderr).toHaveLength(0); expect(f.calls).toHaveLength(0)
  })

  test('fetch --tier light --json verifies every selected file, with progress only on stderr', async () => {
    const f = await fixtureStore(), { code, stdout, stderr } = await runVoiceCli(f, ['fetch', '--tier', 'light', '--json']), n = f.store.files('light').length
    expect(code).toBe(0); expect(stdout).toHaveLength(1)
    expect(JSON.parse(stdout[0]!)).toMatchObject({ ok: true, tier: 'light', files: n, enabled: true, tiers: { light: { ready: true }, standard: { ready: false } } })
    expect(stderr).toHaveLength(n); expect(f.calls).toHaveLength(n)
  })

  test('invalid --json arguments still emit exactly one error object', async () => {
    const f = await fixtureStore(), { code, stdout } = await runVoiceCli(f, ['fetch', '--tier', 'unknown', '--json'])
    expect(code).toBe(1); expect(stdout).toHaveLength(1); expect(JSON.parse(stdout[0]!)).toEqual({ error: 'invalid_request', reason: 'Invalid voice-models arguments.' }); expect(f.calls).toHaveLength(0)
  })

  test('failed fetch --json emits one safe error object and nonzero status', async () => {
    const f = await fixtureStore({ environment: { XERXES_HUB_VOICE_MODELS: 'off' } }), { code, stdout, stderr } = await runVoiceCli(f, ['fetch', '--json'])
    expect(code).toBe(1); expect(stdout).toHaveLength(1); expect(JSON.parse(stdout[0]!)).toEqual({ error: 'voice_models_unavailable', reason: 'Model downloads are disabled.' }); expect(stderr).toEqual(['Model downloads are disabled.'])
  })
})

describe('Hub voice model background prefetch', () => {
  test('downloads and verifies every pinned file, one at a time, then reports ready', async () => {
    let active = 0, peak = 0
    const f = await fixtureStore({ fetch: async url => { f.calls.push(url); active += 1; peak = Math.max(peak, active); await Bun.sleep(2); active -= 1; return new Response(bytes) } })
    await f.store.prefetch('all', [10]); expect(new Set(f.calls).size).toBe(f.store.files('all').length); expect(peak).toBe(1)
    const status = await f.store.status(); expect(status.tiers.standard.ready && status.tiers.light.ready).toBe(true)
  })

  test('retries a failed pass after the backoff and stops once everything is ready', async () => {
    let failures = 2
    const f = await fixtureStore({ fetch: async url => { f.calls.push(url); if (failures > 0) { failures -= 1; return new Response('gone', { status: 503 }) }; return new Response(bytes) }, onError: () => undefined })
    await f.store.prefetch('light', [5]); expect((await f.store.status()).tiers.light.ready).toBe(true)
    const callsAfter = f.calls.length; await f.store.prefetch('light', [5]); expect(f.calls.length).toBe(callsAfter)
  })

  test('close ends a prefetch that is waiting out its backoff; disabled stores never fetch', async () => {
    const f = await fixtureStore({ fetch: async url => { f.calls.push(url); return new Response('down', { status: 503 }) }, onError: () => undefined })
    const running = f.store.prefetch('light', [60_000]); await until(() => f.calls.length > 0)
    const started = Date.now(); await f.store.close(); await running; expect(Date.now() - started).toBeLessThan(2000)
    const off = await fixtureStore({ environment: { XERXES_HUB_VOICE_MODELS: 'off' } }); await off.store.prefetch(); expect(off.calls).toHaveLength(0)
  })

  test('the service prefetches only when asked, after HTTP is ready', async () => {
    for (const prefetch of [false, true]) {
      const f = await fixtureStore(), paths = hubPaths({ XERXES_HOME: f.stateDir }); await ensureHubDirectories(paths)
      const service = createHubService({ paths, signer: testSigner(), identity: standardUsers(new FakeIdentity()), exposure: { port: 0 }, voiceModels: f.store, registryPollMs: 0, prefetchVoiceModels: prefetch, onError: e => { throw e } })
      registerCleanup(() => service.stop()); await service.start()
      if (prefetch) await until(() => new Set(f.calls).size === f.store.files('all').length)
      else { await Bun.sleep(20); expect(f.calls).toHaveLength(0) }
      await service.stop()
    }
  })
})
