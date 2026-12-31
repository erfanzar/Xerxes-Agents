// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, expect, spyOn, test } from 'bun:test'
import { mkdtemp, rm } from 'node:fs/promises'
import { connect } from 'node:net'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { ProfileStore } from '../src/bridge/profiles.js'
import { InMemoryDaemonRuntime } from '../src/daemon/runtime.js'
import { DaemonServer } from '../src/daemon/server.js'
import { saveLocalProfile } from '../src/local/cliEntry.js'
import { probeLoadedWindows, systemWindowFetch, type LoadedWindows, type ProbeLoadedWindowsInput } from '../src/local/loadedWindow.js'
import { completionsDeferredToolsMode } from '../src/llms/deferredTools.js'
import { seedModelsDev } from './fixtures/modelsDev.js'

seedModelsDev()

const KEY = 'ternary-bonsai-2-27b-mlx'
interface Frame { readonly id?: number; readonly method?: string; readonly params?: { readonly payload?: Record<string, unknown>; readonly type?: string }; readonly result?: Record<string, unknown> }

async function connectSocket(socketPath: string) {
  const socket = connect({ path: socketPath })
  await new Promise<void>((res, rej) => { socket.once('connect', res); socket.once('error', rej) })
  let buffer = ''
  const frames: Frame[] = [], waiters: Array<{ predicate: (f: Frame) => boolean; resolve: (f: Frame) => void }> = []
  socket.setEncoding('utf8')
  socket.on('data', chunk => {
    buffer += String(chunk)
    for (let nl = buffer.indexOf('\n'); nl >= 0; nl = buffer.indexOf('\n')) {
      const line = buffer.slice(0, nl).trim(); buffer = buffer.slice(nl + 1); if (!line) continue
      const frame = JSON.parse(line) as Frame
      const idx = waiters.findIndex(w => w.predicate(frame))
      if (idx >= 0) waiters.splice(idx, 1)[0]?.resolve(frame); else frames.push(frame)
    }
  })
  const next = (predicate: (f: Frame) => boolean): Promise<Frame> => {
    const idx = frames.findIndex(predicate)
    return idx >= 0 ? Promise.resolve(frames.splice(idx, 1)[0]!) : new Promise(resolve => waiters.push({ predicate, resolve }))
  }
  return {
    close: () => socket.destroy(), next,
    async request(id: number, method: string, params: Record<string, unknown>): Promise<Record<string, unknown>> {
      socket.write(`${JSON.stringify({ jsonrpc: '2.0', id, method, params })}\n`)
      return (await next(f => f.id === id)).result ?? {}
    },
  }
}

const statusWithContext = (w: number) => (f: Frame) => f.method === 'event' && f.params?.type === 'status_update' && f.params.payload?.max_context === w
const cleanups: Array<() => Promise<void> | void> = []
afterEach(async () => { for (const c of cleanups.splice(0).reverse()) await c() })

async function daemonFor(baseUrl: string, probe?: (input: ProbeLoadedWindowsInput) => Promise<LoadedWindows>) {
  const directory = await mkdtemp(join(tmpdir(), 'xerxes-local-window-'))
  cleanups.push(() => rm(directory, { recursive: true, force: true }))
  const profileStore = new ProfileStore(join(directory, 'profiles.json'))
  saveLocalProfile(profileStore, { name: 'bonsai-local', baseUrl, model: KEY, provider: 'custom', dataTrust: 'local', promptProfile: 'lean', contextLimit: 16384 })
  profileStore.setActive('bonsai-local')
  const runtime = new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: directory, runtimeSettings: { base_url: baseUrl, model: KEY, provider: 'custom' }, sessionDirectory: join(directory, 'sessions') })
  const socketPath = join(directory, 'daemon.sock')
  const server = new DaemonServer({ autoDiscoverModelCapabilities: true, profileStore, runtime, socketPath, ...(probe ? { localWindowProbe: probe } : {}) })
  await server.start()
  cleanups.push(async () => { await server.stop(); await runtime.shutdown() })
  const client = await connectSocket(socketPath)
  cleanups.push(() => { client.close() })
  return { client, profileStore }
}

function fakeLmStudio(loadedWindow: () => number | undefined) {
  const http = Bun.serve({
    hostname: '127.0.0.1', port: 0,
    fetch(req) {
      const path = new URL(req.url).pathname
      if (path === '/v1/models') return Response.json({ object: 'list', data: [{ id: KEY }, { id: 'qwen/qwen3-8b' }] })
      if (path === '/api/v0/models') {
        const w = loadedWindow()
        return Response.json({ object: 'list', data: [
          w === undefined ? { id: KEY, state: 'not-loaded', max_context_length: 262144 } : { id: KEY, state: 'loaded', max_context_length: 262144, loaded_context_length: w },
          { id: 'qwen/qwen3-8b', state: 'not-loaded', max_context_length: 40960 },
        ] })
      }
      return new Response('Unexpected endpoint', { status: 404 })
    },
  })
  cleanups.push(() => http.stop(true))
  return `${http.url.href}v1`
}

test('the status bar shows the window LM Studio loaded, and a reload is picked up at the next discovery', async () => {
  let window: number | undefined = 42752
  const { client, profileStore } = await daemonFor(fakeLmStudio(() => window), input => probeLoadedWindows(input, systemWindowFetch))
  await client.request(1, 'initialize', { session_key: 'lmstudio' })
  expect((await client.next(statusWithContext(42752))).params?.payload).toMatchObject({ max_context: 42752 })
  expect(profileStore.get('bonsai-local')?.model_capabilities?.[KEY]).toEqual({ context_limit: 42752 })
  window = 8192
  expect(await client.request(2, 'fetch_models', { profile_name: 'bonsai-local' })).toMatchObject({ ok: true, source: 'remote' })
  expect((await client.request(3, 'session.status', { session_key: 'lmstudio' })).session).toMatchObject({ context_limit: 8192, max_context: 8192 })
})

test("a failed probe keeps today's discovery result and logs the reason once", async () => {
  const warn = spyOn(console, 'warn').mockImplementation(() => undefined)
  cleanups.push(() => warn.mockRestore())
  let probes = 0
  const { client, profileStore } = await daemonFor(fakeLmStudio(() => undefined), async () => { probes += 1; return { ok: false, reason: 'no answer from the engine' } })
  await client.request(1, 'initialize', { session_key: 'lmstudio' })
  await client.request(2, 'fetch_models', { profile_name: 'bonsai-local' })
  await client.request(3, 'fetch_models', { profile_name: 'bonsai-local' })
  expect(probes).toBeGreaterThanOrEqual(2)
  expect(profileStore.get('bonsai-local')?.model_capabilities?.[KEY]).toEqual({})
  expect(warn.mock.calls.map(c => String(c[0])).filter(l => l.includes('Local context window'))).toEqual(['Local context window for profile bonsai-local is unknown: no answer from the engine'])
})

test('a model LM Studio has not loaded stays unknown, with the reason logged', async () => {
  const warn = spyOn(console, 'warn').mockImplementation(() => undefined)
  cleanups.push(() => warn.mockRestore())
  const { client, profileStore } = await daemonFor(fakeLmStudio(() => undefined), input => probeLoadedWindows(input, systemWindowFetch))
  await client.request(1, 'fetch_models', { profile_name: 'bonsai-local' })
  expect(profileStore.get('bonsai-local')?.model_capabilities?.[KEY]).toEqual({})
  expect(warn.mock.calls.map(c => String(c[0]))).toContain(`Local context window for profile bonsai-local is unknown: LM Studio has not loaded ${KEY}`)
})

test('a cloud profile is never probed', async () => {
  const nativeFetch = globalThis.fetch
  globalThis.fetch = (async () => Response.json({ data: [{ id: KEY }] })) as unknown as typeof globalThis.fetch
  cleanups.push(() => { globalThis.fetch = nativeFetch })
  let probes = 0
  const { client, profileStore } = await daemonFor('https://models.example.test/v1', async () => { probes += 1; return { ok: true, engine: 'llama-server', window: 1 } })
  expect(await client.request(1, 'fetch_models', { profile_name: 'bonsai-local' })).toMatchObject({ ok: true })
  expect(probes).toBe(0); expect(profileStore.get('bonsai-local')?.model_capabilities?.[KEY]).toEqual({})
})

test("a local server's statement that it reads mid-chat tool definitions is used for that server and saved", async () => {
  let supported: boolean | undefined = true
  const http = Bun.serve({ hostname: '127.0.0.1', port: 0, fetch: () => Response.json({ data: [{ id: KEY, ...(supported === undefined ? {} : { supports_dynamic_tools: supported }) }] }) })
  cleanups.push(() => http.stop(true))
  const baseUrl = `${http.url.href}v1`
  const { client, profileStore } = await daemonFor(baseUrl)
  await client.request(1, 'fetch_models', { profile_name: 'bonsai-local' })
  expect(completionsDeferredToolsMode('openai', KEY, baseUrl)).toBe('kimi')
  expect(completionsDeferredToolsMode('openai', KEY, 'http://127.0.0.1:1/v1')).toBeUndefined()
  expect(profileStore.get('bonsai-local')?.model_capabilities?.[KEY]).toEqual({ dynamic_tools: true })
  supported = undefined
  await client.request(2, 'fetch_models', { profile_name: 'bonsai-local' })
  expect(completionsDeferredToolsMode('openai', KEY, baseUrl)).toBeUndefined()
})
