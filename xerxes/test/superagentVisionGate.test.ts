// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

// Release gate: private XERXES on a Codex subscription profile must see real pixels on
// both the view_image tool path and the Desktop paste path when the provider's live
// model list reports image input, even though no offline catalog knows the model.
// Unknown, text-only and protected inputs must stay refused. Provider HTTP is faked.

import { afterEach, expect, test } from 'bun:test'
import { mkdir, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { fetchCodexModelCatalog } from '../src/auth/codexAuth.js'
import { ProfileStore } from '../src/bridge/profiles.js'
import { desktopPersonalization } from '../src/cli/daemon.js'
import { InMemoryDaemonRuntime } from '../src/daemon/runtime.js'
import { DaemonServer } from '../src/daemon/server.js'
import { DaemonRpc } from '../src/desktop/main/daemon.js'
import { daemonAddress } from '../src/desktop/main/spawn.js'
import { registerSelection } from '../src/desktop/main/superagentSelection.js'
import type { AttachmentResult } from '../src/desktop/superagentDrop.js'
import { mediaExecutable } from '../src/hub/supervisor/abilities/localMedia.js'
import { JPEG_PREFIX } from '../src/hub/supervisor/abilities/mediaImage.js'
import { claudeCodeTranscript } from '../src/llms/claudeCode.js'
import { ResponsesApiClient, type CompletionRequest, type LlmClient } from '../src/llms/client.js'
import { clearReportedCapabilities, reportModelCapability } from '../src/llms/modelsDev.js'
import { png } from './support/captureImage.js'
import { withInMemoryDaemon } from './support/daemonHarness.js'
import { sseResponse } from './support/mockProvider.js'
import { waitUntil, withTempDir } from './support/tempWorkspace.js'

const installed = () => { try { return Boolean(mediaExecutable('ffmpeg') && mediaExecutable('ffprobe')) } catch { return false } }
const mediaTest = test.skipIf(!installed() || !['darwin', 'linux'].includes(process.platform))
afterEach(() => clearReportedCapabilities())

const VISION = 'gpt-6.3-astra', TEXT_ONLY = 'gpt-6.3-astra-text'
const LIVE_MODELS = [
  { slug: VISION, input_modalities: ['text', 'image', 'audio'], supported_reasoning_levels: ['low', 'high'] },
  { slug: TEXT_ONLY, input_modalities: ['text'], supported_reasoning_levels: ['low', 'high'] },
]
const urls = (request: Pick<CompletionRequest, 'messages'>) => request.messages.flatMap(m => Array.isArray(m.content)
  ? m.content.flatMap(p => p.type === 'image_url' ? [p.image_url.url] : []) : [])
const toolText = (request: CompletionRequest) => JSON.stringify(request.messages.filter(m => m.role === 'tool'))

function codexProfiles(dir: string): ProfileStore {
  const profiles = new ProfileStore(join(dir, 'profiles.json'))
  profiles.save({ name: 'codex', provider: 'openai-codex', model: VISION, baseUrl: 'https://chatgpt.com/backend-api/codex', apiKey: '' })
  return profiles
}

/** The real Codex /models parser runs on a canned reply; only the HTTP call is fake. */
function liveCatalog(fail = false) {
  const state = { calls: 0 }
  const catalog = async () => {
    state.calls++
    if (fail) throw new Error('offline fixture')
    return fetchCodexModelCatalog({ accessToken: 'fixture', accountId: undefined, planType: undefined },
      { fetchImplementation: (async () => Response.json({ models: LIVE_MODELS })) as never })
  }
  return { state, catalog }
}

/** Left half red, right half blue: content a model could describe, and we can check after JPEG. */
function splitPng(width = 64, height = 32): Buffer {
  const row = Buffer.alloc(1 + width * 4)
  for (let x = 0; x < width; x++) row.set(x < width / 2 ? [230, 20, 20, 255] : [20, 20, 230, 255], 1 + x * 4)
  return png(width, height, [], Buffer.concat(Array.from({ length: height }, () => row)))
}

async function decodedPixel(dataUrl: string, width: number, x: number, y: number): Promise<number[]> {
  const proc = Bun.spawn([mediaExecutable('ffmpeg'), '-v', 'error', '-nostdin', '-i', 'pipe:0', '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1'],
    { stdin: Buffer.from(dataUrl.slice(dataUrl.indexOf(',') + 1), 'base64'), stdout: 'pipe', stderr: 'ignore' })
  const raw = Buffer.from(await new Response(proc.stdout).arrayBuffer())
  if (await proc.exited !== 0) throw new Error('ffmpeg decode failed')
  const at = (y * width + x) * 3
  return [raw[at]!, raw[at + 1]!, raw[at + 2]!]
}

/** The pixels in the next request decode to the fixture's content, and both provider adapters carry them. */
async function expectRealPixels(request: CompletionRequest, model: string) {
  const pixels = urls(request)
  expect(pixels).toHaveLength(1)
  expect(pixels[0]!.startsWith(JPEG_PREFIX)).toBe(true)
  const [lr, , lb] = await decodedPixel(pixels[0]!, 64, 8, 16), [rr, , rb] = await decodedPixel(pixels[0]!, 64, 56, 16)
  expect(lr! > 150 && lb! < 90).toBe(true)
  expect(rb! > 150 && rr! < 90).toBe(true)
  let body: { input?: unknown } = {}
  const responses = new ResponsesApiClient({
    providerName: 'openai-codex', apiKey: 'fixture', baseUrl: 'https://proxy.invalid/v1', codexTransport: 'sse',
    fetchImplementation: (async (_u: string, init?: RequestInit) => {
      body = JSON.parse(String(init?.body))
      return sseResponse(['data: {"type":"response.completed","response":{"status":"completed"}}\n\ndata: [DONE]\n\n'])
    }) as never,
  })
  for await (const _ of responses.stream({ model, messages: request.messages })) { /* drain */ }
  const parts = (Array.isArray(body.input) ? body.input : []).flatMap((m: { content?: unknown }) => Array.isArray(m.content) ? m.content : [])
  expect(parts.filter((p: { type?: string }) => p.type === 'input_image').map((p: { image_url?: string }) => p.image_url)).toEqual(pixels)
  expect(claudeCodeTranscript(request.messages).filter(b => b.type === 'image')).toHaveLength(1)
}

interface ViewRun { readonly requests: CompletionRequest[]; readonly catalogCalls: number }
async function viewImage(model: string, options: { path?: string; text?: string; fail?: boolean; policy?: string; stale?: boolean } = {}): Promise<ViewRun> {
  // Reported capabilities live in one process-wide map; each run models a fresh daemon.
  clearReportedCapabilities()
  // A partial report without image input, as model discovery or context probing leaves behind.
  if (options.stale) reportModelCapability('openai-codex', model, { contextLimit: 272_000, reasoning: { supported: true, canDisable: false, efforts: ['low', 'high'] } })
  const path = options.path ?? 'example.png'
  const { state, catalog } = liveCatalog(options.fail)
  const requests: CompletionRequest[] = []
  const fake: LlmClient = {
    async *stream() {},
    async complete(request) {
      requests.push(request)
      return { content: requests.length === 1 ? '' : 'Done', toolCalls: requests.length === 1
        ? [{ type: 'function', id: 'view', function: { name: 'view_image', arguments: { path } } }] : [] }
    },
  }
  return withTempDir(async root => {
    await withInMemoryDaemon(async ({ client, dir }) => {
      await writeFile(join(dir, 'example.png'), splitPng())
      await writeFile(join(dir, '.env.png'), splitPng())
      if (options.policy) { await mkdir(join(dir, '.xerxes'), { recursive: true }); await writeFile(join(dir, '.xerxes', 'data-policy.yaml'), options.policy) }
      await client.call('superagent.open')
      expect(await client.call('superagent.config', { profile: 'codex', model, effort: null })).toMatchObject({ config: { profile: 'codex', model } })
      // Like a fresh daemon: nothing has loaded the provider's model list yet.
      expect(state.calls).toBe(0)
      expect(await client.call('superagent.send', { text: options.text ?? `View ${path}` })).toMatchObject({ accepted: true })
      await waitUntil(() => requests.length === 2, 6000, 10)
      // Admitted pixels are single-use: replaying them over the external RPC is refused.
      if (urls(requests[1]!).length > 0) {
        const replay = await client.call('hub.model.complete', { profile: 'codex', model, system: '', messages: requests[1]!.messages.slice(-1) })
        expect(replay).toMatchObject({ ok: false })
      }
    }, { serverOptions: { profileStore: codexProfiles(root), localSuperagentDbPath: join(root, 'local.db'), hubModelClientFactory: () => fake, codexModelCatalog: catalog } })
    return { requests, catalogCalls: state.calls }
  })
}

mediaTest('view_image on Codex gpt-6.3-astra with no cached capability refreshes once and the next request carries the real pixels', async () => {
  const { requests, catalogCalls } = await viewImage(VISION)
  expect(catalogCalls).toBe(1)
  const next = requests[1]!
  expect(next.model).toBe(VISION)
  expect(next.tools?.map(t => t.function.name)).toContain('view_image')
  expect(toolText(next)).not.toContain('vision')
  expect(toolText(next)).not.toContain('base64')
  await expectRealPixels(next, VISION)
})

mediaTest('a stale capability without image input is not trusted: view_image refreshes and then sends the real pixels', async () => {
  const { requests, catalogCalls } = await viewImage(VISION, { stale: true })
  expect(catalogCalls).toBe(1)
  expect(toolText(requests[1]!)).not.toContain('vision')
  await expectRealPixels(requests[1]!, VISION)
})

mediaTest('view_image stays refused for a text-only model, an unreachable model list, protected paths and private data policy', async () => {
  const textOnly = await viewImage(TEXT_ONLY)
  expect(urls(textOnly.requests[1]!)).toEqual([])
  expect(toolText(textOnly.requests[1]!)).toContain("doesn't accept images")

  const offline = await viewImage(VISION, { fail: true })
  expect(offline.catalogCalls).toBeGreaterThanOrEqual(1)
  expect(urls(offline.requests[1]!)).toEqual([])
  expect(toolText(offline.requests[1]!)).toContain('vision support unknown')

  const secret = await viewImage(VISION, { path: '.env.png' })
  expect(urls(secret.requests[1]!)).toEqual([])
  expect(toolText(secret.requests[1]!)).toContain('Refused private or unsafe media path')

  const unmentioned = await viewImage(VISION, { path: '/etc/example.png', text: 'Look at my screenshot' })
  expect(urls(unmentioned.requests[1]!)).toEqual([])
  expect(toolText(unmentioned.requests[1]!)).toContain('private')
  // Project data-policy enforcement needs data_boundary != off; superagentMedia.test.ts covers it.
})

async function withDesktop(fail: boolean, body: (ctx: { attach: (path: string) => Promise<AttachmentResult>; host: DaemonRpc; home: string; requests: CompletionRequest[]; calls: () => number }) => Promise<void>) {
  clearReportedCapabilities()
  await withTempDir(async home => {
    const env = { XERXES_HOME: home }, socketPath = daemonAddress(home, env).socketPath
    await mkdir(join(home, 'daemon'))
    const { state, catalog } = liveCatalog(fail)
    const requests: CompletionRequest[] = []
    const fake: LlmClient = { async *stream() {}, async complete(request) { requests.push(request); return { content: 'Seen', toolCalls: [] } } }
    const auth = desktopPersonalization(home)!
    const runtime = new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: home, sessionDirectory: join(home, 'sessions'), model: 'offline' })
    const server = new DaemonServer({ runtime, projectDirectory: home, socketPath, personalization: auth, profileStore: codexProfiles(home),
      localSuperagentDbPath: join(home, 'local.db'), hubModelClientFactory: () => fake, codexModelCatalog: catalog })
    await server.start()
    const host = new DaemonRpc({ env, projectDir: home, personalDesktop: true, launch: () => { throw new Error('No launcher') } })
    try {
      await host.call('superagent.open')
      await host.call('superagent.config', { profile: 'codex', model: VISION, effort: null })
      await body({ attach: path => host.call<AttachmentResult>('superagent.attach', { path }), host, home, requests, calls: () => state.calls })
    } finally { host.dispose(); await server.stop(); auth.close() }
  })
}

mediaTest('a pasted screenshot on Codex gpt-6.3-astra is confirmed from the live list and its pixels reach the first request', () => withDesktop(false, async ({ attach, host, home, requests, calls }) => {
  expect(calls()).toBe(0)
  const pasted = await registerSelection(home, splitPng(), 'png', attach)
  if (!pasted.ok) throw new Error(pasted.error)
  expect(calls()).toBe(1)
  expect(await host.call('superagent.send', { text: 'What colors are in this?', attachment_ids: [pasted.attachment.id] })).toMatchObject({ accepted: true })
  await waitUntil(() => requests.length === 1, 6000, 10)
  expect(requests[0]!.model).toBe(VISION)
  expect(urls(requests[0]!)).toEqual([pasted.attachment.preview!])
  await expectRealPixels(requests[0]!, VISION)
}))

mediaTest('a paste is refused, without a model request, when the live model list cannot confirm image input', () => withDesktop(true, async ({ attach, home, requests, calls }) => {
  const pasted = await registerSelection(home, splitPng(), 'png', attach)
  expect(pasted.ok).toBe(false)
  if (!pasted.ok) expect(pasted.error).toContain('vision support unknown')
  expect(calls()).toBeGreaterThanOrEqual(1)
  expect(requests).toHaveLength(0)
}))
