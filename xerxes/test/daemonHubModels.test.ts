// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, beforeEach, expect, test } from 'bun:test'
import { generateKeyPairSync, randomUUID, type KeyObject } from 'node:crypto'
import { rm } from 'node:fs/promises'
import { join } from 'node:path'

import { ProfileStore, type ProviderProfile } from '../src/bridge/profiles.js'
import { InMemoryDaemonRuntime } from '../src/daemon/runtime.js'
import { DaemonServer } from '../src/daemon/server.js'
import { CompletionDeadlineError, type CompletionRequest, type LlmClient, type LlmCompletion } from '../src/llms/client.js'
import type { JsonRpcPayload } from '../src/protocol/jsonRpc.js'
import { paramsHash, signHubAuth, type HubAuthClaims } from '../src/security/hubAuthEnvelope.js'
import { HubIdentityVerifier, enrollHub } from '../src/security/hubIdentityVerifier.js'
import { clearModelsDev, seedModelsDev } from './fixtures/modelsDev.js'
import { captureEnvelope } from './support/captureImage.js'
import { InMemoryDaemonClient } from './support/daemonHarness.js'
import { deferred, makeTempDir, waitUntil } from './support/tempWorkspace.js'

const API_KEY = 'sk-test-secret-key-1234567890abcdef', BASE_URL = 'https://api.openai.com/v1'
const directories: string[] = [], nativeFetch = globalThis.fetch
let listing: 'ok' | 'fail' = 'ok'

beforeEach(() => {
  listing = 'ok'; seedModelsDev()
  globalThis.fetch = (async (input: RequestInfo | URL) => {
    const url = String(input)
    if (url.startsWith(BASE_URL) && url.includes('/models')) {
      if (listing === 'fail') throw new Error(`connect failed for ${BASE_URL}/models using key ${API_KEY}`)
      return new Response(JSON.stringify({ data: [{ id: 'gpt-5.1' }, { id: 'gpt-5' }] }))
    }
    return new Response('{}', { status: 404 })
  }) as typeof globalThis.fetch
})
afterEach(async () => { globalThis.fetch = nativeFetch; clearModelsDev(); for (const d of directories.splice(0)) await rm(d, { recursive: true, force: true }) })

class FakeLlm implements LlmClient {
  readonly requests: CompletionRequest[] = []
  readonly signals: AbortSignal[] = []
  readonly gate = deferred()
  gated = false; hangs = false; failure: Error | undefined; closed = 0
  reply: LlmCompletion = { content: 'hello from the fake', toolCalls: [], usage: { inputTokens: 11, outputTokens: 7 } }
  async *stream(): AsyncGenerator<never> {}
  async complete(request: CompletionRequest, signal?: AbortSignal): Promise<LlmCompletion> {
    this.requests.push(request); if (signal) this.signals.push(signal); if (this.failure) throw this.failure
    if (this.gated || this.hangs) {
      const aborted = new Promise<never>((_, reject) => signal?.addEventListener('abort', () => reject(signal.reason), { once: true }))
      await Promise.race([this.hangs ? new Promise<never>(() => undefined) : this.gate.promise, aborted])
    }
    return this.reply
  }
  close(): void { this.closed += 1 }
}

async function rig(options: { timeoutMs?: number; authorizeImages?: (req: CompletionRequest, p: ProviderProfile, s?: AbortSignal) => Promise<boolean> } = {}) {
  const root = await makeTempDir('xerxes-hub-models-'); directories.push(root)
  const pair = generateKeyPairSync('ed25519'), enrollments = join(root, 'hub-enrollments.json')
  enrollHub(enrollments, { hub_id: 'hub-1', public_key_pem: pair.publicKey.export({ type: 'spki', format: 'pem' }).toString(), project_dirs: [root] })
  const profiles = new ProfileStore(join(root, 'profiles.json'))
  profiles.save({ apiKey: API_KEY, baseUrl: BASE_URL, model: 'gpt-5.1', name: 'work', provider: 'openai' })
  profiles.save({ apiKey: '', baseUrl: 'http://127.0.0.1:11434/v1', model: 'qwen', name: 'local', provider: 'ollama', setActive: false })
  const fake = new FakeLlm(), runtime = new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: root, model: 'protocol-model', sessionDirectory: join(root, 'sessions') })
  const server = new DaemonServer({
    socketPath: join(root, 'daemon.sock'), projectDirectory: root, runtime, autoTitle: false, autoSnapshotTurns: false,
    eventJournal: { directory: join(root, 'events') }, hubEnrollmentPath: enrollments, profileStore: profiles, hubModelClientFactory: () => fake,
    ...(options.authorizeImages === undefined ? {} : { hubModelAuthorizeImages: options.authorizeImages }),
    ...(options.timeoutMs === undefined ? {} : { hubModelTimeoutMs: options.timeoutMs })
  })
  const clients: InMemoryDaemonClient[] = []
  const open = () => { const c = new InMemoryDaemonClient(server, `hub-${clients.length + 1}`); clients.push(c); return c }
  const client = open()
  return {
    root, client, open, fake, profiles, enrollments, privateKey: pair.privateKey as KeyObject,
    sign(method: string, params: JsonRpcPayload, scopes: readonly string[], kind: 'agent' | 'user' = 'agent'): JsonRpcPayload {
      const claims: HubAuthClaims = {
        hub_id: 'hub-1', principal_id: 'xerxes', principal_kind: kind, ...(kind === 'agent' ? {} : { user_id: 'user-a', device_id: 'phone-a' }),
        display_name: 'XERXES', workspace_id: 'ws-1', method, params_hash: paramsHash(params), request_id: randomUUID(), nonce: randomUUID(),
        issued_at: Date.now(), expires_at: Date.now() + 60_000, scopes,
      }
      return { ...params, hub_auth: signHubAuth(claims, pair.privateKey) as unknown as JsonRpcPayload }
    },
    async stop() { for (const c of clients) c.close(); await server.stop() },
  }
}

const completion = (over: JsonRpcPayload = {}): JsonRpcPayload => ({
  profile: 'work', model: 'gpt-5.1', system: 'You are XERXES.', messages: [{ role: 'user', content: 'Alice: what is running?' }], tools: [], ...over,
})

test('a configured image admission passes bounded actual PNG parts through the Hub model relay', async () => {
  let admitted = 0
  const r = await rig({ authorizeImages: async (request, profile) => {
    expect(profile.name).toBe('work'); expect(request.messages.some(m => Array.isArray(m.content) && m.content.some(p => p.type === 'image_url'))).toBe(true)
    admitted += 1; return true
  } })
  try {
    const url = `data:image/png;base64,${captureEnvelope().png_base64}`
    expect((await r.client.call('hub.model.complete', completion({ messages: [{ role: 'user', content: [{ type: 'image_url', image_url: { url } }] }] }))).ok).toBe(true)
    expect(admitted).toBe(1); expect(r.fake.requests[0]?.messages.some(m => Array.isArray(m.content) && m.content.some(p => p.type === 'image_url'))).toBe(true)
  } finally { await r.stop() }
})

test('the model relay refuses images without configured admission and never fetches remote image URLs', async () => {
  const r = await rig()
  try {
    for (const url of [`data:image/png;base64,${captureEnvelope().png_base64}`, 'https://elsewhere.invalid/private.png']) {
      expect((await r.client.call('hub.model.complete', completion({ messages: [{ role: 'user', content: [{ type: 'image_url', image_url: { url } }] }] }))).ok).toBe(false)
    }
    expect(r.fake.requests).toHaveLength(0)
  } finally { await r.stop() }
})

test('the catalog lists profiles without any credential, endpoint or token', async () => {
  const r = await rig()
  try {
    const result = await r.client.call('hub.models.catalog'); expect(result.ok).toBe(true); expect(typeof result.hostname).toBe('string')
    const profiles = result.profiles as Record<string, unknown>[], work = profiles.find(p => p.name === 'work')!
    expect(Object.keys(work).sort()).toEqual(['default_model', 'label', 'name', 'provider', 'signs_in'])
    expect(work).toMatchObject({ provider: 'openai', default_model: 'gpt-5.1', signs_in: expect.any(Boolean) })
    expect(profiles.some(p => p.name === 'local')).toBe(true); const wire = JSON.stringify(result); expect(wire).not.toContain(API_KEY); expect(wire).not.toContain('api.openai.com'); expect(wire).not.toContain('11434')
  } finally { await r.stop() }
})

test('options lists models and efforts; a failing listing falls back to the configured model with a scrubbed note', async () => {
  const r = await rig()
  try {
    const ok = await r.client.call('hub.models.options', { profile: 'work' })
    expect(ok).toMatchObject({ ok: true, profile: 'work', provider: 'openai', model: 'gpt-5.1' })
    expect((ok.models as { id: string }[]).map(m => m.id)).toEqual(['gpt-5.1', 'gpt-5'])
    expect((ok.efforts as { effort: string }[]).map(e => e.effort)).toContain('high'); expect('default_effort' in ok).toBe(true)
    expect((await r.client.call('hub.models.options', { profile: 'work', model: 'gpt-5' })).model).toBe('gpt-5'); listing = 'fail'
    const fallback = await r.client.call('hub.models.options', { profile: 'work' }); expect(fallback.ok).toBe(true)
    expect((fallback.models as { id: string }[]).map(m => m.id)).toEqual(['gpt-5.1', 'gpt-5']); expect(typeof fallback.models_note).toBe('string'); expect((fallback.models_note as string).length).toBeGreaterThan(0)
    const wire = JSON.stringify(fallback); expect(wire).not.toContain(API_KEY); expect(wire).not.toContain('api.openai.com')
    expect(await r.client.call('hub.models.options', { profile: 'nope' })).toMatchObject({ ok: false, code: 'unknown_profile' })
    expect(await r.client.call('hub.models.options', {})).toMatchObject({ ok: false, code: 'invalid_request' })
  } finally { await r.stop() }
})

test('complete runs one non-streaming completion and returns text, tool calls (JSON string arguments) and usage', async () => {
  const r = await rig()
  try {
    r.fake.reply = { content: 'on it', toolCalls: [{ id: 'call-1', type: 'function', function: { name: 'task_list', arguments: { limit: 3 } } }], usage: { inputTokens: 120, outputTokens: 30 } }
    const tools = [{ type: 'function', function: { name: 'task_list', description: 'List tasks', parameters: { type: 'object', properties: { limit: { type: 'number' } } } } }]
    const messages = [
      { role: 'user', content: 'Alice: list tasks' },
      { role: 'assistant', content: '', tool_calls: [{ id: 'c0', type: 'function', function: { name: 'task_list', arguments: { limit: 1 } } }] },
      { role: 'tool', name: 'task_list', tool_call_id: 'c0', content: '<untrusted>[]</untrusted>' },
    ]
    expect(await r.client.call('hub.model.complete', completion({ messages, tools }))).toEqual({
      ok: true, text: 'on it', tool_calls: [{ id: 'call-1', name: 'task_list', arguments: '{"limit":3}' }], usage: { input_tokens: 120, output_tokens: 30 },
    })
    const seen = r.fake.requests[0]!; expect(seen.model).toBe('gpt-5.1'); expect(seen.maxTokens).toBe(8192)
    expect(seen.messages[0]).toEqual({ role: 'system', content: 'You are XERXES.' }); expect(seen.messages).toHaveLength(4)
    expect(seen.tools?.[0]?.function.name).toBe('task_list'); expect(seen.thinking).toBeUndefined(); expect(r.fake.closed).toBe(1)
  } finally { await r.stop() }
})

test('complete maps the thinking effort onto the request and refuses an unsupported one', async () => {
  const r = await rig()
  try {
    await r.client.call('hub.model.complete', completion({ effort: 'high', max_tokens: 500 }))
    expect(r.fake.requests[0]).toMatchObject({ maxTokens: 500, thinking: { effort: 'high' } })
    await r.client.call('hub.model.complete', completion({ effort: 'off' })); expect(r.fake.requests[1]!.thinking).toEqual({ effort: 'none' })
    expect(await r.client.call('hub.model.complete', completion({ effort: 'ultra-mega' }))).toMatchObject({ ok: false, code: 'invalid_request' })
    expect(r.fake.requests).toHaveLength(2)
  } finally { await r.stop() }
})

test('complete rejects unknown profiles, oversize and badly shaped requests without calling the provider', async () => {
  const r = await rig()
  try {
    expect(await r.client.call('hub.model.complete', completion({ profile: 'nope' }))).toMatchObject({ ok: false, code: 'unknown_profile' })
    expect(await r.client.call('hub.model.complete', completion({ system: 'x'.repeat(1024 * 1024 + 10) }))).toMatchObject({ ok: false, code: 'invalid_request' })
    for (const params of [
      completion({ messages: 'hi' }), completion({ messages: [] }), completion({ messages: [{ role: 'wizard', content: 'x' }] }),
      completion({ messages: [{ role: 'tool', content: 'x' }] }),
      completion({ tools: [{ type: 'function', function: { name: 'bad name!', description: '', parameters: {} } }] }), completion({ tools: 'all' }),
      completion({ max_tokens: 9000 }), completion({ max_tokens: 0 }), completion({ system: 5 }), completion({ model: '' }),
    ]) expect(await r.client.call('hub.model.complete', params)).toMatchObject({ ok: false, code: 'invalid_request' })
    expect(r.fake.requests).toHaveLength(0)
  } finally { await r.stop() }
})

test('a provider deadline reports the actual duration when the Hub has no deadline', async () => {
  const r = await rig({ timeoutMs: Infinity })
  try {
    r.fake.failure = new CompletionDeadlineError(120_000)
    const result = await r.client.call('hub.model.complete', completion())
    expect(result).toMatchObject({ ok: false, code: 'timeout' })
    expect(result.error).toContain('timed out after 120 s')
    expect(result.error).not.toContain('Infinity')
    expect(result.error).not.toContain('XERXES_HUB_MODEL_TIMEOUT_MS')
  } finally { await r.stop() }
})

test('provider failures and timeouts are typed and never echo the key or endpoint', async () => {
  const r = await rig({ timeoutMs: 80 })
  try {
    r.fake.failure = new Error(`401 from ${BASE_URL}/chat/completions: invalid key ${API_KEY}`)
    const failed = await r.client.call('hub.model.complete', completion()); expect(failed).toMatchObject({ ok: false, code: 'provider_failed' })
    expect(JSON.stringify(failed)).not.toContain(API_KEY); expect(JSON.stringify(failed)).not.toContain('api.openai.com'); r.fake.failure = undefined
    r.fake.hangs = true; const timedOut = await r.client.call('hub.model.complete', completion())
    expect(timedOut).toMatchObject({ ok: false, code: 'timeout' }); expect(String(timedOut.error)).toContain('gpt-5.1'); expect(String(timedOut.error)).toContain('work'); expect(String(timedOut.error)).toContain('XERXES_HUB_MODEL_TIMEOUT_MS')
  } finally { await r.stop() }
})

test('at most two completions run at once; the third is busy and capacity returns afterwards', async () => {
  const r = await rig()
  try {
    r.fake.gated = true; const first = r.client.call('hub.model.complete', completion()), second = r.client.call('hub.model.complete', completion())
    await waitUntil(() => r.fake.requests.length === 2, 5_000, 2)
    expect(await r.client.call('hub.model.complete', completion())).toMatchObject({ ok: false, code: 'busy' }); r.fake.gate.resolve()
    expect(await first).toMatchObject({ ok: true }); expect(await second).toMatchObject({ ok: true }); r.fake.gated = false
    expect(await r.client.call('hub.model.complete', completion())).toMatchObject({ ok: true })
  } finally { r.fake.gate.resolve(); await r.stop() }
})

test('a completion is aborted when its connection closes, and frees its slot', async () => {
  const r = await rig()
  try {
    r.fake.gated = true; const other = r.open(); void other.call('hub.model.complete', completion()).catch(() => undefined)
    await waitUntil(() => r.fake.signals.length === 1, 5_000, 2); expect(r.fake.signals[0]!.aborted).toBe(false); other.close()
    await waitUntil(() => r.fake.signals[0]!.aborted, 5_000, 2); r.fake.gated = false; await waitUntil(() => r.fake.closed === 1, 5_000, 2)
    expect(await r.client.call('hub.model.complete', completion())).toMatchObject({ ok: true })
  } finally { r.fake.gate.resolve(); await r.stop() }
})

test('runtime.status advertises hub_models_v1_supported', async () => {
  const r = await rig()
  try { expect(await r.client.call('runtime.status')).toMatchObject({ hub_models_v1_supported: true, principal_auth_v1_supported: true }) } finally { await r.stop() }
})

test('a hub-signed call needs the supervisor.model scope; with it all three methods work', async () => {
  const r = await rig()
  try {
    for (const [method, params] of [['hub.models.catalog', {}], ['hub.models.options', { profile: 'work' }], ['hub.model.complete', completion()]] as [string, JsonRpcPayload][]) {
      await expect(r.client.call(method, r.sign(method, params, ['session.read', 'session.submit']))).rejects.toThrow('supervisor.model')
      expect((await r.client.call(method, r.sign(method, params, ['supervisor.model']))).ok).toBe(true)
    }
    expect((await r.client.call('hub.models.catalog', r.sign('hub.models.catalog', {}, ['supervisor.model'], 'user'))).ok).toBe(true)
    await expect(r.client.call('hub.enroll', r.sign('hub.enroll', { hub_id: 'x', public_key_pem: 'y' }, ['supervisor.model']))).rejects.toThrow('-32001')
  } finally { await r.stop() }
})

test('hub.enroll all_projects pins the machine: hub.list reports it and the key verifies for unrelated projects', async () => {
  const r = await rig()
  try {
    const machine = generateKeyPairSync('ed25519'), pem = machine.publicKey.export({ type: 'spki', format: 'pem' }).toString()
    expect(await r.client.call('hub.enroll', { hub_id: 'hub-all', public_key_pem: pem, all_projects: true })).toMatchObject({ ok: true, hub: { hub_id: 'hub-all', project_dirs: ['/'], all_projects: true } })
    expect(await r.client.call('hub.enroll', { hub_id: 'hub-bad', public_key_pem: pem, all_projects: 'yes' })).toMatchObject({ ok: false })
    const listed = (await r.client.call('hub.list')).hubs as { hub_id: string; all_projects: boolean }[]
    expect(listed.find(h => h.hub_id === 'hub-all')?.all_projects).toBe(true); expect(listed.find(h => h.hub_id === 'hub-1')?.all_projects).toBe(false)
    const again = await r.client.call('hub.enroll', { hub_id: 'hub-all', public_key_pem: pem, all_projects: true, project_dirs: [r.root] })
    expect((again.hub as { project_dirs: string[] }).project_dirs).toContain('/')
    const verifier = new HubIdentityVerifier({ path: r.enrollments }), dirA = await makeTempDir('xh-all-a-'), dirB = await makeTempDir('xh-all-b-'); directories.push(dirA, dirB)
    const signEnv = (hub_id: string, key: KeyObject) => signHubAuth({ hub_id, principal_id: 'xerxes', principal_kind: 'agent', display_name: 'XERXES', workspace_id: 'ws', method: 'hub.models.catalog', params_hash: paramsHash({}), request_id: randomUUID(), nonce: randomUUID(), issued_at: Date.now(), expires_at: Date.now() + 60_000, scopes: ['supervisor.model'] }, key)
    for (const projectDir of [dirA, dirB]) expect(verifier.verify(signEnv('hub-all', machine.privateKey), { method: 'hub.models.catalog', params: {}, projectDir })).toMatchObject({ ok: true })
    expect(verifier.verify(signEnv('hub-1', r.privateKey), { method: 'hub.models.catalog', params: {}, projectDir: dirA })).toMatchObject({ ok: false, reason: 'hub_not_enrolled_for_project' })
  } finally { await r.stop() }
})
