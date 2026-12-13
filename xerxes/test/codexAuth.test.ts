// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { CODEX_PROVIDER, CodexSession, codexAuthHeaders, codexClaims, codexOAuthConfig, fetchCodexModelCatalog, importCodexCliTokens } from '../src/auth/codexAuth.js'
import { CredentialStorage } from '../src/auth/storage.js'
import { CODEX_PROFILE_NAME, ProfileStore } from '../src/bridge/profiles.js'
import { compactionCompletionPort } from '../src/daemon/compactionRunner.js'
import { clearCodexZstdFallback, createLlmClient, ResponsesApiClient, type LlmClient } from '../src/llms/client.js'
import { detectProvider, getApiKey, resolveProvider } from '../src/llms/providerRegistry.js'
import { fallbackReasoningLevels, isGradedEffort, providerReasoningLevels, REASONING_OFF, resolveEffort, selectableEfforts } from '../src/llms/reasoningLevels.js'
import { OAuthToken } from '../src/mcp/oauth.js'
import { sseResponse } from './support/mockProvider.js'
import { withTempDir } from './support/tempWorkspace.js'

const COMPLETED_SSE = 'data: {"type":"response.completed","response":{"status":"completed"}}\n\ndata: [DONE]\n\n'
const enc = (v: unknown) => Buffer.from(JSON.stringify(v), 'utf8').toString('base64url')
const accessToken = (o: { accountId?: string; email?: string; expiresAt?: number; plan?: string } = {}) => `${enc({ alg: 'none' })}.${enc({
  'https://api.openai.com/auth': {
    ...(o.accountId === undefined ? {} : { chatgpt_account_id: o.accountId }),
    ...(o.plan === undefined ? {} : { chatgpt_plan_type: o.plan }),
  },
  ...(o.email === undefined ? {} : { 'https://api.openai.com/profile': { email: o.email } }),
  ...(o.expiresAt === undefined ? {} : { exp: o.expiresAt }),
})}.`

const inHome = (run: (home: string, storage: CredentialStorage) => Promise<void>) =>
  withTempDir(home => run(home, new CredentialStorage(join(home, 'credentials'))), 'xerxes-codex-')
const writeCliAuth = (home: string, body: unknown, subDir = '.codex') =>
  Bun.write(join(home, subDir, 'auth.json'), typeof body === 'string' ? body : JSON.stringify(body))
const saveTok = (storage: CredentialStorage, access: string, refreshToken: string, expiresAt: number) =>
  storage.save(CODEX_PROVIDER, new OAuthToken({ accessToken: access, refreshToken, expiresAt }))
const mkSession = (home: string, storage: CredentialStorage, opts: Partial<ConstructorParameters<typeof CodexSession>[0]> = {}) =>
  new CodexSession({ environment: {}, homeDirectory: home, now: () => 900, storage, ...opts })

async function drain(client: LlmClient, req: Record<string, unknown>): Promise<string> {
  let out = ''
  for await (const d of client.stream(req as never)) if (d.content) out += d.content
  return out
}

async function capturedResponsesBody(model: string, overrides: Record<string, unknown>, req: Record<string, unknown>, factoryOpts: Record<string, unknown> = {}) {
  let body: Record<string, unknown> = {}
  const client = createLlmClient(model, overrides, {
    responsesApi: true, apiKey: 'sk-test', ...factoryOpts,
    fetchImplementation: (async (_u: string, init?: RequestInit) => { body = JSON.parse(String(init?.body)); return sseResponse([COMPLETED_SSE]) }) as never,
  })
  await drain(client, req)
  return body
}

test('codexClaims reads the account, plan, and expiry a Codex access token carries', () => {
  expect(codexClaims(accessToken({ accountId: 'acct-1', email: 'user@example.invalid', expiresAt: 1_800_000_000, plan: 'pro' })))
    .toEqual({ accountId: 'acct-1', email: 'user@example.invalid', expiresAt: 1_800_000_000, planType: 'pro' })
})

test('codexClaims degrades to undefined fields instead of throwing on a non-JWT', () => {
  expect(codexClaims('not-a-jwt')).toEqual({ accountId: undefined, email: undefined, expiresAt: undefined, planType: undefined })
})

test('the Codex CLI session on the machine is adopted when Xerxes has none', () => inHome(async home => {
  await writeCliAuth(home, { tokens: { access_token: accessToken({ accountId: 'acct-9', expiresAt: 2_000_000_000 }), refresh_token: 'r1' } })
  const imported = await importCodexCliTokens({}, home)
  expect(imported?.accessToken).toContain('.')
  expect(imported?.refreshToken).toBe('r1')
  expect(imported?.expiresAt).toBe(2_000_000_000)
}))

test('an absent, malformed, or API-key-only Codex CLI auth file yields no session', () => inHome(async home => {
  expect(await importCodexCliTokens({}, home)).toBeUndefined()
  await writeCliAuth(home, { OPENAI_API_KEY: 'sk-test' })
  expect(await importCodexCliTokens({}, home)).toBeUndefined()
  await writeCliAuth(home, '{ not json')
  expect(await importCodexCliTokens({}, home)).toBeUndefined()
}))

test('CODEX_HOME redirects the CLI-session lookup', () => inHome(async home => {
  await writeCliAuth(home, { tokens: { access_token: accessToken({ accountId: 'a' }), refresh_token: 'r' } }, 'elsewhere')
  expect(await importCodexCliTokens({ CODEX_HOME: join(home, 'elsewhere') }, home)).toBeDefined()
  expect(await importCodexCliTokens({}, home)).toBeUndefined()
}))

test('an adopted CLI session is persisted so it survives the CLI being removed', () => inHome(async (home, storage) => {
  await writeCliAuth(home, { tokens: { access_token: accessToken({ accountId: 'acct-2', expiresAt: 2_000_000_000, plan: 'plus' }), refresh_token: 'r2' } })
  const session = mkSession(home, storage, { now: () => 1_000 })
  expect((await session.credential()).planType).toBe('plus')
  expect((await storage.load(CODEX_PROVIDER))?.refreshToken).toBe('r2')
  await rm(join(home, '.codex'), { force: true, recursive: true })
  expect((await session.credential()).planType).toBe('plus')
}))

test('an expiring session is refreshed and the rotated token is stored', () => inHome(async (home, storage) => {
  await saveTok(storage, accessToken({ accountId: 'acct-3', expiresAt: 1_000 }), 'old-refresh', 1_000)
  const fresh = accessToken({ accountId: 'acct-3', expiresAt: 99_000, plan: 'pro' })
  let sentBody = ''
  const cred = await mkSession(home, storage, {
    fetchImplementation: (async (_u: string, init?: RequestInit) => { sentBody = String(init?.body ?? ''); return Response.json({ access_token: fresh, refresh_token: 'new-refresh', expires_in: 3_600 }) }) as never,
  }).credential()
  expect(cred.accessToken).toBe(fresh)
  expect(cred.planType).toBe('pro')
  expect(sentBody).toContain('grant_type=refresh_token')
  expect(sentBody).toContain('refresh_token=old-refresh')
  expect((await storage.load(CODEX_PROVIDER))?.refreshToken).toBe('new-refresh')
}))

test('Codex refresh rejects an insecure token endpoint override before making a request', () => inHome(async (home, storage) => {
  await saveTok(storage, accessToken({ expiresAt: 1_000 }), 'secret-refresh', 1_000)
  let requests = 0
  const session = mkSession(home, storage, {
    environment: { CODEX_REFRESH_TOKEN_URL_OVERRIDE: 'http://attacker.invalid/oauth/token' },
    fetchImplementation: (async () => { requests += 1; return new Response('{}', { status: 200 }) }) as never,
  })
  await expect(session.credential()).rejects.toThrow(/tokenUrl must use HTTPS/)
  expect(requests).toBe(0)
}))

test('Codex refresh disables automatic redirects that could leak refresh credentials', () => inHome(async (home, storage) => {
  await saveTok(storage, accessToken({ expiresAt: 1_000 }), 'secret-refresh', 1_000)
  let redirect: RequestRedirect | undefined
  const session = mkSession(home, storage, { fetchImplementation: (async (_u: string, init?: RequestInit) => { redirect = init?.redirect; return new Response('redirect refused', { status: 302 }) }) as never })
  await expect(session.credential()).rejects.toThrow(/refresh failed \(302\)/)
  expect(redirect).toBe('manual')
}))

test('a refresh response that omits refresh_token keeps the existing one', () => inHome(async (home, storage) => {
  await saveTok(storage, accessToken({ expiresAt: 1_000 }), 'keep-me', 1_000)
  await mkSession(home, storage, { fetchImplementation: (async () => Response.json({ access_token: accessToken({ expiresAt: 99_000 }), expires_in: 3_600 })) as never }).credential()
  expect((await storage.load(CODEX_PROVIDER))?.refreshToken).toBe('keep-me')
}))

test('a quota 429 is reported as exhausted usage, not as a broken credential', () => inHome(async (home, storage) => {
  await saveTok(storage, accessToken({ expiresAt: 1_000 }), 'r', 1_000)
  await expect(mkSession(home, storage, { fetchImplementation: (async () => new Response('{"detail":"limit"}', { status: 429, headers: { 'retry-after': '60' } })) as never }).credential()).rejects.toThrow(/quota is exhausted/i)
}))

test('resolution without any session names the command that fixes it', () => inHome(async (home, storage) => {
  await expect(mkSession(home, storage, { now: () => 1 }).credential()).rejects.toThrow(/xerxes auth login codex/)
}))

test('a fresher Codex CLI session is re-adopted over a stale stored one', () => inHome(async (home, storage) => {
  await saveTok(storage, accessToken({ accountId: 'acct-old', expiresAt: 2_000 }), 'stale-refresh', 2_000)
  await writeCliAuth(home, { tokens: { access_token: accessToken({ accountId: 'acct-new', expiresAt: 50_000, plan: 'pro' }), refresh_token: 'fresh-refresh' } })
  const cred = await mkSession(home, storage, { now: () => 1_000 }).credential()
  expect(cred.accountId).toBe('acct-new')
  expect(cred.planType).toBe('pro')
  expect((await storage.load(CODEX_PROVIDER))?.refreshToken).toBe('fresh-refresh')
}))

test('a running session follows explicit CLI account switches with earlier and equal expiry', () => inHome(async (home, storage) => {
  await saveTok(storage, accessToken({ accountId: 'a', expiresAt: 50_000 }), 'a-refresh', 50_000)
  const session = mkSession(home, storage, { now: () => 1_000 })
  expect((await session.credential()).accountId).toBe('a')
  for (const accountId of ['b', 'c']) {
    await writeCliAuth(home, { tokens: { access_token: accessToken({ accountId, expiresAt: 30_000 }), refresh_token: `${accountId}-refresh` } })
    expect((await session.credential()).accountId).toBe(accountId)
    expect((await storage.load(CODEX_PROVIDER))?.refreshToken).toBe(`${accountId}-refresh`)
  }
}))

test('an expired selected account fails explicitly instead of falling back to the previous account', () => inHome(async (home, storage) => {
  await saveTok(storage, accessToken({ accountId: 'previous', expiresAt: 50_000 }), 'previous-refresh', 50_000)
  await writeCliAuth(home, { tokens: { access_token: accessToken({ accountId: 'selected', expiresAt: 500 }), refresh_token: 'selected-refresh' } })
  let attempted = ''
  const session = mkSession(home, storage, {
    now: () => 1_000,
    fetchImplementation: (async (_u: unknown, init?: RequestInit) => { attempted = new URLSearchParams(String(init?.body)).get('refresh_token') ?? ''; return Response.json({ error: 'invalid_grant' }, { status: 400 }) }) as never,
  })
  await expect(session.credential()).rejects.toThrow()
  expect(attempted).toBe('selected-refresh')
  expect((await storage.load(CODEX_PROVIDER))?.refreshToken).toBe('previous-refresh')
}))

test('a stale stored session does not displace a working explicit login when the CLI is absent', () => inHome(async (home, storage) => {
  await saveTok(storage, accessToken({ accountId: 'acct-x', expiresAt: 50_000, plan: 'plus' }), 'r', 50_000)
  expect((await mkSession(home, storage, { now: () => 1_000 }).credential()).planType).toBe('plus')
}))

test('a refresh rejected as an invalid grant heals from a valid CLI session', () => inHome(async (home, storage) => {
  await saveTok(storage, accessToken({ expiresAt: 1_000 }), 'rotated-away', 1_000)
  await writeCliAuth(home, { tokens: { access_token: accessToken({ accountId: 'acct-heal', expiresAt: 1_000, plan: 'pro' }), refresh_token: 'cli-refresh' } })
  const session = mkSession(home, storage, {
    fetchImplementation: (async () => new Response('{"error":{"message":"Your refresh token has already been used","type":"invalid_request_error","code":"refresh_token_reused"}}', { status: 401 })) as never,
  })
  expect((await session.credential()).accountId).toBe('acct-heal')
  expect((await storage.load(CODEX_PROVIDER))?.refreshToken).toBe('cli-refresh')
}))

test('a refresh failure with no usable CLI session still surfaces the provider error', () => inHome(async (home, storage) => {
  await saveTok(storage, accessToken({ expiresAt: 1_000 }), 'dead', 1_000)
  const session = mkSession(home, storage, { fetchImplementation: (async () => new Response('{"error":{"code":"refresh_token_reused"}}', { status: 401 })) as never })
  await expect(session.credential()).rejects.toThrow(/refresh failed \(401\)/)
}))

test('concurrent callers share one refresh instead of racing the refresh token', () => inHome(async (home, storage) => {
  await saveTok(storage, accessToken({ expiresAt: 1_000 }), 'r', 1_000)
  let refreshes = 0
  const session = mkSession(home, storage, {
    fetchImplementation: (async () => { refreshes += 1; await Bun.sleep(5); return Response.json({ access_token: accessToken({ expiresAt: 99_000 }), refresh_token: 'r2', expires_in: 3_600 }) }) as never,
  })
  await Promise.all([session.credential(), session.credential(), session.credential()])
  expect(refreshes).toBe(1)
}))

test('codexAuthHeaders routes the request to the signed-in workspace', () => {
  const h = codexAuthHeaders({ accessToken: 'tok', accountId: 'acct-4', planType: 'pro' }, 'sid-1')
  expect(h.Authorization).toBe('Bearer tok')
  expect(h['chatgpt-account-id']).toBe('acct-4')
  expect(h.originator).toBe('codex_cli_rs')
  expect(h.session_id).toBe('sid-1')
})

test('codexAuthHeaders omits the account header when the token carries no workspace', () => {
  expect(codexAuthHeaders({ accessToken: 'tok', accountId: undefined, planType: undefined })).not.toHaveProperty('chatgpt-account-id')
})

test('codexOAuthConfig honors the same endpoint overrides the Codex CLI accepts', () => {
  const cfg = codexOAuthConfig('http://localhost:1455/auth/callback', { CODEX_APP_SERVER_LOGIN_CLIENT_ID: 'app_custom', CODEX_REFRESH_TOKEN_URL_OVERRIDE: 'https://staging.invalid/oauth/token' })
  expect(cfg.clientId).toBe('app_custom')
  expect(cfg.tokenUrl).toBe('https://staging.invalid/oauth/token')
  expect(cfg.scopes).toContain('offline_access')
})

test('the codex provider is selected only by explicit routing, never by model name', () => {
  expect(resolveProvider('codex/gpt-5.3-codex')).toBe('openai-codex')
  expect(resolveProvider('chatgpt/gpt-5.3-codex')).toBe('openai-codex')
  expect(resolveProvider('gpt-5.3-codex', { base_url: 'https://chatgpt.com/backend-api/codex' })).toBe('openai-codex')
  expect(detectProvider('gpt-5.3-codex')).toBe('openai')
})

test('the codex provider exposes no API-key environment variable', () => {
  expect(getApiKey('openai-codex', {}, { OPENAI_API_KEY: 'sk-should-not-be-used' })).toBe('')
})

test('codex requests carry OAuth headers and omit the parameters the backend rejects', () => inHome(async (home, storage) => {
  await saveTok(storage, accessToken({ accountId: 'acct-5', expiresAt: 99_000 }), 'r', 99_000)
  let seenUrl = '', seenHeaders: Record<string, string> = {}, seenBody: Record<string, unknown> = {}
  const client = createLlmClient('codex/gpt-5.3-codex', {}, {
    codexTransport: 'sse', codexSession: mkSession(home, storage, { now: () => 1_000 }),
    fetchImplementation: (async (url: string, init?: RequestInit) => {
      seenUrl = String(url); seenHeaders = init?.headers as Record<string, string>
      const raw = init?.body
      seenBody = JSON.parse(raw instanceof Uint8Array ? new TextDecoder().decode(Bun.zstdDecompressSync(raw)) : String(raw))
      return sseResponse([COMPLETED_SSE])
    }) as never,
  })
  await drain(client, { model: 'codex/gpt-5.3-codex', messages: [{ role: 'user', content: 'hi' }], maxTokens: 100, temperature: 0.5, topP: 0.9 })
  expect(seenUrl).toBe('https://chatgpt.com/backend-api/codex/responses')
  expect(seenHeaders.Authorization).toStartWith('Bearer ')
  expect(seenHeaders['chatgpt-account-id']).toBe('acct-5')
  expect(seenBody.model).toBe('gpt-5.3-codex')
  expect(seenBody.instructions).toBe('You are a helpful assistant.')
  expect(seenBody.store).toBe(false)
  expect(seenBody.stream).toBe(true)
  for (const forbidden of ['max_output_tokens', 'max_tokens', 'temperature', 'top_p']) expect(seenBody).not.toHaveProperty(forbidden)

  await drain(client, { model: 'codex/gpt-5.3-codex', messages: [{ role: 'system', content: 'Preserve the summary facts.' }, { role: 'user', content: 'Summarize.' }] })
  expect(seenBody.instructions).toBe('You are a helpful assistant.')
  expect((seenBody.input as unknown[])[0]).toEqual({ role: 'developer', content: 'Preserve the summary facts.' })
  expect((seenBody.input as unknown[])[1]).toEqual({ role: 'user', content: 'Summarize.' })

  await compactionCompletionPort(client, 'codex/gpt-5.3-codex')({ prompt: 'Summarize this conversation without losing pending work.', maxTokens: 1024, temperature: 0, stream: false })
  expect(seenBody.instructions).toBe('You are a helpful assistant.')
}))

test('the Responses transport caps output with max_output_tokens, not max_tokens', async () => {
  const body = await capturedResponsesBody('gpt-4.1', {}, { model: 'gpt-4.1', messages: [{ role: 'user', content: 'hi' }], maxTokens: 64, thinking: { effort: 'medium' } })
  expect(body.max_output_tokens).toBe(64)
  expect(body).not.toHaveProperty('max_tokens')
  expect(body.reasoning).toEqual({ effort: 'medium' })
})

test('the Codex catalog is discovered live and plan-scoped, not hard-coded', async () => {
  let seenUrl = '', seenHeaders: Record<string, string> = {}
  const catalog = await fetchCodexModelCatalog({ accessToken: 'tok', accountId: 'acct-6', planType: 'pro' }, {
    fetchImplementation: (async (url: string, init?: RequestInit) => {
      seenUrl = String(url); seenHeaders = init?.headers as Record<string, string>
      return Response.json({
        models: [
          { id: 'gpt-5.6-sol', display_name: 'GPT-5.6-Sol', context_window: 272_000, default_reasoning_level: 'low', supported_reasoning_levels: [{ effort: 'low', description: 'Fast responses' }, { effort: 'ultra' }] },
          { slug: 'gpt-5.4', display_name: 'GPT-5.4' }, { display_name: 'nameless entry is skipped' },
        ],
      })
    }) as never,
  })
  expect(new URL(seenUrl).searchParams.get('client_version')).toBe('1.0.0')
  expect(seenHeaders['chatgpt-account-id']).toBe('acct-6')
  expect(catalog).toEqual([
    { id: 'gpt-5.6-sol', displayName: 'GPT-5.6-Sol', contextLimit: 272_000, defaultReasoningLevel: 'low', harnessCoupled: false, reasoningLevels: [{ effort: 'low', description: 'Fast responses' }, { effort: 'ultra', description: undefined }] },
    { id: 'gpt-5.4', displayName: 'GPT-5.4', contextLimit: undefined, defaultReasoningLevel: undefined, harnessCoupled: false, reasoningLevels: [] },
  ])
})

test('a failed Codex catalog request surfaces the status instead of an empty list', async () => {
  await expect(fetchCodexModelCatalog({ accessToken: 'tok', accountId: undefined, planType: undefined }, { fetchImplementation: (async () => new Response('nope', { status: 401 })) as never }))
    .rejects.toThrow(/catalog request failed \(401\)/)
})

test('a model picked from the codex profile routes to the subscription backend', () => {
  const overrides = { provider: 'openai-codex', base_url: 'https://chatgpt.com/backend-api/codex' }
  expect(resolveProvider('gpt-5.5', overrides)).toBe('openai-codex')
  expect(resolveProvider('codex-auto-review', overrides)).toBe('openai-codex')
  expect(resolveProvider('gpt-5.5', {})).toBe('openai')
})

test('the codex profile is built in so the picker lists it before any setup', () => withTempDir(root => {
  const codex = new ProfileStore(join(root, 'profiles.json')).list().find(p => p.name === CODEX_PROFILE_NAME)
  expect(codex?.provider).toBe('openai-codex')
  expect(codex?.base_url).toBe('https://chatgpt.com/backend-api/codex')
  expect(codex?.api_key).toBe('')
}, 'xerxes-profiles-'))

test('a stable prompt_cache_key is derived from the reusable system prefix', async () => {
  const sys = { role: 'system', content: 'You are a careful assistant with a long stable preamble.' }
  const first = await capturedResponsesBody('gpt-4.1', {}, { model: 'gpt-4.1', messages: [sys, { role: 'user', content: 'first question' }] })
  const second = await capturedResponsesBody('gpt-4.1', {}, { model: 'gpt-4.1', messages: [sys, { role: 'user', content: 'a completely different second question' }] })
  expect(first.prompt_cache_key).toBeString()
  expect(second.prompt_cache_key).toBe(first.prompt_cache_key as string)
})

test('a different system prefix or model gets a different cache key', async () => {
  const base = await capturedResponsesBody('gpt-4.1', {}, { model: 'gpt-4.1', messages: [{ role: 'system', content: 'preamble A' }, { role: 'user', content: 'q' }] })
  const otherPrefix = await capturedResponsesBody('gpt-4.1', {}, { model: 'gpt-4.1', messages: [{ role: 'system', content: 'preamble B' }, { role: 'user', content: 'q' }] })
  const otherModel = await capturedResponsesBody('gpt-4.1-mini', {}, { model: 'gpt-4.1-mini', messages: [{ role: 'system', content: 'preamble A' }, { role: 'user', content: 'q' }] })
  expect(otherPrefix.prompt_cache_key).not.toBe(base.prompt_cache_key as string)
  expect(otherModel.prompt_cache_key).not.toBe(base.prompt_cache_key as string)
})

test('systemSegments drive the cache key so volatile tail text cannot bust it', async () => {
  const stable = { name: 'identity', text: 'stable preamble that repeats every turn' }
  const first = await capturedResponsesBody('gpt-4.1', {}, { model: 'gpt-4.1', messages: [{ role: 'user', content: 'q1' }], systemSegments: [stable] })
  const second = await capturedResponsesBody('gpt-4.1', {}, { model: 'gpt-4.1', messages: [{ role: 'user', content: 'a totally different q2' }], systemSegments: [stable] })
  expect(first.prompt_cache_key).toBe(second.prompt_cache_key as string)
})

test('a request with no reusable prefix sends no cache key at all', async () => {
  expect(await capturedResponsesBody('gpt-4.1', {}, { model: 'gpt-4.1', messages: [{ role: 'user', content: 'no system prompt here' }] })).not.toHaveProperty('prompt_cache_key')
})

test('third-party Responses hosts are not sent a field they may reject', async () => {
  expect(await capturedResponsesBody('deepseek/deepseek-chat', {}, { model: 'deepseek/deepseek-chat', messages: [{ role: 'system', content: 'stable preamble' }, { role: 'user', content: 'q' }] })).not.toHaveProperty('prompt_cache_key')
})

test('reasoning levels come from the model, not a fixed four-item menu', () => {
  const sol = providerReasoningLevels([{ effort: 'low', description: 'Fast responses' }, { effort: 'medium' }, { effort: 'high' }, { effort: 'xhigh' }, { effort: 'max' }, { effort: 'ultra' }], 'low')
  expect(selectableEfforts(sol)).toEqual(['off', 'low', 'medium', 'high', 'xhigh', 'max', 'ultra'])
  expect(sol.defaultEffort).toBe('low')
  expect(sol.source).toBe('provider')
})

test('an effort is validated against the model and returned in the provider spelling', () => {
  const set = providerReasoningLevels([{ effort: 'xhigh' }, { effort: 'ultra' }], 'xhigh')
  expect(resolveEffort(set, 'ULTRA')).toBe('ultra')
  expect(resolveEffort(set, '  xhigh ')).toBe('xhigh')
  expect(resolveEffort(set, 'off')).toBe(REASONING_OFF)
  expect(resolveEffort(set, 'high')).toBeUndefined()
  expect(resolveEffort(set, '')).toBeUndefined()
})

test('every model the plan returns is selectable, harness-flagged or not', async () => {
  const respond = (models: unknown) => (async () => Response.json({ models })) as never
  const catalogModels = [
    { id: 'gpt-5.6-sol', tool_mode: 'code_mode_only', multi_agent_version: 'v2', use_responses_lite: true },
    { id: 'codex-auto-review', tool_mode: 'code_mode_only', multi_agent_version: 'v1', use_responses_lite: true },
    { id: 'gpt-5.5', tool_mode: null, multi_agent_version: null, use_responses_lite: false },
    { id: 'gpt-5.4-mini' },
  ]
  const cred = { accessToken: 'tok', accountId: 'a', planType: 'pro' }
  const offered = await fetchCodexModelCatalog(cred, { fetchImplementation: respond(catalogModels) })
  expect(offered.map(m => m.id)).toEqual(['gpt-5.6-sol', 'codex-auto-review', 'gpt-5.5', 'gpt-5.4-mini'])
  expect(offered.filter(m => m.harnessCoupled).map(m => m.id)).toEqual(['gpt-5.6-sol', 'codex-auto-review'])
  expect((await fetchCodexModelCatalog(cred, { fetchImplementation: respond(catalogModels), excludeHarnessModels: true })).map(m => m.id)).toEqual(['gpt-5.5', 'gpt-5.4-mini'])
})

test('catalog discovery requests the version that exposes Astra without a static model entry', async () => {
  const catalog = await fetchCodexModelCatalog({ accessToken: 'tok', accountId: 'account', planType: 'pro' }, {
    fetchImplementation: (async (url: string) => Response.json({
      models: new URL(String(url)).searchParams.get('client_version') === '1.0.0' ? [{ slug: 'gpt-6-astra', supported_reasoning_levels: [{ effort: 'high' }] }] : [],
    })) as never,
  })
  expect(catalog.map(m => m.id)).toEqual(['gpt-6-astra'])
  expect(catalog[0]?.reasoningLevels).toEqual([{ effort: 'high', description: undefined }])
})

test('harness detection keys on capability flags, not on model names', async () => {
  const catalog = await fetchCodexModelCatalog({ accessToken: 'tok', accountId: 'a', planType: 'pro' }, {
    fetchImplementation: (async () => Response.json({ models: [{ id: 'totally-innocuous-name', use_responses_lite: true }, { id: 'another-plain-name', multi_agent_version: 'v3' }, { id: 'ordinary' }] })) as never,
  })
  expect(catalog.filter(m => m.harnessCoupled).map(m => m.id)).toEqual(['totally-innocuous-name', 'another-plain-name'])
})

test("the built-in codex profile names no model; the plan's catalog supplies one when it is chosen", () => {
  expect(new ProfileStore(join(tmpdir(), `xerxes-codex-builtin-${process.pid}-${Date.now()}.json`)).get(CODEX_PROFILE_NAME)?.model).toBe('')
})

test('a provider that reports no reasoning controls offers nothing — no built-in on/off or ladder', () => {
  for (const p of ['zhipu', 'qwen', 'kimi', 'kimi-code', 'minimax', 'openai', 'openrouter', 'anthropic', 'gemini'] as const) expect(selectableEfforts(fallbackReasoningLevels(p))).toEqual([])
})

test('a provider that chooses reasoning by model offers nothing to select', () => {
  const set = fallbackReasoningLevels('deepseek')
  expect(set.shape).toBe('inherent')
  expect(selectableEfforts(set)).toEqual([])
  expect(resolveEffort(set, 'high')).toBe('high')
})

test('switch positions never reach the wire as an effort word', () => {
  for (const v of ['off', 'on', 'ON', undefined]) expect(isGradedEffort(v)).toBe(false)
  for (const v of ['high', 'ultra']) expect(isGradedEffort(v)).toBe(true)
})

test('enabling thinking on a toggle provider sends no reasoning_effort field', async () => {
  let body: Record<string, unknown> = {}
  const client = createLlmClient('glm-5', { provider: 'zhipu' }, {
    apiKey: 'sk-test',
    fetchImplementation: (async (_u: string, init?: RequestInit) => { body = JSON.parse(String(init?.body)); return sseResponse(['data: [DONE]\n\n']) }) as never,
  })
  await drain(client, { model: 'glm-5', messages: [{ role: 'user', content: 'hi' }], thinking: { effort: 'on' } })
  expect(body).not.toHaveProperty('reasoning_effort')
})

test('openai-codex with a custom host uses plain JSON Responses API without leaking Codex OAuth or zstd', async () => {
  let seenUrl = '', seenHeaders: Record<string, string> = {}, seenBody: unknown
  const client = createLlmClient('nemotron-3.5-super-vl-120b-a12b', { provider: 'openai-codex', base_url: 'https://custom-gateway.invalid/v1', api_key: 'sk-custom-key' }, {
    fetchImplementation: (async (url: string, init?: RequestInit) => {
      seenUrl = String(url); seenHeaders = (init?.headers ?? {}) as Record<string, string>; seenBody = init?.body
      return sseResponse(['data: {"type":"response.output_text.delta","delta":"hello"}\n\n', COMPLETED_SSE])
    }) as never,
  })
  expect(await drain(client, { model: 'nemotron-3.5-super-vl-120b-a12b', messages: [{ role: 'system', content: 'Custom system prompt.' }, { role: 'user', content: 'hi' }], maxTokens: 128 })).toBe('hello')
  expect(seenUrl).toBe('https://custom-gateway.invalid/v1/responses')
  expect(seenHeaders.Authorization).toBe('Bearer sk-custom-key')
  expect(seenHeaders['chatgpt-account-id']).toBeUndefined()
  expect(seenHeaders['content-encoding']).toBeUndefined()
  expect(typeof seenBody).toBe('string')
  const parsed = JSON.parse(String(seenBody)) as Record<string, unknown>
  expect(parsed.instructions).toBe('Custom system prompt.')
  expect(parsed.max_output_tokens).toBe(128)
  expect(parsed).not.toHaveProperty('prompt_cache_key')
})

test('openai-codex with a custom host and no API key sends no Authorization header', async () => {
  let seenHeaders: Record<string, string> = {}
  const client = createLlmClient('nemotron-3.5-super-vl-120b-a12b', { provider: 'openai-codex', base_url: 'http://127.0.0.1:11434/v1', api_key: '' }, {
    fetchImplementation: (async (_u: string, init?: RequestInit) => { seenHeaders = (init?.headers ?? {}) as Record<string, string>; return sseResponse([COMPLETED_SSE]) }) as never,
  })
  await drain(client, { model: 'nemotron-3.5-super-vl-120b-a12b', messages: [{ role: 'user', content: 'hi' }] })
  expect(seenHeaders.Authorization).toBeUndefined()
  expect(seenHeaders['chatgpt-account-id']).toBeUndefined()
  expect(seenHeaders['content-encoding']).toBeUndefined()
})

test('Codex SSE skips zstd on non-Codex hosts and retries uncompressed if a Codex host rejects zstd', async () => {
  clearCodexZstdFallback()
  try {
    let nonCodexHeaders: Record<string, string> = {}, nonCodexBody: unknown
    await drain(new ResponsesApiClient({
      providerName: 'openai-codex', apiKey: 'fixture', baseUrl: 'https://proxy.invalid/v1', codexTransport: 'sse',
      fetchImplementation: (async (_u: string, init?: RequestInit) => { nonCodexHeaders = (init?.headers ?? {}) as Record<string, string>; nonCodexBody = init?.body; return sseResponse([COMPLETED_SSE]) }) as never,
    }), { model: 'gpt-5.3-codex', messages: [{ role: 'user', content: 'hi' }] })
    expect(nonCodexHeaders['content-encoding']).toBeUndefined()
    expect(typeof nonCodexBody).toBe('string')

    const seenEncodings: Array<string | undefined> = []
    const codexClient = new ResponsesApiClient({
      providerName: 'openai-codex', apiKey: 'fixture', baseUrl: 'https://chatgpt.com/backend-api/codex', codexTransport: 'sse',
      fetchImplementation: (async (_u: string, init?: RequestInit) => {
        const headers = (init?.headers ?? {}) as Record<string, string>
        seenEncodings.push(headers['content-encoding'])
        if (headers['content-encoding'] === 'zstd') return Response.json({ error: { message: 'request body is not valid JSON', type: 'invalid_request_error', param: null, code: 'invalid_json' } }, { status: 400 })
        expect(typeof init?.body).toBe('string')
        return sseResponse(['data: {"type":"response.output_text.delta","delta":"recovered"}\n\n', COMPLETED_SSE])
      }) as never,
    })
    expect(await drain(codexClient, { model: 'gpt-5.3-codex', messages: [{ role: 'user', content: 'hi' }] })).toBe('recovered')
    expect(seenEncodings).toEqual(['zstd', undefined])
    await drain(codexClient, { model: 'gpt-5.3-codex', messages: [{ role: 'user', content: 'again' }] })
    expect(seenEncodings).toEqual(['zstd', undefined, undefined])
  } finally { clearCodexZstdFallback() }
})
