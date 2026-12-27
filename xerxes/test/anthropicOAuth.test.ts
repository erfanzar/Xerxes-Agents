// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { readFile } from 'node:fs/promises'
import { join } from 'node:path'

import {
  ANTHROPIC_OAUTH_CLIENT_ID, ANTHROPIC_OAUTH_IDENTITY_PROMPT, ANTHROPIC_REDIRECT_URI, ANTHROPIC_TOKEN_URL,
  AnthropicOAuthSession, anthropicOAuthHeaders, isAnthropicOAuthToken, parseAnthropicAuthorizationInput,
  toClaudeCodeToolName,
} from '../src/auth/anthropicOAuth.js'
import { AnthropicMessagesClient } from '../src/llms/anthropic.js'
import { createLlmClient } from '../src/llms/client.js'
import type { ToolDefinition } from '../src/types/toolCalls.js'
import { withTempDir } from './support/tempWorkspace.js'

const NOW = 1_700_000_000
const TOOL: ToolDefinition = { type: 'function', function: { name: 'read', description: 'Read a file.', parameters: { type: 'object', properties: {} } } }
const inHome = (run: (home: string) => Promise<void>) => withTempDir(run, 'xerxes-anthropic-oauth-')
const credPath = (home: string) => join(home, 'auth', 'anthropic-oauth.json')
const storeCred = (home: string, cred: Record<string, unknown>) => Bun.write(credPath(home), `${JSON.stringify(cred)}\n`)
const readCred = async (home: string) => JSON.parse(await readFile(credPath(home), 'utf8')) as Record<string, unknown>
const okMsg = () => new Response(JSON.stringify({ content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } }))
const tokRes = (access_token: string, refresh_token: string, expires_in = 3_600) => new Response(JSON.stringify({ access_token, refresh_token, expires_in }))

test('only sk-ant-oat tokens take the OAuth surface', () => {
  expect(isAnthropicOAuthToken('sk-ant-oat01-abc')).toBe(true)
  expect(isAnthropicOAuthToken('sk-ant-api03-abc')).toBe(false)
})

test('OAuth headers carry the Claude Code identity; bearer-only tokens stay plain', () => {
  expect(anthropicOAuthHeaders('sk-ant-oat01-x', true)).toEqual({
    Authorization: 'Bearer sk-ant-oat01-x',
    'anthropic-beta': 'claude-code-20250219,oauth-2025-04-20',
    'User-Agent': 'claude-cli/2.1.75',
    'x-app': 'cli',
  })
  expect(anthropicOAuthHeaders('ghp_other', false)).toEqual({ Authorization: 'Bearer ghp_other' })
})

test('tool names normalize to Claude Code canonical casing, unknown names pass through', () => {
  expect(toClaudeCodeToolName('read')).toBe('Read')
  expect(toClaudeCodeToolName('BASH')).toBe('Bash')
  expect(toClaudeCodeToolName('todoWrite')).toBe('TodoWrite')
  expect(toClaudeCodeToolName('my_custom_tool')).toBe('my_custom_tool')
})

test('authorization input parses URLs, code#state pairs, query strings, and bare codes', () => {
  expect(parseAnthropicAuthorizationInput('https://console.anthropic.com/oauth/authorize/callback?code=abc&state=xyz')).toEqual({ code: 'abc', state: 'xyz' })
  expect(parseAnthropicAuthorizationInput('abc#xyz')).toEqual({ code: 'abc', state: 'xyz' })
  expect(parseAnthropicAuthorizationInput('code=abc&state=xyz')).toEqual({ code: 'abc', state: 'xyz' })
  expect(parseAnthropicAuthorizationInput('  bare-code  ')).toEqual({ code: 'bare-code' })
  expect(parseAnthropicAuthorizationInput('')).toEqual({})
})

test('Anthropic publishes the copyable URL even when its callback port is occupied', () => inHome(async home => {
  const blocker = Bun.serve({ hostname: '127.0.0.1', port: 0, fetch: () => new Response('occupied') })
  try {
    const callbackPort = blocker.port
    if (callbackPort === undefined) throw new Error('Test callback port was not assigned')
    const urls: string[] = []
    let opened = 0
    const session = new AnthropicOAuthSession({ xerxesHome: home, environment: {} })
    await expect(session.login({ callbackPort, onAuthorizationUrl: u => { urls.push(u) }, openUrl: () => { opened += 1 } })).rejects.toThrow()
    expect(urls).toHaveLength(1)
    expect(urls[0]).toContain('https://')
    expect(opened).toBe(0)
  } finally { blocker.stop(true) }
}))

test('code exchange posts the exact pi-ai wire shape and derives the expiry', () => inHome(async home => {
  const requests: { url: string; init?: RequestInit }[] = []
  const session = new AnthropicOAuthSession({
    xerxesHome: home, environment: {}, now: () => NOW,
    fetchImplementation: async (url, init) => {
      requests.push({ url: String(url), ...(init === undefined ? {} : { init }) })
      return tokRes('sk-ant-oat01-access', 'refresh-1', 36_000)
    },
  })
  const cred = await session.login({ openUrl: () => {}, callbackPort: 0, timeoutMs: 2_000, manualInput: async () => 'auth-code' })
  expect(requests[0]?.url).toBe(ANTHROPIC_TOKEN_URL)
  expect(JSON.parse(String(requests[0]?.init?.body))).toMatchObject({
    grant_type: 'authorization_code', client_id: ANTHROPIC_OAUTH_CLIENT_ID, code: 'auth-code', redirect_uri: ANTHROPIC_REDIRECT_URI,
  })
  expect(cred.access).toBe('sk-ant-oat01-access')
  expect(cred.refresh).toBe('refresh-1')
  expect(Math.abs(cred.expires - (Math.floor(Date.now() / 1_000) + 36_000))).toBeLessThan(5)
}))

/** A port nothing uses, for a sign-in whose page a "browser" (fetch) then opens. */
const freePort = (): number => { const s = Bun.serve({ port: 0, hostname: '127.0.0.1', fetch: () => new Response() }), port = s.port!; void s.stop(true); return port }
const browserLogin = (home: string, callbackPort: number, query: (state: string) => string) => {
  const session = new AnthropicOAuthSession({ xerxesHome: home, environment: {}, now: () => NOW,
    fetchImplementation: async () => Response.json({ access_token: 'sk-ant-oat01-access', refresh_token: 'refresh-1', expires_in: 3_600, account: { email_address: 'ana@example.test' } }) })
  const opened = Promise.withResolvers<Response>(), stop = new AbortController()
  const login = session.login({ callbackPort, timeoutMs: 5_000, signal: stop.signal, openUrl: url => {
    opened.resolve(fetch(`http://127.0.0.1:${callbackPort}/callback?${query(new URL(url).searchParams.get('state')!)}`))
  } })
  return { login, page: () => opened.promise, stop: () => stop.abort() }
}

test('the browser gets its "Signed in" page, and the port is free for another sign-in at once', () => inHome(async home => {
  const port = freePort()
  for (let i = 0; i < 5; i++) {
    const run = browserLogin(home, port, state => `code=c${i}&state=${state}`), cred = await run.login, page = await run.page()
    expect(page.status).toBe(200)
    expect(await page.text()).toContain('Signed in to Xerxes')
    // Kept, so the app can say which account it is.
    expect(cred.email).toBe('ana@example.test')
  }
  expect((await readCred(home)).email).toBe('ana@example.test')
}))

test('declining in the browser ends the sign-in at once; a stranger\'s request does not', () => inHome(async home => {
  const declined = browserLogin(home, freePort(), state => `error=access_denied&state=${state}`)
  await expect(declined.login).rejects.toThrow('not completed: access_denied')
  expect(await (await declined.page()).text()).toContain('You are not signed in')
  const port = freePort(), stranger = browserLogin(home, port, () => 'error=access_denied&state=guess')
  let ended = false; void stranger.login.catch(() => undefined).finally(() => { ended = true })
  expect((await stranger.page()).status).toBe(400)
  await Bun.sleep(20)
  expect(ended).toBe(false)
  expect((await fetch(`http://127.0.0.1:${port}/callback?code=x&state=guess`)).status).toBe(400)
  stranger.stop(); await expect(stranger.login).rejects.toThrow('cancelled')
}))

test('refresh posts only the refresh fields and persists the rotated credential', () => inHome(async home => {
  const session = new AnthropicOAuthSession({
    xerxesHome: home, now: () => NOW,
    fetchImplementation: async (url, init) => {
      expect(String(url)).toBe(ANTHROPIC_TOKEN_URL)
      expect(JSON.parse(String(init?.body))).toEqual({ grant_type: 'refresh_token', client_id: ANTHROPIC_OAUTH_CLIENT_ID, refresh_token: 'refresh-1' })
      return tokRes('sk-ant-oat01-next', 'refresh-2')
    },
  })
  const refreshed = await session.refresh({ access: 'sk-ant-oat01-old', refresh: 'refresh-1', expires: NOW - 10 })
  expect(refreshed.access).toBe('sk-ant-oat01-next')
  expect(refreshed.refresh).toBe('refresh-2')
  expect((await readCred(home))['access']).toBe('sk-ant-oat01-next')
}))

test('credential resolution: stored wins, expired refreshes, missing falls to ambient env token', () => inHome(async home => {
  await expect(new AnthropicOAuthSession({ xerxesHome: home, environment: {}, now: () => NOW }).credential()).rejects.toThrow(/No Anthropic subscription session/)
  const ambient = await new AnthropicOAuthSession({ xerxesHome: home, environment: { ANTHROPIC_AUTH_TOKEN: 'sk-ant-oat01-env' }, now: () => NOW }).credential()
  expect(ambient).toMatchObject({ access: 'sk-ant-oat01-env', refresh: '' })
  await expect(readFile(credPath(home), 'utf8')).rejects.toThrow()
}))

test('an expired stored credential refreshes on resolve', () => inHome(async home => {
  await storeCred(home, { access: 'sk-ant-oat01-expired', refresh: 'refresh-1', expires: NOW - 1_000 })
  const session = new AnthropicOAuthSession({
    xerxesHome: home, environment: {}, now: () => NOW,
    fetchImplementation: async (url, init) => {
      expect(String(url)).toBe(ANTHROPIC_TOKEN_URL)
      expect(JSON.parse(String(init?.body))).toMatchObject({ refresh_token: 'refresh-1' })
      return tokRes('sk-ant-oat01-refreshed', 'refresh-2')
    },
  })
  expect((await session.credential()).access).toBe('sk-ant-oat01-refreshed')
  expect((await readCred(home))['access']).toBe('sk-ant-oat01-refreshed')
}))

test('login exchanges a manual pasted code when the browser never returns', () => inHome(async home => {
  const session = new AnthropicOAuthSession({
    xerxesHome: home, environment: {}, now: () => NOW,
    fetchImplementation: async (url, init) => {
      const body = JSON.parse(String(init?.body)) as Record<string, string>
      expect(body.grant_type).toBe('authorization_code')
      expect(body.code).toBe('pasted-code')
      expect(body.redirect_uri).toBe(ANTHROPIC_REDIRECT_URI)
      expect(String(url)).toBe(ANTHROPIC_TOKEN_URL)
      return tokRes('sk-ant-oat01-manual', 'refresh-manual')
    },
  })
  const cred = await session.login({ openUrl: () => {}, callbackPort: 0, timeoutMs: 2_000, manualInput: async () => 'pasted-code' })
  expect(cred.access).toBe('sk-ant-oat01-manual')
  expect((await session.stored())?.access).toBe('sk-ant-oat01-manual')
  expect(await session.logout()).toBe(true)
}))

test('the anthropic transport switches to the OAuth surface for sk-ant-oat tokens', async () => {
  const requests: { init?: RequestInit }[] = []
  const client = new AnthropicMessagesClient({
    apiKey: 'sk-ant-api03-plain', baseUrl: 'https://example.invalid', resolveOAuthToken: async () => 'sk-ant-oat01-session',
    fetchImplementation: async (_i, init) => { requests.push(init === undefined ? {} : { init }); return okMsg() },
  })
  await client.complete({ model: 'anthropic/claude-sonnet-4-6', messages: [{ role: 'user', content: 'hi' }], tools: [TOOL] })

  const headers = requests[0]?.init?.headers as Record<string, string>
  expect(headers.Authorization).toBe('Bearer sk-ant-oat01-session')
  expect(headers['anthropic-beta']).toBe('claude-code-20250219,oauth-2025-04-20')
  expect(headers['User-Agent']).toBe('claude-cli/2.1.75')
  expect(headers['x-app']).toBe('cli')
  expect(headers['x-api-key']).toBeUndefined()
  const payload = JSON.parse(String(requests[0]?.init?.body)) as Record<string, unknown>
  expect((payload.system as { type: string; text: string }[])[0]?.text).toBe(ANTHROPIC_OAUTH_IDENTITY_PROMPT)
  expect((payload.tools as { name: string }[])[0]?.name).toBe('Read')
})

test('without an OAuth token the transport keeps the API-key request untouched', async () => {
  const requests: { init?: RequestInit }[] = []
  const client = new AnthropicMessagesClient({
    apiKey: 'sk-ant-api03-plain', baseUrl: 'https://example.invalid', resolveOAuthToken: async () => undefined,
    fetchImplementation: async (_i, init) => { requests.push(init === undefined ? {} : { init }); return okMsg() },
  })
  await client.complete({ model: 'anthropic/claude-sonnet-4-6', messages: [{ role: 'user', content: 'hi' }] })
  const headers = requests[0]?.init?.headers as Record<string, string>
  expect(headers['x-api-key']).toBe('sk-ant-api03-plain')
  expect(headers.Authorization).toBeUndefined()
  expect(headers['anthropic-beta']).toBeUndefined()
  expect((JSON.parse(String(requests[0]?.init?.body)) as Record<string, unknown>).system).toBeUndefined()
})

test('the stored subscription token only authenticates Anthropic itself, never a profile key or another host', () => inHome(async home => {
  await storeCred(home, { access: 'sk-ant-oat01-SUBSCRIPTION', refresh: 'refresh-1', expires: NOW + 3_600 })
  const session = new AnthropicOAuthSession({ xerxesHome: home, environment: {}, now: () => NOW })
  const sent = async (model: string, overrides: Record<string, unknown>) => {
    const reqs: { url: string; init?: RequestInit }[] = []
    const client = createLlmClient(model, overrides, {
      anthropicOAuthSession: session,
      fetchImplementation: async (input, init) => { reqs.push({ url: String(input), ...(init === undefined ? {} : { init }) }); return okMsg() },
    })
    await client.complete!({ model, messages: [{ role: 'user', content: 'hi' }] })
    return { url: reqs[0]?.url ?? '', headers: reqs[0]?.init?.headers as Record<string, string>, body: String(reqs[0]?.init?.body) }
  }

  const minimax = await sent('MiniMax-M2', { provider: 'minimax-cn', api_key: 'minimax-key', base_url: 'https://api.minimaxi.com/anthropic' })
  expect(minimax.url).toStartWith('https://api.minimaxi.com/anthropic/')
  expect(minimax.headers['x-api-key']).toBe('minimax-key')
  expect(minimax.headers.Authorization).toBeUndefined()
  expect(minimax.body).not.toContain('Claude Code')
  expect(JSON.stringify(minimax.headers)).not.toContain('SUBSCRIPTION')

  const keyed = await sent('claude-sonnet-4-6', { provider: 'anthropic', api_key: 'sk-ant-api03-profile' })
  expect(keyed.headers['x-api-key']).toBe('sk-ant-api03-profile')
  expect(keyed.headers.Authorization).toBeUndefined()

  const proxied = await sent('claude-sonnet-4-6', { provider: 'anthropic', api_key: '', base_url: 'https://proxy.example.test' }).catch((e: unknown) => e)
  expect(proxied instanceof Error ? proxied.message : JSON.stringify(proxied)).not.toContain('SUBSCRIPTION')
}))

test('a signed-in Anthropic profile with no key of its own still uses the subscription', () => inHome(async home => {
  await storeCred(home, { access: 'sk-ant-oat01-SUBSCRIPTION', refresh: 'refresh-1', expires: NOW + 3_600 })
  const requests: { init?: RequestInit }[] = []
  const client = createLlmClient('claude-sonnet-4-6', { provider: 'anthropic', api_key: '' }, {
    anthropicOAuthSession: new AnthropicOAuthSession({ xerxesHome: home, environment: {}, now: () => NOW }),
    fetchImplementation: async (_i, init) => { requests.push(init === undefined ? {} : { init }); return okMsg() },
  })
  await client.complete!({ model: 'claude-sonnet-4-6', messages: [{ role: 'user', content: 'hi' }] })
  expect((requests[0]?.init?.headers as Record<string, string>).Authorization).toBe('Bearer sk-ant-oat01-SUBSCRIPTION')
}))

test('separate sessions on one credential file share a single refresh of the rotating token', () => inHome(async home => {
  await storeCred(home, { access: 'sk-ant-oat01-expired', refresh: 'refresh-1', expires: NOW - 1_000 })
  const refreshTokensPosted: string[] = []
  const fetchImplementation = async (_url: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
    const body = JSON.parse(String(init?.body)) as Record<string, string>
    refreshTokensPosted.push(body.refresh_token ?? '')
    await Bun.sleep(10)
    if (refreshTokensPosted.filter(t => t === 'refresh-1').length > 1) return new Response(JSON.stringify({ error: 'invalid_grant' }), { status: 400 })
    return tokRes('sk-ant-oat01-fresh', 'refresh-2')
  }
  const sessions = Array.from({ length: 3 }, () => new AnthropicOAuthSession({ xerxesHome: home, environment: {}, now: () => NOW, fetchImplementation }))
  const creds = await Promise.all(sessions.map(s => s.credential()))
  expect(refreshTokensPosted).toEqual(['refresh-1'])
  expect(creds.map(c => c.access)).toEqual(Array(3).fill('sk-ant-oat01-fresh'))
}))
