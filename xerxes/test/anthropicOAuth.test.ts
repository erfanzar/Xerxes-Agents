// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { readFile } from 'node:fs/promises'
import { join } from 'node:path'

import {
  ANTHROPIC_OAUTH_CLIENT_ID, ANTHROPIC_OAUTH_IDENTITY_PROMPT, ANTHROPIC_REDIRECT_URI, ANTHROPIC_TOKEN_URL,
  AnthropicOAuthSession, anthropicOAuthHeaders, exchangeAnthropicAuthorizationCode, isAnthropicOAuthToken, parseAnthropicAuthorizationInput,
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

test('the daemon can synchronously load a cold provider client without starting browser sign-in', () => {
  // The suite already imported the providers. Only a fresh process exercises the daemon's first require().
  const probe = Bun.spawnSync([process.execPath, '-e', `
    const client = require('./src/llms/client.ts')
    console.log(typeof client.createLlmClient, typeof client.completeLlm)
  `], { cwd: join(import.meta.dir, '..'), timeout: 4_000, killSignal: 'SIGKILL' })
  expect(probe.exitCode).toBe(0)
  expect(probe.stdout.toString().trim()).toBe('function function')
})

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

function reserveCallbackPort(): number {
  const reservation = Bun.serve({ hostname: '127.0.0.1', port: 0, fetch: () => new Response('reserved') })
  const callbackPort = reservation.port
  reservation.stop(true)
  if (!callbackPort) throw new Error('Missing callback port')
  return callbackPort
}

test('Anthropic ignores unverified denial callbacks until one unambiguous denial arrives', () => inHome(async home => {
  const callbackPort = reserveCallbackPort()
  const session = new AnthropicOAuthSession({ xerxesHome: home, environment: {}, fetchImplementation: async () => { throw new Error('Unexpected exchange') } })
  const ready = Promise.withResolvers<string>()
  const login = session.login({ callbackPort, timeoutMs: 2_000,
    openUrl: value => ready.resolve(new URL(value).searchParams.get('state') ?? ''),
  }).catch((error: unknown) => String(error))
  const state = await ready.promise
  const send = async (query: string) => {
    const response = await fetch(`http://127.0.0.1:${callbackPort}/callback?error=access_denied&error_description=private-detail&${query}`)
    expect(response.status).toBe(400)
    const html = await response.text()
    expect(html).not.toContain('private-detail')
    return html
  }
  for (const query of ['', 'state=wrong', `state=${state}&state=wrong`, `state=${state}&error=other`, `state=${state}&code=abc`]) {
    expect(await send(query)).toContain('Invalid or expired request')
  }
  const duplicate = await fetch(`http://127.0.0.1:${callbackPort}/callback?state=${state}&code=a&code=b`)
  expect(duplicate.status).toBe(400)
  expect(await duplicate.text()).toContain('Invalid or expired request')
  expect(await send(`state=${state}`)).toContain('Anthropic access wasn’t granted')
  expect(await login).toBe('Error: Anthropic sign-in failed: access denied')
}))

test('Anthropic callback hides provider errors and stays available for a valid return', () => inHome(async home => {
  const callbackPort = reserveCallbackPort()
  const session = new AnthropicOAuthSession({ xerxesHome: home, environment: {}, fetchImplementation: async () => tokRes('test-access', 'test-refresh') })
  let pages: Promise<string[]> | undefined
  await session.login({ callbackPort, timeoutMs: 2_000, openUrl: value => {
    const state = new URL(value).searchParams.get('state')
    const send = async (query: string) => (await fetch(`http://127.0.0.1:${callbackPort}/callback?state=${state}&${query}`)).text()
    pages = send('error=private-code').then(async failed => [failed, await send('code=local-test-code')])
  } })
  const [failed, received] = await pages ?? []
  expect(failed).not.toMatch(/private-code|denied/i)
  expect(received).toContain('Return to Xerxes')
  expect(received).toContain('Anthropic')
  expect(received).not.toMatch(/signed in|authentication completed/i)
}))

test.each([200, 400])('Anthropic sign-in errors omit partial credentials and response details (HTTP %d)', async status => {
  const exchange = exchangeAnthropicAuthorizationCode('code', 'state', 'verifier', undefined, {
    fetchImplementation: async () => Response.json({ access_token: 'private-access', refresh_token: 'private-refresh', error_description: 'private-detail' }, { status }),
  })
  await expect(exchange).rejects.toThrow(status === 200 ? /missing fields/ : /HTTP 400/)
  await expect(exchange).rejects.not.toThrow(/private-/)
})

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
