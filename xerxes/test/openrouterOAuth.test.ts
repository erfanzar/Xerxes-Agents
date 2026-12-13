// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { readFile } from 'node:fs/promises'
import { join } from 'node:path'

import { OpenRouterOAuthSession, exchangeOpenRouterAuthorizationCode, parseOpenRouterAuthorizationInput } from '../src/auth/openrouterOAuth.js'
import { createLlmClient } from '../src/llms/client.js'
import { withTempDir } from './support/tempWorkspace.js'

const NOW = 1_700_000_000
const okChat = () => Response.json({ choices: [{ message: { content: 'ok' }, finish_reason: 'stop' }] })

test('authorization input parses URLs, query strings, and bare codes', () => {
  expect(parseOpenRouterAuthorizationInput('https://example.com/cb?code=abc&state=x')).toBe('abc')
  expect(parseOpenRouterAuthorizationInput('code=abc')).toBe('abc')
  expect(parseOpenRouterAuthorizationInput(' bare ')).toBe('bare')
  expect(parseOpenRouterAuthorizationInput('')).toBeUndefined()
})

test('key exchange posts the pi-ai shape and stores a never-expiring credential', async () => {
  const requests: { url: string; init?: RequestInit }[] = []
  const cred = await exchangeOpenRouterAuthorizationCode('the-code', 'the-verifier', undefined, {
    fetchImplementation: async (url, init) => { requests.push({ url: String(url), ...(init === undefined ? {} : { init }) }); return Response.json({ key: 'sk-or-v1-permanent' }) },
  })
  expect(requests[0]?.url).toBe('https://openrouter.ai/api/v1/auth/keys')
  expect(JSON.parse(String(requests[0]?.init?.body))).toEqual({ code: 'the-code', code_verifier: 'the-verifier', code_challenge_method: 'S256' })
  expect(cred).toEqual({ access: 'sk-or-v1-permanent', refresh: '', expires: Number.MAX_SAFE_INTEGER })
})

test('exchange failures surface the provider error detail', async () => {
  await expect(exchangeOpenRouterAuthorizationCode('bad', 'verifier', undefined, {
    fetchImplementation: async () => Response.json({ error: { message: 'invalid code' } }, { status: 400 }),
  } as never)).rejects.toThrow(/invalid code/)
})

test('login exchanges a manually pasted code and persists the key', () => withTempDir(async home => {
  const session = new OpenRouterOAuthSession({ xerxesHome: home, now: () => NOW })
  const cred = await session.login({ openUrl: () => {}, timeoutMs: 2_000, manualInput: async () => 'pasted-code', fetchImplementation: async () => Response.json({ key: 'exchanged-key' }) })
  expect(cred.access).toBe('exchanged-key')
  expect((JSON.parse(await readFile(join(home, 'auth', 'openrouter-oauth.json'), 'utf8')) as Record<string, unknown>)['access']).toBe('exchanged-key')
  expect(await session.logout()).toBe(true)
}))

test('credential resolution: stored key wins, missing session is a usage error', () => withTempDir(async home => {
  const session = new OpenRouterOAuthSession({ xerxesHome: home, now: () => NOW })
  await expect(session.credential()).rejects.toThrow(/No OpenRouter OAuth session/)
  await session.login({ openUrl: () => {}, timeoutMs: 2_000, manualInput: async () => 'code-2', fetchImplementation: async () => Response.json({ key: 'exchanged-key' }) })
  const cred = await session.credential()
  expect(cred.access).toBe('exchanged-key')
  await expect(session.refresh(cred)).resolves.toBe(cred)
}))

test('the openrouter factory injects the session bearer over the API-key path', async () => {
  const requests: { init?: RequestInit }[] = []
  const client = createLlmClient('openrouter/openai/gpt-5', {}, {
    openrouterOAuthSession: { credential: async () => ({ access: 'or-session-key', refresh: '', expires: Number.MAX_SAFE_INTEGER }) } as never,
    fetchImplementation: async (_i, init) => { requests.push(init === undefined ? {} : { init }); return okChat() },
  })
  expect(client.complete).toBeTypeOf('function')
  await client.complete!({ model: 'openrouter/openai/gpt-5', messages: [{ role: 'user', content: 'hi' }] })
  expect((requests[0]?.init?.headers as Record<string, string>).Authorization).toBe('Bearer or-session-key')
})

test("a profile's own key or host keeps the stored OpenRouter session out of the request", async () => {
  const session = { credential: async () => ({ access: 'or-session-key', refresh: '', expires: Number.MAX_SAFE_INTEGER }) }
  const sent = async (overrides: Record<string, unknown>) => {
    const reqs: { url: string; init?: RequestInit }[] = []
    const client = createLlmClient('openrouter/openai/gpt-5', overrides, {
      openrouterOAuthSession: session as never,
      fetchImplementation: async (input, init) => { reqs.push({ url: String(input), ...(init === undefined ? {} : { init }) }); return okChat() },
    })
    await client.complete!({ model: 'openrouter/openai/gpt-5', messages: [{ role: 'user', content: 'hi' }] })
    return { url: reqs[0]?.url ?? '', headers: reqs[0]?.init?.headers as Record<string, string> }
  }
  expect((await sent({ provider: 'openrouter', api_key: 'profile-key' })).headers.Authorization).toBe('Bearer profile-key')
  const proxied = await sent({ provider: 'openrouter', base_url: 'https://proxy.example.test/v1' })
  expect(proxied.url).toStartWith('https://proxy.example.test/')
  expect(proxied.headers.Authorization).not.toBe('Bearer or-session-key')
})
