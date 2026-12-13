// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { readFile } from 'node:fs/promises'
import { join } from 'node:path'

import { describe, expect, test } from 'bun:test'

import {
  COPILOT_DEVICE_CODE_URL, COPILOT_MODELS_API_VERSION, COPILOT_TOKEN_EXCHANGE_URL, COPILOT_TOKEN_URL,
  copilotApiBase, copilotAuthHeaders, copilotRequestHeaders, CopilotSession, fetchCopilotModels,
  type CopilotCredential,
} from '../src/auth/copilotAuth.js'
import { deferred, withTempDir } from './support/tempWorkspace.js'

interface ObsReq { readonly body: string | undefined; readonly headers: Record<string, string>; readonly method: string; readonly url: string }
interface ScriptRes { readonly payload: unknown; readonly retryAfter?: string; readonly status?: number }

function scriptedFetch(script: readonly ScriptRes[], observed: ObsReq[] = []): typeof fetch {
  let call = 0
  return (async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
    observed.push({
      body: typeof init?.body === 'string' ? init.body : undefined,
      headers: (init?.headers ?? {}) as Record<string, string>,
      method: init?.method ?? 'GET',
      url: String(input),
    })
    const next = script[call++]
    if (!next) throw new Error(`unexpected extra fetch call #${call}`)
    const status = next.status ?? 200
    if (status === 429) {
      return new Response(JSON.stringify(next.payload), {
        status,
        headers: { 'Content-Type': 'application/json', ...(next.retryAfter === undefined ? {} : { 'Retry-After': next.retryAfter }) },
      })
    }
    return Response.json(next.payload, { status })
  }) as typeof fetch
}

const session = (opts: Partial<ConstructorParameters<typeof CopilotSession>[0]> = {}) => new CopilotSession(opts)
const INDIVIDUAL_TOKEN = 'tid=abc;exp=1800000000;sku=copilot_for_individuals;proxy-ep=https://api.individual.githubcopilot.com;st=seat'
const ENTERPRISE_TOKEN = 'tid=def;sku=copilot_for_enterprise;proxy-ep=https://copilot-api.contoso.example'
const CRED_FIXTURE: CopilotCredential = { access: 'fixture', refresh: 'fixture', expires: 9_999_999_999 }
const writeCred = (home: string, cred: CopilotCredential) => Bun.write(join(home, 'auth', 'copilot.json'), `${JSON.stringify(cred)}\n`)
const readCred = async (home: string) => JSON.parse(await readFile(join(home, 'auth', 'copilot.json'), 'utf8')) as Record<string, unknown>

describe('copilotApiBase', () => {
  test('derives the base from the proxy-ep claim', () => {
    expect(copilotApiBase(INDIVIDUAL_TOKEN)).toBe('https://api.individual.githubcopilot.com')
    expect(copilotApiBase(ENTERPRISE_TOKEN)).toBe('https://copilot-api.contoso.example')
  })

  test('falls back to the enterprise host spelling from a domain claim', () => {
    expect(copilotApiBase('tid=x;ent=contoso.com')).toBe('https://copilot-api.contoso.com')
  })

  test('falls back to the individual default when no claim names a base', () => {
    expect(copilotApiBase('tid=x;sku=copilot_for_individuals')).toBe('https://api.individual.githubcopilot.com')
  })
})

describe('copilotAuthHeaders', () => {
  test('sends the bearer token plus the pinned static headers', () => {
    expect(copilotAuthHeaders({ access: 'copilot-token', expires: 1, refresh: 'gho_x' })).toEqual({
      Accept: 'application/json',
      Authorization: 'Bearer copilot-token',
      'Copilot-Integration-Id': 'vscode-chat',
      'Editor-Plugin-Version': 'copilot-chat/0.35.0',
      'Editor-Version': 'vscode/1.107.0',
      'User-Agent': 'GitHubCopilotChat/0.35.0',
    })
  })
})

describe('copilotRequestHeaders', () => {
  test('marks user-initiated turns as user and agent turns as agent', () => {
    expect(copilotRequestHeaders({ lastMessageRole: 'user' })['X-Initiator']).toBe('user')
    expect(copilotRequestHeaders({ lastMessageRole: 'assistant' })['X-Initiator']).toBe('agent')
    expect(copilotRequestHeaders()['X-Initiator']).toBe('agent')
  })

  test('always declares the conversation-edits intent and opts into vision only with images', () => {
    const withImages = copilotRequestHeaders({ hasImages: true, lastMessageRole: 'user' })
    expect(withImages['Openai-Intent']).toBe('conversation-edits')
    expect(withImages['Copilot-Vision-Request']).toBe('true')
    const withoutImages = copilotRequestHeaders({ hasImages: false })
    expect(withoutImages).not.toHaveProperty('Copilot-Vision-Request')
    expect(withoutImages['Openai-Intent']).toBe('conversation-edits')
  })
})

describe('CopilotSession', () => {
  test('device flow: start, pending poll, token, and copilot exchange persist a session', () => withTempDir(async home => {
    const observed: ObsReq[] = []
    const exchanges = scriptedFetch([
      { payload: { device_code: 'device-code-1', expires_in: 900, interval: 0, user_code: 'ABCD-1234', verification_uri: 'https://github.com/login/device' } },
      { payload: { error: 'authorization_pending', error_description: 'not yet' } },
      { payload: { access_token: 'gho_user_token', scope: 'read:user', token_type: 'bearer' } },
      { payload: { endpoints: { api: 'https://api.individual.githubcopilot.com' }, expires_at: 1_800_000_000, token: INDIVIDUAL_TOKEN } },
    ], observed)
    const credential = await session({ fetchImplementation: exchanges, sleep: async () => {}, xerxesHome: home }).login((code, uri) => {
      expect(code).toBe('ABCD-1234')
      expect(uri).toBe('https://github.com/login/device')
    })

    expect(credential).toEqual({ access: INDIVIDUAL_TOKEN, expires: 1_800_000_000, refresh: 'gho_user_token' })
    expect(observed.map(r => r.url)).toEqual([COPILOT_DEVICE_CODE_URL, COPILOT_TOKEN_URL, COPILOT_TOKEN_URL, COPILOT_TOKEN_EXCHANGE_URL])
    expect(observed[3]?.headers.Authorization).toBe('Bearer gho_user_token')
    expect(observed[3]?.headers['Editor-Version']).toBe('vscode/1.107.0')
    expect(observed[0]?.body).toContain('client_id=Iv1.b507a08c87ecfe98')
    expect(observed[0]?.body).toContain('scope=read')
    const persisted = await readCred(home)
    expect(persisted.access).toBe(INDIVIDUAL_TOKEN)
    expect(persisted.refresh).toBe('gho_user_token')
  }))

  test('slow_down stretches the poll interval by five seconds', () => withTempDir(async home => {
    const observed: ObsReq[] = []
    const sleeps: number[] = []
    const exchanges = scriptedFetch([
      { payload: { device_code: 'device-code-2', expires_in: 900, interval: 0, user_code: 'SLOW-0001', verification_uri: 'https://github.com/login/device' } },
      { payload: { error: 'slow_down' } },
      { payload: { access_token: 'gho_slow_token' } },
      { payload: { expires_at: 1_800_000_000, token: INDIVIDUAL_TOKEN } },
    ], observed)
    await session({ fetchImplementation: exchanges, sleep: async ms => { sleeps.push(ms) }, xerxesHome: home }).login(() => undefined)
    expect(observed[1]?.body).toContain('device_code=device-code-2')
    expect(observed[2]?.body).toContain('device_code=device-code-2')
    expect(sleeps).toEqual([0, 5_000])
  }))

  test('a credential within the five-minute skew re-exchanges and persists', () => withTempDir(async home => {
    const now = 1_700_000_000
    await writeCred(home, { access: 'stale-access', expires: now + 200, refresh: 'gho_refresh_token' })
    const observed: ObsReq[] = []
    const cred = await session({
      environment: {}, now: () => now, xerxesHome: home,
      fetchImplementation: scriptedFetch([{ payload: { expires_at: now + 1_800, token: INDIVIDUAL_TOKEN } }], observed),
    }).credential()
    expect(cred.access).toBe(INDIVIDUAL_TOKEN)
    expect(cred.refresh).toBe('gho_refresh_token')
    expect(observed).toHaveLength(1)
    expect(observed[0]?.headers.Authorization).toBe('Bearer gho_refresh_token')
  }))

  test('a credential outside the skew is returned without any network call', () => withTempDir(async home => {
    const now = 1_700_000_000
    await writeCred(home, { access: 'fresh-access', expires: now + 400, refresh: 'gho_refresh_token' })
    const cred = await session({ environment: {}, fetchImplementation: scriptedFetch([]), now: () => now, xerxesHome: home }).credential()
    expect(cred.access).toBe('fresh-access')
  }))

  test('adopts an ambient GitHub token when nothing is stored', () => withTempDir(async home => {
    const observed: ObsReq[] = []
    const cred = await session({
      environment: { COPILOT_GITHUB_TOKEN: 'gho_env_token' }, xerxesHome: home,
      fetchImplementation: scriptedFetch([{ payload: { expires_at: 1_800_000_000, token: INDIVIDUAL_TOKEN } }], observed),
    }).credential()
    expect(cred.refresh).toBe('gho_env_token')
    expect(observed[0]?.headers.Authorization).toBe('Bearer gho_env_token')
    expect((await readCred(home)).refresh).toBe('gho_env_token')
  }))

  test('no stored session and no ambient token names the fix instead of fetching', () => withTempDir(async home => {
    await expect(session({
      environment: { GITHUB_TOKEN: '  ', GH_TOKEN: undefined }, fetchImplementation: scriptedFetch([]), xerxesHome: home,
    }).credential()).rejects.toThrow('xerxes auth login copilot')
  }))

  test('refresh re-mints from the stored GitHub token', () => withTempDir(async home => {
    const observed: ObsReq[] = []
    const cred = await session({
      fetchImplementation: scriptedFetch([{ payload: { expires_at: 1_800_000_100, token: ENTERPRISE_TOKEN } }], observed),
      xerxesHome: home,
    }).refresh({ access: 'old', expires: 1, refresh: 'gho_refresh_token' })
    expect(cred.access).toBe(ENTERPRISE_TOKEN)
    expect(cred.expires).toBe(1_800_000_100)
    expect(observed).toHaveLength(1)
  }))
})

describe('fetchCopilotModels', () => {
  const credential: CopilotCredential = { access: INDIVIDUAL_TOKEN, expires: 1_800_000_000, refresh: 'gho_x' }

  test('cancellation during a retry wait releases the caller without another request', async () => {
    const controller = new AbortController()
    let requests = 0
    const entered = deferred()
    const pending = fetchCopilotModels(CRED_FIXTURE, {
      signal: controller.signal,
      fetchImplementation: Object.assign(async () => { requests++; return new Response('{}', { status: 429, headers: { 'retry-after': '30' } }) }, { preconnect: fetch.preconnect }),
      sleep: () => { entered.resolve(); return new Promise<void>(() => {}) },
    })
    await entered.promise
    controller.abort(new Error('stop discovery'))
    await expect(pending).rejects.toThrow('stop discovery')
    expect(requests).toBe(1)
  })

  test('pre-cancelled discovery makes no request', async () => {
    let requests = 0
    await expect(fetchCopilotModels(CRED_FIXTURE, {
      signal: AbortSignal.abort(new Error('cancelled')),
      fetchImplementation: Object.assign(async () => { requests++; return Response.json({ data: [] }) }, { preconnect: fetch.preconnect }),
    })).rejects.toThrow('cancelled')
    expect(requests).toBe(0)
  })

  test('the request cancellation signal remains active while reading the catalog body', async () => {
    const controller = new AbortController()
    const entered = deferred()
    const pending = fetchCopilotModels(CRED_FIXTURE, {
      signal: controller.signal,
      fetchImplementation: (async (_url, init) => new Response(new ReadableStream({
        start(stream) {
          init?.signal?.addEventListener('abort', () => stream.error(init.signal?.reason), { once: true })
          entered.resolve()
        },
      }))) as typeof fetch,
    })
    await entered.promise
    controller.abort(new Error('stop body'))
    await expect(pending).rejects.toThrow('stop body')
  })

  test('keeps only tool-capable, policy-enabled, picker-visible models', async () => {
    const observed: ObsReq[] = []
    const ids = await fetchCopilotModels(credential, {
      fetchImplementation: scriptedFetch([{
        payload: {
          data: [
            { id: 'gpt-4o', model_picker_enabled: true },
            { capabilities: { supports: { tool_calls: false } }, id: 'no-tools' },
            { id: 'policy-disabled', policy: { state: 'disabled' } },
            { id: 'policy-enabled', policy: { state: 'enabled' } },
            { capabilities: { supports: { tool_calls: true } }, id: 'defaults-everything' },
          ],
        },
      }], observed),
    })
    expect(ids).toEqual(['gpt-4o', 'policy-enabled', 'defaults-everything'])
    expect(observed[0]?.url).toBe('https://api.individual.githubcopilot.com/models')
    expect(observed[0]?.headers['X-GitHub-Api-Version']).toBe(COPILOT_MODELS_API_VERSION)
    expect(observed[0]?.headers.Authorization).toBe(`Bearer ${INDIVIDUAL_TOKEN}`)
  })

  test('retries a 429 honouring retry-after seconds', async () => {
    const observed: ObsReq[] = []
    const sleeps: number[] = []
    const ids = await fetchCopilotModels(credential, {
      fetchImplementation: scriptedFetch([
        { payload: { error: 'rate limited' }, retryAfter: '2', status: 429 },
        { payload: { data: [{ id: 'gpt-4o' }] } },
      ], observed),
      sleep: async ms => { sleeps.push(ms) },
    })
    expect(ids).toEqual(['gpt-4o'])
    expect(observed).toHaveLength(2)
    expect(sleeps).toEqual([2_000])
  })

  test('surfaces a persistent failure after the bounded retries', async () => {
    const models = scriptedFetch(Array.from({ length: 3 }, () => ({ payload: { error: 'rate limited' }, retryAfter: '0', status: 429 })))
    await expect(fetchCopilotModels(credential, { fetchImplementation: models })).rejects.toThrow('Copilot model list request failed (429)')
  })
})
