// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'

import { OPENROUTER_IMAGES_API, buildParams, generateImagesViaOpenRouter, openrouterImagesApiProvider, parseUsage, sanitizeSurrogates } from '../src/images/openrouterImages.js'
import { generateImages, getImagesApiProvider, registerImagesApiProvider } from '../src/images/registry.js'
import { imagesError, type ImagesModel } from '../src/images/types.js'

const MODEL: ImagesModel = {
  api: OPENROUTER_IMAGES_API, baseUrl: 'https://openrouter.example/api/v1',
  cost: { cacheRead: 0.01, cacheWrite: 0.02, input: 1, output: 2 },
  id: 'google/gemini-3-pro-image', input: ['text', 'image'], name: 'Gemini image', output: ['image', 'text'], provider: 'openrouter',
}
const PNG_BASE64 = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]).toString('base64')
const chatRes = (body: Record<string, unknown>, status = 200, headers?: Record<string, string>) =>
  new Response(JSON.stringify(body), { status, ...(headers === undefined ? {} : { headers }) })

function stubFetch(responses: Response[], calls?: Array<{ url?: string; init?: RequestInit }>): (u: RequestInfo | URL, i?: RequestInit) => Promise<Response> {
  let idx = 0
  return async (url, init) => {
    calls?.push({ ...(init === undefined ? {} : { init }), url: String(url) })
    const res = responses[Math.min(idx++, responses.length - 1)]
    if (!res) throw new Error('no stubbed response left')
    return res
  }
}

describe('image api registry', () => {
  test('registers, resolves, and guards the api field', async () => {
    expect(getImagesApiProvider('nothing-here')).toBeUndefined()
    registerImagesApiProvider(openrouterImagesApiProvider())
    const provider = getImagesApiProvider(OPENROUTER_IMAGES_API)
    expect(provider?.api).toBe(OPENROUTER_IMAGES_API)
    await expect(provider?.generateImages({ ...MODEL, api: 'other-api' }, { input: [] })).rejects.toThrow(/mismatched api/)
  })

  test('dispatch throws a typed error when no provider is registered', async () => {
    await expect(generateImages({ ...MODEL, api: 'never-registered' }, { input: [] })).rejects.toThrow(/no image API provider registered/)
  })
})

describe('openrouter-images request building', () => {
  test('builds chat-completions params with modalities from the model surface', () => {
    expect(buildParams(MODEL, { input: [{ type: 'text', text: 'a cat' }] })).toEqual({
      model: 'google/gemini-3-pro-image', messages: [{ role: 'user', content: [{ type: 'text', text: 'a cat' }] }], stream: false, modalities: ['image', 'text'],
    })
    expect(buildParams({ ...MODEL, output: ['image'] }, { input: [{ type: 'text', text: 'a cat' }] }).modalities).toEqual(['image'])
    expect(buildParams(MODEL, { input: [{ type: 'text', text: 'redo' }, { type: 'image', data: PNG_BASE64, mimeType: 'image/png' }] }).messages).toEqual([
      { role: 'user', content: [{ type: 'text', text: 'redo' }, { type: 'image_url', image_url: { url: `data:image/png;base64,${PNG_BASE64}` } }] },
    ])
  })

  test('removes unpaired surrogates but keeps real emoji', () => {
    expect(sanitizeSurrogates('Hello 🙈 World')).toBe('Hello 🙈 World')
    expect(sanitizeSurrogates(`broken ${String.fromCharCode(0xd83d)} end`)).toBe('broken  end')
  })
})

describe('openrouter-images response parsing', () => {
  test('collects text and data-URL images and skips remote URLs', async () => {
    const calls: Array<{ url?: string; init?: RequestInit }> = []
    const res = await generateImagesViaOpenRouter(MODEL, { input: [{ type: 'text', text: 'a cat' }] }, {
      apiKey: 'sk-test',
      fetch: stubFetch([chatRes({
        id: 'resp-1',
        choices: [{ message: { role: 'assistant', content: 'Here you go', images: [{ image_url: { url: `data:image/png;base64,${PNG_BASE64}` } }, { image_url: 'https://cdn.example/skipped.png' }, { image_url: { url: 'not-a-data-url' } }] } }],
        usage: { prompt_tokens: 10, completion_tokens: 4, prompt_tokens_details: { cached_tokens: 6, cache_write_tokens: 2 } },
      })], calls),
    })
    expect(res).toMatchObject({ stopReason: 'stop', responseId: 'resp-1', output: [{ type: 'text', text: 'Here you go' }, { type: 'image', data: PNG_BASE64, mimeType: 'image/png' }] })
    expect(calls[0]?.url).toBe('https://openrouter.example/api/v1/chat/completions')
    expect((calls[0]?.init?.headers as Record<string, string>).Authorization).toBe('Bearer sk-test')
    expect(res.usage).toEqual({
      input: 4, output: 4, cacheRead: 4, cacheWrite: 2, totalTokens: 14,
      cost: { input: 4 / 1e6, output: 8 / 1e6, cacheRead: 4 / 1e8, cacheWrite: 4 / 1e8, total: 4 / 1e6 + 8 / 1e6 + 4 / 1e8 + 4 / 1e8 },
    })
  })

  test('parses usage without cache details and keeps the negative dynamic-cost sentinel', () => {
    expect(parseUsage({ prompt_tokens: 3, completion_tokens: 2 }, { ...MODEL, cost: { cacheRead: 0, cacheWrite: 0, input: -1e6, output: -1e6 } })?.cost.total).toBe(-5)
    expect(parseUsage(undefined, MODEL)).toBeUndefined()
  })
})

describe('openrouter-images failure behavior', () => {
  test('reports HTTP failures in-band without throwing', async () => {
    const res = await generateImagesViaOpenRouter(MODEL, { input: [] }, { apiKey: 'sk-test', fetch: stubFetch([chatRes({ error: { message: 'nope' } }, 402)]) })
    expect(res).toMatchObject({ stopReason: 'error', output: [] })
    expect(res.errorMessage).toContain('402')
  })

  test('missing API key is an error result, not a throw', async () => {
    const res = await generateImagesViaOpenRouter(MODEL, { input: [] }, { fetch: stubFetch([]) })
    expect(res.stopReason).toBe('error')
    expect(res.errorMessage).toContain('no API key')
  })

  test('an aborted signal reports stopReason aborted', async () => {
    const ac = new AbortController()
    ac.abort()
    expect((await generateImagesViaOpenRouter(MODEL, { input: [] }, { apiKey: 'sk-test', fetch: stubFetch([chatRes({ error: { message: 'boom' } }, 500)]), signal: ac.signal })).stopReason).toBe('aborted')
    expect(imagesError(MODEL, 'x').stopReason).toBe('error')
  })
})

describe('openrouter-images retries', () => {
  test('retries retryable statuses honoring retry-after, then succeeds', async () => {
    const calls: Array<{ init?: RequestInit }> = [], sleeps: number[] = []
    const res = await generateImagesViaOpenRouter(MODEL, { input: [{ type: 'text', text: 'hi' }] }, {
      apiKey: 'sk-test', maxRetries: 2, sleep: async ms => { sleeps.push(ms) },
      fetch: stubFetch([
        chatRes({ error: 'slow down' }, 429, { 'retry-after': '0.02' }),
        chatRes({ choices: [{ message: { content: 'ok', images: [{ image_url: { url: `data:image/png;base64,${PNG_BASE64}` } }] } }] }),
      ], calls),
    })
    expect(res.stopReason).toBe('stop')
    expect(calls).toHaveLength(2)
    expect(sleeps).toEqual([20])
  })

  test('does not retry non-retryable statuses even with attempts left', async () => {
    const calls: Array<{ init?: RequestInit }> = []
    await generateImagesViaOpenRouter(MODEL, { input: [] }, { apiKey: 'sk-test', fetch: stubFetch([chatRes({}, 400)], calls), maxRetries: 3 })
    expect(calls).toHaveLength(1)
  })

  test('a server retry delay beyond the cap aborts the retry loop', async () => {
    const calls: Array<{ init?: RequestInit }> = []
    const res = await generateImagesViaOpenRouter(MODEL, { input: [] }, { apiKey: 'sk-test', fetch: stubFetch([chatRes({}, 429, { 'retry-after': '120' })], calls), maxRetries: 3 })
    expect(calls).toHaveLength(1)
    expect(res.stopReason).toBe('error')
    expect(res.errorMessage).toContain('retry delay')
  })
})
