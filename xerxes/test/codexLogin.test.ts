// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { expect, test } from 'bun:test'
import { loginWithChatGpt } from '../src/auth/codexLogin.js'

test('Codex publishes its URL on a blocked callback port without opening a dead browser flow', async () => {
  const blocker = Bun.serve({ hostname: '127.0.0.1', port: 0, fetch: () => new Response('occupied') })
  try {
    const port = blocker.port
    if (port === undefined) throw new Error('Test callback port was not assigned')
    const urls: string[] = []
    let opened = 0
    await expect(loginWithChatGpt({ port, onAuthorizationUrl: url => { urls.push(url) }, openUrl: () => { opened += 1 } })).rejects.toThrow()
    expect(urls).toHaveLength(1)
    expect(urls[0]).toContain('https:')
    expect(opened).toBe(0)
  } finally { blocker.stop(true) }
})

function callbackPort(): number {
  const reservation = Bun.serve({ hostname: '127.0.0.1', port: 0, fetch: () => new Response('reserved') })
  const port = reservation.port
  reservation.stop(true)
  if (!port) throw new Error('Could not reserve a callback port')
  return port
}

test('Codex callback stays neutral before a failed exchange', async () => {
  let page: Promise<Response> | undefined, html = ''
  await expect(loginWithChatGpt({ port: callbackPort(), environment: {}, timeoutMs: 2_000, openUrl: value => {
    const params = new URL(value).searchParams
    page = fetch(`${params.get('redirect_uri')}?state=${params.get('state')}&code=local-test-code`)
  }, fetchImplementation: async () => {
    const response = await page
    if (!response) throw new Error('Missing callback response')
    html = await response.text()
    return new Response('private-provider-detail', { status: 401 })
  } })).rejects.toThrow(/HTTP 401/)
  expect(html).toContain('Return to Xerxes')
  expect(html).toContain('ChatGPT')
  expect(html).not.toMatch(/signed in|local-test-code/i)
  expect(html).toContain('data:image/png;base64,')
  expect((await page)?.headers.get('cache-control')).toContain('no-store')
})

test('Codex callback errors do not echo arbitrary provider values to the app or browser', async () => {
  let page: Promise<Response> | undefined
  const login = loginWithChatGpt({ port: callbackPort(), environment: {}, timeoutMs: 2_000, openUrl: value => {
    const params = new URL(value).searchParams
    page = fetch(`${params.get('redirect_uri')}?state=${params.get('state')}&error=private-code&error_description=private-detail`)
  }, fetchImplementation: async () => { throw new Error('Unexpected exchange') } })
  await expect(login).rejects.toThrow(/ChatGPT sign-in failed/)
  await expect(login).rejects.not.toThrow(/private-/)
  const response = await page
  expect(response?.status).toBe(400)
  expect(await response?.text()).not.toMatch(/private-|denied/i)
})

test('Codex ignores unverified denial callbacks until one unambiguous denial arrives', async () => {
  const port = callbackPort()
  let state = ''
  const login = loginWithChatGpt({ port, environment: {}, timeoutMs: 2_000,
    openUrl: value => { state = new URL(value).searchParams.get('state') ?? '' },
    fetchImplementation: async () => { throw new Error('Unexpected exchange') },
  }).catch((error: unknown) => String(error))
  const send = async (query: string) => {
    const response = await fetch(`http://127.0.0.1:${port}/auth/callback?error=access_denied&error_description=private-detail&${query}`)
    expect(response.status).toBe(400)
    const html = await response.text()
    expect(html).not.toContain('private-detail')
    return html
  }
  for (const query of ['', 'state=wrong', `state=${state}&state=wrong`, `state=${state}&error=other`, `state=${state}&code=abc`]) {
    expect(await send(query)).toContain('Invalid or expired request')
  }
  const duplicate = await fetch(`http://127.0.0.1:${port}/auth/callback?state=${state}&code=a&code=b`)
  expect(duplicate.status).toBe(400)
  expect(await duplicate.text()).toContain('Invalid or expired request')
  expect(await send(`state=${state}`)).toContain('ChatGPT access wasn’t granted')
  const error = await login
  expect(String(error)).toContain('ChatGPT sign-in failed: access denied')
  expect(String(error)).not.toContain('private-detail')
})

test('Codex delivers the callback page before closing the listener', async () => {
  const port = callbackPort()
  let callbackResponse: Promise<string> | undefined
  const exchanges: string[] = []
  const { token } = await loginWithChatGpt({ port, timeoutMs: 2_000, openUrl: value => {
    const authorize = new URL(value), redirect = authorize.searchParams.get('redirect_uri'), state = authorize.searchParams.get('state')
    if (!redirect || !state) throw new Error('Missing callback parameters')
    callbackResponse = fetch(`${redirect}?code=local-test-code&state=${encodeURIComponent(state)}`).then(response => response.text())
  }, fetchImplementation: async (_url, init) => {
    exchanges.push(String(init?.body ?? ''))
    return Response.json({ access_token: 'local-access', refresh_token: 'local-refresh', expires_in: 3600, token_type: 'Bearer' })
  } })
  expect(token.accessToken).toBe('local-access')
  expect(await callbackResponse).toContain('Return to Xerxes')
  expect(exchanges).toHaveLength(1)
  expect(exchanges[0]).toContain('local-test-code')
})
