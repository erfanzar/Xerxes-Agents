// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { RadiusOAuthSession, loadRadiusOAuthDiscovery, loginRadiusWithBrowser, normalizeRadiusGatewayUrl } from '../src/auth/radiusOAuth.js'
import { withTempDir } from './support/tempWorkspace.js'

const NOW = 1_700_000_000

test('Radius callback rejects wrong state without settling, then handles denial privately', async () => {
  let pages: Promise<string[]> | undefined
  await expect(loginRadiusWithBrowser('https://gateway.invalid', 'https://gateway.invalid/auth', {
    callbackPort: 0, timeoutMs: 2_000, fetchImplementation: async () => { throw new Error('Unexpected exchange') },
    openUrl(value) {
      const params = new URL(value).searchParams, redirect = params.get('redirect_uri')
      const send = async (state: string) => (await fetch(`${redirect}?state=${state}&error=access_denied&error_description=private-detail`)).text()
      pages = send('wrong').then(async invalid => [invalid, await send(params.get('state') ?? '')])
    },
  })).rejects.toThrow(/OAuth callback did not complete/)
  const [invalid, denied] = await pages ?? []
  expect(invalid).not.toMatch(/denied/i)
  expect(denied).toContain('Radius')
  expect(denied).not.toContain('private-detail')
  expect(denied).not.toEqual(invalid)
})

test('Radius rejects ambiguous denials and duplicate codes without consuming the real callback', async () => {
  const ready = Promise.withResolvers<URLSearchParams>()
  const exchanges: string[] = []
  const login = loginRadiusWithBrowser('https://gateway.invalid', 'https://gateway.invalid/auth', {
    callbackPort: 0, timeoutMs: 2_000, openUrl: url => ready.resolve(new URL(url).searchParams),
    fetchImplementation: async (_, init) => {
      exchanges.push(String(init?.body))
      return Response.json({ access_token: 'fixture-access', refresh_token: 'fixture-refresh', expires_in: 3600 })
    },
  }).catch((error: unknown) => String(error))
  const params = await ready.promise, callback = `${params.get('redirect_uri')}?state=${params.get('state')}&`
  for (const q of ['state=other&error=access_denied', 'error=access_denied&error=other', 'code=a&error=access_denied', 'code=a&code=b']) {
    const invalid = await fetch(callback + q)
    expect(invalid.status).toBe(400)
    expect(await invalid.text()).toContain('Invalid or expired request')
  }
  expect(await (await fetch(callback + 'code=valid')).text()).toContain('Return to Xerxes')
  expect(await login).toMatchObject({ access: 'fixture-access' })
  expect(exchanges).toHaveLength(1)
  expect(new URLSearchParams(exchanges[0]).get('code')).toBe('valid')
})

test('Radius discovery errors omit the gateway URL and response body', async () => {
  const discovery = loadRadiusOAuthDiscovery('https://private-gateway.invalid', {
    fetchImplementation: async () => new Response('private-detail', { status: 503 }),
  })
  await expect(discovery).rejects.toThrow(/503/)
  await expect(discovery).rejects.not.toThrow(/private-/)
})

test.each([200, 400, 502])('Radius sign-in errors omit untrusted token response fields (HTTP %d)', async status => {
  let page: Promise<Response> | undefined
  const login = loginRadiusWithBrowser('https://gateway.invalid', 'https://gateway.invalid/auth', {
    callbackPort: 0, timeoutMs: 2_000, openUrl: value => {
      const params = new URL(value).searchParams
      page = fetch(`${params.get('redirect_uri')}?state=${params.get('state')}&code=private-code`)
    },
    fetchImplementation: async () => status === 502 ? new Response('private-body', { status })
      : Response.json({ error: 'private-error', error_description: 'private-description' }, { status }),
  })
  await expect(login).rejects.toThrow(/Radius OAuth token request failed/)
  expect(await (await page)?.text()).toContain('Return to Xerxes')
  const failure = await login.catch((error: unknown) => `${String(error)} ${JSON.stringify(error)}`)
  expect(failure).not.toContain('private-')
})

test('gateway URLs default the scheme and strip trailing slashes', () => {
  expect(normalizeRadiusGatewayUrl('gw.example.com')).toBe('https://gw.example.com')
  expect(normalizeRadiusGatewayUrl('https://gw.example.com/')).toBe('https://gw.example.com')
  expect(normalizeRadiusGatewayUrl('http://gw.example.com//')).toBe('http://gw.example.com')
})

test('the device flow starts, polls, persists, and binds the credential to the gateway', () => withTempDir(async home => {
  let polls = 0
  const session = new RadiusOAuthSession({
    xerxesHome: home, environment: {}, now: () => NOW, sleep: () => Promise.resolve(),
    fetchImplementation: async url => {
      const target = String(url)
      if (target.endsWith('/v1/oauth/device')) return Response.json({ device_code: 'dc-1', user_code: 'ABCD', verification_uri: 'https://gw.example.com/activate', expires_in: 600, interval: 1 })
      if (target.endsWith('/v1/oauth/token')) return ++polls === 1 ? Response.json({ error: 'authorization_pending' }) : Response.json({ access_token: 'rad-access', refresh_token: 'rad-refresh', expires_in: 1_200, scope: 'gateway' })
      throw new Error(`unexpected fetch: ${target}`)
    },
  })
  const seen: string[] = []
  const cred = await session.login({ gateway: 'gw.example.com', method: 'device', onUserCode: (u, v) => seen.push(u, v) })
  expect(seen).toEqual(['ABCD', 'https://gw.example.com/activate'])
  expect(cred).toMatchObject({ gateway: 'https://gw.example.com', access: 'rad-access', refresh: 'rad-refresh', expires: NOW + 1_200, scope: 'gateway' })
  expect((await session.credential('gw.example.com')).access).toBe('rad-access')
  await expect(new RadiusOAuthSession({ xerxesHome: home, environment: {}, now: () => NOW }).credential('https://other.example.com')).rejects.toThrow(/No Radius session/)
  expect(await session.logout()).toBe(true)
}))

test('refresh posts to the gateway token endpoint and re-persists', () => withTempDir(async home => {
  const session = new RadiusOAuthSession({
    xerxesHome: home, environment: {}, now: () => NOW,
    fetchImplementation: async (url, init) => {
      expect(String(url)).toBe('https://gw.example.com/v1/oauth/token')
      const body = new URLSearchParams(String(init?.body))
      expect(body.get('grant_type')).toBe('refresh_token')
      expect(body.get('refresh_token')).toBe('rad-refresh')
      return Response.json({ access_token: 'rad-next', refresh_token: 'rad-refresh-2', expires_in: 900 })
    },
  })
  const refreshed = await session.refresh({ gateway: 'https://gw.example.com', access: 'rad-access', refresh: 'rad-refresh', expires: NOW - 1 })
  expect(refreshed.access).toBe('rad-next')
  expect(refreshed.gateway).toBe('https://gw.example.com')
}))

test('a missing gateway is an explicit usage error, not a silent guess', () => withTempDir(async home => {
  const session = new RadiusOAuthSession({ xerxesHome: home, environment: {}, now: () => NOW })
  expect(() => session.resolveGateway()).toThrow(/No Radius gateway configured/)
  expect(session.resolveGateway('  gw2.example.com ')).toBe('https://gw2.example.com')
  expect(new RadiusOAuthSession({ xerxesHome: home, environment: { RADIUS_GATEWAY: 'env-gw.example.com/' }, now: () => NOW }).resolveGateway()).toBe('https://env-gw.example.com')
}))
