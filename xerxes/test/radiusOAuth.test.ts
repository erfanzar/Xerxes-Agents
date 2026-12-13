// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { RadiusOAuthSession, normalizeRadiusGatewayUrl } from '../src/auth/radiusOAuth.js'
import { withTempDir } from './support/tempWorkspace.js'

const NOW = 1_700_000_000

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
