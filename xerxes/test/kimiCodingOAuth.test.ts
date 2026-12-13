// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { KIMI_CODE_OAUTH_CLIENT_ID, KimiCodingOAuthSession, kimiCodeOauthHost, startKimiCodeDeviceAuthorization } from '../src/auth/kimiCodingOAuth.js'
import { createLlmClient, OpenAiCompatibleClient } from '../src/llms/client.js'
import { withTempDir } from './support/tempWorkspace.js'

const NOW = 1_700_000_000
const instantSleep = () => Promise.resolve()

test('the oauth host honours KIMI_CODE_OAUTH_HOST then KIMI_OAUTH_HOST and strips slashes', () => {
  expect(kimiCodeOauthHost({})).toBe('https://auth.kimi.com')
  expect(kimiCodeOauthHost({ KIMI_OAUTH_HOST: 'https://mirror.example.com/' })).toBe('https://mirror.example.com')
  expect(kimiCodeOauthHost({ KIMI_CODE_OAUTH_HOST: 'https://a.example.com//', KIMI_OAUTH_HOST: 'https://b.example.com' })).toBe('https://a.example.com')
})

test('device authorization validates and normalizes the pi-ai response fields', async () => {
  const device = await startKimiCodeDeviceAuthorization('https://auth.example.com', {
    fetchImplementation: async () => Response.json({
      device_code: 'dc-1', user_code: 'ABCD-EFGH', verification_uri: 'https://auth.kimi.com/device',
      verification_uri_complete: 'https://auth.kimi.com/device?code=ABCD-EFGH', interval: 3, expires_in: 600,
    }),
  })
  expect(device.deviceCode).toBe('dc-1')
  expect(device.verificationUriComplete).toBe('https://auth.kimi.com/device?code=ABCD-EFGH')
  expect(device.intervalSeconds).toBe(3)
  expect(device.expiresInSeconds).toBe(600)

  await expect(startKimiCodeDeviceAuthorization('https://auth.example.com', {
    fetchImplementation: async () => Response.json({ device_code: 'dc-1', user_code: 'x', verification_uri: 'file:///etc/passwd', verification_uri_complete: 'https://ok.example.com' }),
  })).rejects.toThrow(/Invalid Kimi Code device authorization/)
})

test('login polls through pending then completes, persisting the session', () => withTempDir(async home => {
  let polls = 0
  const session = new KimiCodingOAuthSession({
    xerxesHome: home, environment: {}, now: () => NOW, sleep: instantSleep,
    fetchImplementation: async (url, init) => {
      if (String(url).endsWith('/api/oauth/device_authorization')) {
        expect(String(init?.body)).toBe(`client_id=${encodeURIComponent(KIMI_CODE_OAUTH_CLIENT_ID)}`)
        return Response.json({ device_code: 'dc-1', user_code: 'ABCD-EFGH', verification_uri: 'https://auth.example.com/device', verification_uri_complete: 'https://auth.example.com/device?code=x', interval: 1, expires_in: 600 })
      }
      return ++polls === 1 ? Response.json({ error: 'authorization_pending' }) : Response.json({ access_token: 'kc-access', refresh_token: 'kc-refresh', expires_in: 3_600 })
    },
  })
  const cred = await session.login((code, uri) => { expect(code).toBe('ABCD-EFGH'); expect(uri).toContain('https://') })
  expect(cred).toEqual({ access: 'kc-access', refresh: 'kc-refresh', expires: NOW + 3_600 })
  expect(await session.logout()).toBe(true)
}))

test('refresh retries 5xx then succeeds; 401 is fatal', () => withTempDir(async home => {
  let attempts = 0
  const mk = (fetchImplementation: typeof fetch) => new KimiCodingOAuthSession({ xerxesHome: home, environment: {}, now: () => NOW, sleep: instantSleep, fetchImplementation })
  const session = mk((async () => ++attempts < 3 ? new Response('{}', { status: 500 }) : Response.json({ access_token: 'kc-next', refresh_token: 'kc-refresh-2', expires_in: 1_800 })) as unknown as typeof fetch)
  expect((await session.refresh({ access: 'old', refresh: 'kc-refresh', expires: NOW - 1 })).access).toBe('kc-next')
  expect(attempts).toBe(3)

  const dead = mk((async () => Response.json({ error: 'invalid_grant' }, { status: 401 })) as unknown as typeof fetch)
  await expect(dead.refresh({ access: 'old', refresh: 'kc-refresh', expires: NOW - 1 })).rejects.toThrow(/unauthorized/)
}))

test('the kimi-code factory injects the session bearer over the API-key path', async () => {
  const requests: { init?: RequestInit }[] = []
  const client = createLlmClient('kimi-code/kimi-k3', {}, {
    kimiOAuthSession: { credential: async () => ({ access: 'kc-session-token', refresh: 'r', expires: NOW + 3_600 }) } as never,
    fetchImplementation: async (_i, init) => { requests.push(init === undefined ? {} : { init }); return Response.json({ choices: [{ message: { content: 'ok' }, finish_reason: 'stop' }] }) },
  })
  expect(client).toBeInstanceOf(OpenAiCompatibleClient)
  expect(client.complete).toBeTypeOf('function')
  await client.complete!({ model: 'kimi-code/kimi-k3', messages: [{ role: 'user', content: 'hi' }] })
  expect((requests[0]?.init?.headers as Record<string, string>).Authorization).toBe('Bearer kc-session-token')
})
