// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { join } from 'node:path'

import { CODEX_PROVIDER, CodexSession } from '../src/auth/codexAuth.js'
import { CredentialStorage } from '../src/auth/storage.js'
import { OAuthToken } from '../src/mcp/oauth.js'
import { withTempDir } from './support/tempWorkspace.js'

function accessToken(opts: { accountId?: string; expiresAt?: number; plan?: string } = {}): string {
  const payload = {
    'https://api.openai.com/auth': {
      ...(opts.accountId === undefined ? {} : { chatgpt_account_id: opts.accountId }),
      ...(opts.plan === undefined ? {} : { chatgpt_plan_type: opts.plan }),
    },
    ...(opts.expiresAt === undefined ? {} : { exp: opts.expiresAt }),
  }
  const enc = (v: unknown) => Buffer.from(JSON.stringify(v), 'utf8').toString('base64url')
  return `${enc({ alg: 'none' })}.${enc(payload)}.`
}

const inHome = (run: (home: string, credDir: string) => Promise<void>) =>
  withTempDir(home => run(home, join(home, 'credentials')), 'xerxes-codex-race-')

const tokResponse = (access: string, refresh: string) =>
  new Response(JSON.stringify({ access_token: access, refresh_token: refresh, expires_in: 3_600 }), {
    status: 200, headers: { 'Content-Type': 'application/json' },
  })

const mkSession = (home: string, storage: CredentialStorage, fetchImplementation: unknown) =>
  new CodexSession({ environment: {}, homeDirectory: home, now: () => 900, storage, fetchImplementation: fetchImplementation as never })

const refreshingFetch = (refreshes: { count: number }, rotatedRefreshToken: string) => (async () => {
  refreshes.count += 1
  await Bun.sleep(10)
  return tokResponse(accessToken({ accountId: 'acct-shared', expiresAt: 99_000, plan: 'pro' }), rotatedRefreshToken)
})

const abortableRefreshingFetch = (refreshes: { count: number }, stallMs = 20) => (async (_url: string, init?: RequestInit) => {
  refreshes.count += 1
  const signal = init?.signal as AbortSignal | undefined
  await new Promise<void>((res, rej) => {
    const timer = setTimeout(res, stallMs)
    signal?.addEventListener('abort', () => { clearTimeout(timer); rej(new DOMException('The operation was aborted.', 'AbortError')) }, { once: true })
  })
  return tokResponse(accessToken({ accountId: 'acct-shared', expiresAt: 99_000, plan: 'pro' }), 'rotated-once')
})

test('independent CodexSession instances share one refresh flight for the same store', () => inHome(async (home, credDir) => {
  const storageA = new CredentialStorage(credDir)
  const storageB = new CredentialStorage(credDir)
  await storageA.save(CODEX_PROVIDER, new OAuthToken({
    accessToken: accessToken({ accountId: 'acct-shared', expiresAt: 1_000 }), refreshToken: 'shared-expiring-refresh', expiresAt: 1_000,
  }))
  const refreshes = { count: 0 }
  const f = refreshingFetch(refreshes, 'rotated-once')
  const [first, second] = await Promise.all([mkSession(home, storageA, f).credential(), mkSession(home, storageB, f).credential()])

  expect(refreshes.count).toBe(1)
  expect(first.accessToken).toBe(second.accessToken)
  expect(first.planType).toBe('pro')
  expect((await storageA.load(CODEX_PROVIDER))?.refreshToken).toBe('rotated-once')
  expect((await storageB.load(CODEX_PROVIDER))?.refreshToken).toBe('rotated-once')
  expect((await mkSession(home, storageA, f).credential()).accessToken).toContain('.')
  expect(refreshes.count).toBe(1)
}))

test('a refresh lost to a concurrent rotation recovers from the freshly stored token', () => inHome(async (home, credDir) => {
  const storage = new CredentialStorage(credDir)
  const winnerAccess = accessToken({ accountId: 'acct-winner', expiresAt: 99_000, plan: 'pro' })
  await storage.save(CODEX_PROVIDER, new OAuthToken({
    accessToken: accessToken({ accountId: 'acct-loser', expiresAt: 1_000 }), refreshToken: 'our-now-stale-refresh', expiresAt: 1_000,
  }))
  let refreshAttempts = 0
  const session = mkSession(home, storage, async (_u: string, init?: RequestInit) => {
    refreshAttempts += 1
    if (new URLSearchParams(String(init?.body)).get('refresh_token') === 'our-now-stale-refresh') {
      await storage.save(CODEX_PROVIDER, new OAuthToken({ accessToken: winnerAccess, refreshToken: 'winner-refresh', expiresAt: 99_000 }))
      return new Response('{"error":{"message":"token has been used or revoked","type":"invalid_request_error","code":"invalid_grant"}}', { status: 401 })
    }
    return new Response('{}', { status: 200, headers: { 'Content-Type': 'application/json' } })
  })
  const cred = await session.credential()
  expect(cred.accountId).toBe('acct-winner')
  expect(cred.planType).toBe('pro')
  expect(refreshAttempts).toBe(1)
  expect((await storage.load(CODEX_PROVIDER))?.refreshToken).toBe('winner-refresh')
}))

test('an expired raced-in token is itself refreshed during CAS recovery', () => inHome(async (home, credDir) => {
  const storage = new CredentialStorage(credDir)
  await storage.save(CODEX_PROVIDER, new OAuthToken({
    accessToken: accessToken({ accountId: 'acct-a', expiresAt: 1_000 }), refreshToken: 'first-dead-refresh', expiresAt: 1_000,
  }))
  const bodies: string[] = []
  const session = mkSession(home, storage, async (_u: string, init?: RequestInit) => {
    const attempted = String(new URLSearchParams(String(init?.body)).get('refresh_token'))
    bodies.push(attempted)
    if (attempted === 'first-dead-refresh') {
      await storage.save(CODEX_PROVIDER, new OAuthToken({
        accessToken: accessToken({ accountId: 'acct-b', expiresAt: 950 }), refreshToken: 'second-also-expired-refresh', expiresAt: 950,
      }))
      return new Response('{"error":{"code":"invalid_grant"}}', { status: 401 })
    }
    return tokResponse(accessToken({ accountId: 'acct-c', expiresAt: 99_000, plan: 'plus' }), 'third-live-refresh')
  })
  const cred = await session.credential()
  expect(bodies).toEqual(['first-dead-refresh', 'second-also-expired-refresh'])
  expect(cred.accountId).toBe('acct-c')
  expect((await storage.load(CODEX_PROVIDER))?.refreshToken).toBe('third-live-refresh')
}))

test('a joiner survives the first caller aborting because shared flights bind no signal', () => inHome(async (home, credDir) => {
  const storageA = new CredentialStorage(credDir)
  const storageB = new CredentialStorage(credDir)
  await storageA.save(CODEX_PROVIDER, new OAuthToken({
    accessToken: accessToken({ accountId: 'acct-shared', expiresAt: 1_000 }), refreshToken: 'shared-expiring-refresh', expiresAt: 1_000,
  }))
  const refreshes = { count: 0 }
  const f = abortableRefreshingFetch(refreshes)
  const controller = new AbortController()
  const first = mkSession(home, storageA, f).credential(controller.signal)
  const second = mkSession(home, storageB, f).credential()
  controller.abort()

  const [credA, credB] = await Promise.all([first, second])
  expect(refreshes.count).toBe(1)
  expect(credA.accessToken).toBe(credB.accessToken)
  expect(credA.planType).toBe('pro')
  expect((await storageB.load(CODEX_PROVIDER))?.refreshToken).toBe('rotated-once')
}))

test('concurrent callers still share one flight when it fails', () => inHome(async (home, credDir) => {
  const storageA = new CredentialStorage(credDir)
  const storageB = new CredentialStorage(credDir)
  await storageA.save(CODEX_PROVIDER, new OAuthToken({
    accessToken: accessToken({ accountId: 'acct-x', expiresAt: 1_000 }), refreshToken: 'dead-everywhere', expiresAt: 1_000,
  }))
  let attempts = 0
  const f = async () => { attempts += 1; await Bun.sleep(5); return new Response('{"error":{"code":"invalid_grant"}}', { status: 401 }) }
  const outcomes = await Promise.allSettled([mkSession(home, storageA, f).credential(), mkSession(home, storageB, f).credential()])

  expect(attempts).toBe(1)
  expect(outcomes.every(o => o.status === 'rejected')).toBeTrue()
  for (const o of outcomes) {
    if (o.status === 'rejected') expect(String(o.reason)).toMatch(/refresh failed \(401\)/)
  }
}))

test('a logout during an in-flight refresh leaves no usable credential on disk', () => inHome(async (home, credDir) => {
  const storage = new CredentialStorage(credDir)
  await storage.save(CODEX_PROVIDER, new OAuthToken({
    accessToken: accessToken({ accountId: 'acct-out', expiresAt: 1_000 }), refreshToken: 'pre-logout-refresh', expiresAt: 1_000,
  }))
  const winnerAccess = accessToken({ accountId: 'acct-post-logout', expiresAt: 99_000 })
  let attempts = 0
  const session = mkSession(home, storage, async () => {
    attempts += 1
    await storage.remove(CODEX_PROVIDER)
    return tokResponse(winnerAccess, 'post-logout-refresh')
  })
  const cred = await session.credential()
  expect(attempts).toBe(1)
  expect(cred.accessToken).toBe(winnerAccess)
  expect(await session.stored()).toBeUndefined()
  expect(await session.logout()).toBeFalse()
}))
