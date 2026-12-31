// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { GoogleAccounts } from '../src/mcp/googleAccounts.js'
import { pkceChallenge } from '../src/mcp/oauth.js'

const scope = 'https://www.googleapis.com/auth/gmail.readonly https://www.googleapis.com/auth/gmail.compose'
const calendarScope = 'https://www.googleapis.com/auth/calendar.events.owned'
function fixture(expectedScope = scope) {
  const vault = new Map<string, string>()
  const pages: { status: number; html: string }[] = []
  const requests: URLSearchParams[] = []
  const api: { url: string; authorization: string | null }[] = []
  let now = 1000, fail = false, challenge = '', revoked = false
  const accounts = new GoogleAccounts({
    vault: {
      async get(k) { return vault.get(k) ?? null },
      async set(k, value) { vault.set(k, value) },
      async delete(k) { vault.delete(k) },
    }, now: () => now,
    async fetch(url, init) {
      if (String(url).startsWith('https://gmail.googleapis.com/') || String(url).startsWith('https://www.googleapis.com/')) {
        api.push({ url: String(url), authorization: new Headers(init?.headers).get('authorization') })
        if (fail) return new Response('private-refresh', { status: 401 })
        return Response.json(String(url).endsWith('/echo') ? { message: 'first-private' } : { items: [] })
      }
      const body = new URLSearchParams(String(init?.body))
      requests.push(body)
      if (String(url).endsWith('/revoke')) {
        revoked = body.get('token') === 'private-refresh'
        return new Response('', { status: fail ? 503 : 200 })
      }
      if (fail) return new Response('private-refresh', { status: 400 })
      if (body.get('grant_type') === 'refresh_token') return Response.json({ access_token: 'second-private', expires_in: 3600 })
      return Response.json({ access_token: 'first-private', refresh_token: 'private-refresh', expires_in: 60, scope: expectedScope })
    },
    async open(url) {
      const q = new URL(url).searchParams
      challenge = q.get('code_challenge') ?? ''
      expect(q.get('scope')).toBe(expectedScope)
      expect(q.get('access_type')).toBe('offline')
      expect(q.get('code_challenge_method')).toBe('S256')
      expect(url).not.toContain('private-secret')
      const callback = new URL(q.get('redirect_uri') ?? '')
      expect(callback.hostname).toBe('127.0.0.1')
      callback.searchParams.set('code', 'one-time-code')
      callback.searchParams.set('state', 'wrong')
      const wrong = await fetch(callback)
      pages.push({ status: wrong.status, html: await wrong.text() })
      expect(wrong.status).toBe(400)
      callback.searchParams.set('state', q.get('state') ?? '')
      const accepted = await fetch(callback)
      pages.push({ status: accepted.status, html: await accepted.text() })
      expect(accepted.ok).toBe(true)
    },
  })
  return { accounts, requests, vault, pages, api, challenge: () => challenge, revoked: () => revoked, expire() { now += 3601 }, fail() { fail = true } }
}

test('Google hands off without claiming success before the exchange, with the real local Xerxes logo', async () => {
  const f = fixture()
  await f.accounts.configure('123-test.apps.googleusercontent.com')
  f.fail()
  await expect(f.accounts.signIn('gmail')).rejects.toThrow('Google sign-in failed')
  expect(f.pages.map(p => p.status)).toEqual([400, 200])
  const png = Buffer.from(await Bun.file(new URL('../../assets/logo-128.png', import.meta.url)).arrayBuffer()).toString('base64')
  for (const { html } of f.pages) {
    expect(html.startsWith('<!doctype html>')).toBeTrue()
    expect(html.includes(`data:image/png;base64,${png}`)).toBeTrue()
    expect(html).not.toMatch(/<script|one-time-code|private-|is connected|successful|signed in/i)
  }
  expect(f.pages[1]?.html).toContain('Return to Xerxes')
  expect(f.vault.has('gmail')).toBeFalse()
})

test('Google consent binds state and PKCE; refresh is single-flight; sign out revokes and deletes', async () => {
  const f = fixture(), a = f.accounts
  await a.configure('123-test.apps.googleusercontent.com', 'private-secret')
  await a.signIn('gmail')
  expect(pkceChallenge(f.requests[0]?.get('code_verifier') ?? '')).toBe(f.challenge())
  expect(f.requests[0]?.get('client_secret')).toBe('private-secret')
  expect(JSON.stringify(await a.status())).not.toContain('private')
  f.expire()
  await Promise.all([a.request('gmail', '/messages'), a.request('gmail', '/messages')])
  expect(f.api.map(x => x.authorization)).toEqual(['Bearer second-private', 'Bearer second-private'])
  expect(f.requests.length).toBe(2)
  expect(f.requests[1]?.get('client_secret')).toBe('private-secret')
  await a.signOut('gmail')
  expect(f.revoked()).toBe(true)
  expect([...f.vault.values()].join('')).not.toContain('private-refresh')
  await expect(a.request('gmail', '/messages')).rejects.toThrow(/sign in/i)
})

test('Google failed refresh masks provider errors and marks the grant expired', async () => {
  const f = fixture(), a = f.accounts
  await a.configure('123-test.apps.googleusercontent.com')
  await a.signIn('gmail')
  f.expire(); f.fail()
  await expect(a.request('gmail', '/messages')).rejects.toThrow(/sign in again/i)
  expect((await a.status()).gmail).toBe('expired')
})

test('Calendar uses only owned-event scope, hides token echoes, handles revocation and removes local grants even when offline', async () => {
  const f = fixture(calendarScope), a = f.accounts
  expect((await a.settings({ action: 'configure', client_id: '123-test.apps.googleusercontent.com' })).ok).toBe(true)
  await a.signIn('calendar')
  expect(f.requests[0]?.has('client_secret')).toBe(false)
  expect(await a.request('calendar', '/events')).toEqual({ items: [] })
  expect(f.api[0]?.url).toBe('https://www.googleapis.com/calendar/v3/calendars/primary/events')
  await expect(a.request('calendar', '/echo')).rejects.toThrow('Unsafe Google response withheld')
  await expect(a.request('calendar', '/../escape')).rejects.toThrow('Invalid Google resource')
  f.fail()
  await expect(a.request('calendar', '/events')).rejects.toThrow(/sign in again/i)
  expect((await a.status()).calendar).toBe('expired')
  const result = await a.settings({ action: 'signout', service: 'calendar' })
  expect(result).toMatchObject({ ok: true, calendar: 'disconnected', gmail: 'disconnected' })
  expect(result.error).toContain('Could not confirm revocation')
  expect(JSON.stringify(result)).not.toContain('private')
  expect(f.vault.has('calendar')).toBe(false)
})

test('Keychain failures do not expose credentials to Settings or agents', async () => {
  const fail = async (): Promise<never> => { throw new Error('private-keychain-value') }
  const a = new GoogleAccounts({ vault: { get: fail, set: fail, delete: fail }, fetch: fail, open: fail, now: Date.now })
  const response = await a.settings({ action: 'status' })
  expect(response).toEqual({ ok: false, error: 'Cannot access the macOS Keychain. Unlock it and try again.' })
  await expect(a.request('gmail', '/messages')).rejects.toThrow('Cannot access the macOS Keychain')
})
