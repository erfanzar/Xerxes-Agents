// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { chmod, mkdir, readFile, readdir, stat, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { OAuthClient, anthropicPreset, copilotPreset, githubPatPreset, openaiPreset } from '../src/auth/oauth.js'
import { CredentialConflictError, CredentialStorage, CredentialTamperedError } from '../src/auth/storage.js'
import { OAuthToken, buildAuthorizeUrl, exchangeCode, generatePkcePair, refreshToken, type OAuthConfig, type OAuthFetch } from '../src/mcp/oauth.js'
import { withTempDir } from './support/tempWorkspace.js'
import { runLoopbackCallback } from '../src/auth/oauthFlows.js'

const CONFIG: OAuthConfig = {
  clientId: 'client-id',
  authorizeUrl: 'https://oauth.example.test/authorize?prompt=consent',
  tokenUrl: 'https://oauth.example.test/token',
  scopes: ['read', 'write'],
}

test('OAuth PKCE generation, authorize URLs, and token parsing follow OAuth 2.1', () => {
  const pair = generatePkcePair({ verifier: 'fixed-verifier' })
  expect(pair).toEqual({ verifier: 'fixed-verifier', challenge: '7MosA1dS6hiqNcSny0SqUWJbJo82pR0lNczg5YZ-GLI' })

  const p = new URL(buildAuthorizeUrl(CONFIG, { state: 'state-value', codeChallenge: pair.challenge })).searchParams
  expect(p.get('prompt')).toBe('consent')
  expect(p.get('response_type')).toBe('code')
  expect(p.get('client_id')).toBe('client-id')
  expect(p.get('redirect_uri')).toBe('http://127.0.0.1:5454/callback')
  expect(p.get('state')).toBe('state-value')
  expect(p.get('code_challenge')).toBe(pair.challenge)
  expect(p.get('code_challenge_method')).toBe('S256')
  expect(p.get('scope')).toBe('read write')

  const token = OAuthToken.fromResponse({ access_token: 'access', refresh_token: 'refresh', token_type: 'Bearer', expires_in: 60, scope: 'read write' }, 1_000)
  expect(token.toRecord()).toEqual({ access_token: 'access', refresh_token: 'refresh', token_type: 'Bearer', expires_at: 1_060, scopes: ['read', 'write'] })
  expect(token.isExpired(30, 1_029)).toBeFalse()
  expect(token.isExpired(30, 1_030)).toBeTrue()
})

test('OAuth exchange and refresh use form posts and preserve omitted refresh tokens', async () => {
  const requests: Array<{ readonly body: URLSearchParams; readonly url: string }> = []
  let requestCount = 0
  const fetchImplementation: OAuthFetch = async (input, init) => {
    requests.push({ body: new URLSearchParams(String(init?.body)), url: String(input) })
    return ++requestCount === 1
      ? new Response(JSON.stringify({ access_token: 'first', refresh_token: 'long-lived', expires_in: 60 }), { headers: { 'Content-Type': 'application/json' } })
      : new Response('access_token=second&expires_in=120', { headers: { 'Content-Type': 'application/x-www-form-urlencoded' } })
  }
  const issued = await exchangeCode(CONFIG, { code: 'authorization-code', codeVerifier: 'verifier', fetchImplementation, now: () => 100 })
  const refreshed = await refreshToken(CONFIG, issued, { fetchImplementation, now: () => 200 })

  expect(requests).toHaveLength(2)
  expect(requests[0]?.url).toBe(CONFIG.tokenUrl)
  expect(requests[0]?.body).toEqual(new URLSearchParams({
    grant_type: 'authorization_code', code: 'authorization-code', redirect_uri: 'http://127.0.0.1:5454/callback', client_id: 'client-id', code_verifier: 'verifier',
  }))
  expect(requests[1]?.body).toEqual(new URLSearchParams({ grant_type: 'refresh_token', refresh_token: 'long-lived', client_id: 'client-id' }))
  expect(refreshed.toRecord()).toEqual({ access_token: 'second', refresh_token: 'long-lived', token_type: 'Bearer', expires_at: 320, scopes: [] })
})

test('provider presets and OAuthClient begin/finish flow are usable without an SDK', async () => {
  expect(githubPatPreset('github').authorizeUrl).toContain('github.com')
  expect(openaiPreset('openai').tokenUrl).toContain('openai.com')
  expect(anthropicPreset('anthropic').tokenUrl).toContain('anthropic.com')
  expect(copilotPreset('copilot').scopes).toEqual(['copilot'])

  const client = new OAuthClient(githubPatPreset('client-id'), {
    stateGenerator: () => 'fixed-state',
    fetchImplementation: async () => new Response(JSON.stringify({ access_token: 'access' }), { headers: { 'Content-Type': 'application/json' } }),
  })
  const ctx = client.beginAuthorize()
  expect(ctx.state).toBe('fixed-state')
  expect(ctx.codeVerifier).not.toBe('')
  expect(new URL(ctx.url).searchParams.get('state')).toBe('fixed-state')
  await expect(client.finishAuthorize('code', 'verifier')).resolves.toMatchObject({ accessToken: 'access' })
})

test('credential storage encrypts tokens, writes restricted atomic files, and rejects path escapes', () => withTempDir(async root => {
  const dir = join(root, 'credentials')
  const storage = new CredentialStorage(dir, { credentialKey: 'test-only-key' })
  const first = new OAuthToken({ accessToken: 'secret-first', refreshToken: 'refresh-token', scopes: ['read'] })
  const path = await storage.save('github', first)
  const encrypted = await readFile(path, 'utf8')
  expect(encrypted).not.toContain('secret-first')
  expect(encrypted).toContain('aes-256-gcm')
  expect(await storage.load('github')).toEqual(first)

  await storage.save('github', new OAuthToken({ accessToken: 'secret-second' }))
  expect((await storage.load('github'))?.accessToken).toBe('secret-second')
  expect(await storage.listProviders()).toEqual(['github'])
  expect((await readdir(dir)).some(n => n.endsWith('.tmp'))).toBeFalse()
  if (process.platform !== 'win32') expect((await stat(path)).mode & 0o777).toBe(0o600)

  await writeFile(join(dir, 'legacy.json'), JSON.stringify({ access_token: 'legacy-token', refresh_token: null, token_type: 'Bearer', expires_at: null, scopes: [] }), 'utf8')
  expect((await storage.load('legacy'))?.accessToken).toBe('legacy-token')
  await expect(storage.save('../outside', first)).rejects.toThrow('Credential provider')
  expect(await storage.remove('github')).toBeTrue()
  expect(await storage.remove('github')).toBeFalse()
}))

test('credential storage propagates real filesystem errors instead of masking them as logged-out', () => withTempDir(async root => {
  const storage = new CredentialStorage(join(root, 'credentials'), { credentialKey: 'test-only-key' })
  expect(await storage.load('github')).toBeUndefined()
  await mkdir(join(root, 'credentials', 'github.json'), { recursive: true })
  await expect(storage.load('github')).rejects.toMatchObject({ code: 'EISDIR' })
}))

test('credential storage raises CredentialTamperedError on decrypt failure instead of reporting logged-out', () => withTempDir(async root => {
  const dir = join(root, 'credentials')
  const storage = new CredentialStorage(dir, { credentialKey: 'key-one' })
  await storage.save('github', new OAuthToken({ accessToken: 'real-token' }))

  const wrongKeyErr = await new CredentialStorage(dir, { credentialKey: 'key-two' }).load('github').catch((e: unknown) => e)
  expect(wrongKeyErr).toBeInstanceOf(CredentialTamperedError)
  expect((wrongKeyErr as CredentialTamperedError).provider).toBe('github')

  const path = join(dir, 'github.json')
  const env = JSON.parse(await readFile(path, 'utf8')) as Record<string, unknown>
  env.ciphertext = `AAAA${String(env.ciphertext)}`
  await writeFile(path, JSON.stringify(env), 'utf8')
  await expect(storage.load('github')).rejects.toBeInstanceOf(CredentialTamperedError)

  await writeFile(path, JSON.stringify({ algorithm: 'aes-256-gcm', ciphertext: 42 }), 'utf8')
  await expect(storage.load('github')).rejects.toBeInstanceOf(CredentialTamperedError)

  await writeFile(path, 'not json at all', 'utf8')
  expect(await storage.load('github')).toBeUndefined()
  await writeFile(path, JSON.stringify({ unexpected: 'shape' }), 'utf8')
  expect(await storage.load('github')).toBeUndefined()
}))

test('credential storage migrates legacy plaintext records to encrypted form on read', () => withTempDir(async root => {
  const dir = join(root, 'credentials')
  await mkdir(dir, { recursive: true })
  const storage = new CredentialStorage(dir, { credentialKey: 'test-only-key' })
  const path = join(dir, 'legacy.json')
  await writeFile(path, JSON.stringify({ access_token: 'legacy-secret', refresh_token: null, token_type: 'Bearer', expires_at: null, scopes: ['read'] }), 'utf8')

  const token = await storage.load('legacy')
  expect(token?.accessToken).toBe('legacy-secret')
  expect(token?.scopes).toEqual(['read'])
  const rewritten = await readFile(path, 'utf8')
  expect(rewritten).toContain('aes-256-gcm')
  expect(rewritten).not.toContain('legacy-secret')
  if (process.platform !== 'win32') expect((await stat(path)).mode & 0o777).toBe(0o600)

  expect((await storage.load('legacy'))?.accessToken).toBe('legacy-secret')
  await expect(new CredentialStorage(dir, { credentialKey: 'other-key' }).load('legacy')).rejects.toBeInstanceOf(CredentialTamperedError)
}))

test('a key file written as base64 text is accepted instead of locking the store', () => withTempDir(async root => {
  const keyPath = join(root, '.credential_key')
  await writeFile(keyPath, Buffer.from(new Uint8Array(32).fill(7)).toString('base64url'), 'utf8')
  const storage = new CredentialStorage(join(root, 'credentials'), { keyPath })
  await storage.save('example', new OAuthToken({ accessToken: 'token-value' }))
  expect((await storage.load('example'))?.accessToken).toBe('token-value')
}))

test('a key file that is neither raw nor base64 key material is still rejected', () => withTempDir(async root => {
  const keyPath = join(root, '.credential_key')
  await writeFile(keyPath, 'too-short', 'utf8')
  const storage = new CredentialStorage(join(root, 'credentials'), { keyPath })
  await expect(storage.save('example', new OAuthToken({ accessToken: 'x' }))).rejects.toThrow(/32 bytes/)
}))

test('a transient key-file read failure heals instead of poisoning the storage instance', async () => {
  if (process.platform === 'win32') return
  await withTempDir(async root => {
    const keyPath = join(root, '.credential_key')
    try {
      await writeFile(keyPath, Buffer.alloc(32, 9))
      const storage = new CredentialStorage(join(root, 'credentials'), { keyPath })
      const token = new OAuthToken({ accessToken: 'heals-later' })
      await chmod(keyPath, 0o000)
      await expect(storage.save('example', token)).rejects.toMatchObject({ code: 'EACCES' })
      await chmod(keyPath, 0o600)
      await storage.save('example', token)
      expect((await storage.load('example'))?.accessToken).toBe('heals-later')
    } finally {
      await chmod(keyPath, 0o666).catch(() => undefined)
    }
  })
})

test('guarded saves compare-and-swap against the on-disk record seen at load', () => withTempDir(async root => {
  const storage = new CredentialStorage(join(root, 'credentials'), { credentialKey: 'test-only-key' })
  await storage.save('github', new OAuthToken({ accessToken: 'loaded-token' }))

  const loaded = await storage.loadWithFingerprint('github')
  expect(loaded.token?.accessToken).toBe('loaded-token')
  expect(loaded.fingerprint).toBeString()
  expect(await storage.loadWithFingerprint('absent')).toEqual({ fingerprint: null, token: undefined })

  await storage.save('github', new OAuthToken({ accessToken: 'newer-writer' }))
  const conflict = await storage.save('github', new OAuthToken({ accessToken: 'stale-write' }), { expectedFingerprint: loaded.fingerprint })
    .then(() => null, (e: unknown) => e)
  expect(conflict).toBeInstanceOf(CredentialConflictError)
  expect((conflict as CredentialConflictError).provider).toBe('github')
  expect((conflict as CredentialConflictError).currentFingerprint).not.toBe(loaded.fingerprint)
  expect((await storage.load('github'))?.accessToken).toBe('newer-writer')

  const fresh = await storage.loadWithFingerprint('github')
  await storage.save('github', new OAuthToken({ accessToken: 'cas-write' }), { expectedFingerprint: fresh.fingerprint })
  expect((await storage.load('github'))?.accessToken).toBe('cas-write')

  await storage.remove('github')
  await expect(storage.save('github', new OAuthToken({ accessToken: 'x' }), { expectedFingerprint: fresh.fingerprint })).rejects.toBeInstanceOf(CredentialConflictError)
  await storage.save('github', new OAuthToken({ accessToken: 'recreated' }), { expectedFingerprint: null })
  expect((await storage.load('github'))?.accessToken).toBe('recreated')
}))

test('a second sign-in on the same port reaches its own listener, not the one that just closed', async () => {
  const listen = (port: number, name: string) => runLoopbackCallback<string>({
    port, forceStop: false, timeoutMs: 5_000, onTimeout: () => new Error('timeout'), onAbort: () => new Error('abort'),
    fetch(_request, finish) { finish(name); return new Response(name) },
  })
  let port = 0
  for (const name of ['first', 'second', 'third']) {
    const callback = listen(port, name); port = callback.port
    expect(await (await fetch(`http://127.0.0.1:${port}/callback`)).text()).toBe(name)
    expect(await callback.result).toBe(name)
  }
})
