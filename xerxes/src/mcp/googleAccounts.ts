// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash, randomBytes } from 'node:crypto'

import { isRecord } from '../core/parse.js'
import { buildAuthorizeUrl, exchangeCode, generatePkcePair, OAuthToken, refreshToken, type OAuthConfig, type OAuthFetch } from './oauth.js'

const scopes = {
  gmail: ['https://www.googleapis.com/auth/gmail.readonly', 'https://www.googleapis.com/auth/gmail.compose'],
  calendar: ['https://www.googleapis.com/auth/calendar.events.owned'],
}
const roots = { gmail: 'https://gmail.googleapis.com/gmail/v1/users/me', calendar: 'https://www.googleapis.com/calendar/v3/calendars/primary' }
type Service = keyof typeof scopes
type State = 'connected' | 'disconnected' | 'expired'
interface Ports {
  vault: {
    get(key: string): Promise<string | null>
    set(key: string, value: string): Promise<void>
    delete(key: string): Promise<void>
  }
  open(url: string): Promise<void>
  fetch: OAuthFetch
  now(): number
}

// Only these literal, locally constructed errors can cross the RPC or tool boundary.
class AccountError extends Error {}
const retry = 'Google access expired or was revoked. Sign in again in Settings → MCP.'
const locked = 'Cannot access the macOS Keychain. Unlock it and try again.'
const safeMessage = (e: unknown) => e instanceof AccountError ? e.message : locked
const missing = 'Set up your Google Desktop client ID in Settings → MCP first.'
const tokenOptions = (ports: Ports) => ({ fetchImplementation: ports.fetch, now: ports.now, signal: AbortSignal.timeout(15_000) })

export function macGoogleAccounts(home: string): GoogleAccounts {
  if (process.platform !== 'darwin') throw new AccountError('Google sign-in requires macOS Keychain.')
  const service = `ai.xerxes.google.${createHash('sha256').update(home).digest('hex')}`
  return new GoogleAccounts({
    vault: {
      get: name => Bun.secrets.get({ service, name }),
      async set(name, value) { await Bun.secrets.set({ service, name, value }) },
      async delete(name) { await Bun.secrets.delete({ service, name }) },
    },
    async open(url) {
      const process = Bun.spawn(['/usr/bin/open', url], { stdin: 'ignore', stdout: 'ignore', stderr: 'ignore' })
      if (await process.exited !== 0) throw new AccountError('Could not open the system browser.')
    },
    fetch, now: () => Date.now() / 1000,
  })
}

// Bind before launching the browser. Reject stray requests without consuming the
// one valid callback, and never echo the query string (including code or state).
async function authorize(ports: Ports, config: OAuthConfig): Promise<OAuthToken> {
  const pair = generatePkcePair(), state = randomBytes(32).toString('base64url')
  const result = Promise.withResolvers<string>()
  let consumed = false
  const server = Bun.serve({
    hostname: '127.0.0.1', port: 0, development: false,
    fetch(request) {
      const url = new URL(request.url), q = url.searchParams
      const reply = (text: string, status = 200) => new Response(text, { status, headers: {
        'Content-Type': 'text/plain; charset=utf-8', 'Cache-Control': 'no-store', 'Referrer-Policy': 'no-referrer',
        'Content-Security-Policy': "default-src 'none'",
      } })
      if (consumed || request.method !== 'GET' || url.pathname !== '/callback' || request.headers.get('host') !== `127.0.0.1:${server.port}` ||
          q.getAll('state').length !== 1 || q.get('state') !== state) return reply('Invalid Google sign-in request.', 400)
      consumed = true
      const code = q.get('code')
      if (q.has('error') || !code || q.getAll('code').length !== 1) {
        result.reject(new AccountError('Google sign-in was cancelled or denied. Sign in again.'))
        return reply('Google sign-in was not completed. Return to Xerxes.', 400)
      }
      result.resolve(code)
      return reply('Return to Xerxes to check your sign-in. You can close this tab.')
    },
  })
  const redirectUri = `http://127.0.0.1:${server.port}/callback`
  const url = new URL(buildAuthorizeUrl({ ...config, redirectUri }, { state, codeChallenge: pair.challenge }))
  url.searchParams.set('access_type', 'offline')
  url.searchParams.set('prompt', 'consent select_account')
  const timer = setTimeout(() => result.reject(new AccountError('Google sign-in timed out. Sign in again.')), 180_000)
  try {
    const [code] = await Promise.all([result.promise, ports.open(url.href)])
    return await exchangeCode({ ...config, redirectUri }, { ...tokenOptions(ports), code, codeVerifier: pair.verifier })
  } finally {
    clearTimeout(timer)
    void server.stop(false)
  }
}

function validToken(token: OAuthToken, service: Service, now: number): boolean {
  return !!token.refreshToken && token.tokenType.toLowerCase() === 'bearer' && token.expiresAt !== undefined &&
    !token.isExpired(0, now) && scopes[service].every(s => token.scopes.includes(s))
}

export class GoogleAccounts {
  private pending: Service | undefined
  private failure: string | undefined
  private readonly expired = new Set<Service>()
  private tail = Promise.resolve()
  constructor(private readonly ports: Ports) {}

  // One daemon owns all workspaces. Serialize Keychain read/modify/write and
  // authorized requests so late refreshes can't resurrect signed-out grants.
  private serialize<T>(task: () => Promise<T>): Promise<T> {
    const run = this.tail.then(task)
    this.tail = run.then(() => {}, () => {})
    return run
  }

  private async config(service: Service): Promise<OAuthConfig> {
    const saved = await this.ports.vault.get('client')
    if (!saved) throw new AccountError(missing)
    const client: unknown = JSON.parse(saved)
    if (!isRecord(client) || typeof client.id !== 'string') throw new AccountError(missing)
    return { clientId: client.id, ...(typeof client.secret === 'string' ? { clientSecret: client.secret } : {}), scopes: scopes[service],
      authorizeUrl: 'https://accounts.google.com/o/oauth2/v2/auth', tokenUrl: 'https://oauth2.googleapis.com/token' }
  }

  async configure(id: string, secret = ''): Promise<void> {
    if (!/^[\w-]{1,256}\.apps\.googleusercontent\.com$/.test(id) || secret.length > 512 || /\s/.test(secret)) {
      throw new AccountError('Check the Desktop client ID and optional client secret from Google Cloud.')
    }
    await this.serialize(async () => {
      const vault = this.ports.vault
      if (this.pending || await vault.get('gmail') || await vault.get('calendar')) throw new AccountError('Sign out of both Google services before changing clients.')
      await vault.set('client', JSON.stringify({ id, ...(secret ? { secret } : {}) }))
      this.failure = undefined
    })
  }

  async signIn(service: Service): Promise<void> {
    if (this.pending) throw new AccountError('Finish the current Google sign-in first.')
    this.pending = service
    this.failure = undefined
    try {
      const config = await this.serialize(() => this.config(service))
      const token = await authorize(this.ports, config).catch((e: unknown) => {
        if (e instanceof AccountError) throw e
        throw new AccountError('Google sign-in failed. Check your Desktop client, test user and browser, then sign in again.')
      })
      if (!validToken(token, service, this.ports.now())) throw new AccountError('Google did not grant offline access and all required scopes. Sign in again and allow the listed permissions.')
      await this.serialize(async () => {
        await this.ports.vault.set(service, JSON.stringify(token.toRecord()))
        this.expired.delete(service)
      })
    } catch (e) {
      this.failure = safeMessage(e)
      throw new AccountError(this.failure)
    } finally { this.pending = undefined }
  }

  private async token(service: Service): Promise<OAuthToken> {
    const saved = await this.ports.vault.get(service)
    if (!saved) throw new AccountError('Google account disconnected. Sign in in Settings → MCP.')
    if (this.expired.has(service)) throw new AccountError(retry)
    try {
      let token = OAuthToken.fromRecord(JSON.parse(saved))
      if (token.isExpired(30, this.ports.now())) {
        token = await refreshToken(await this.config(service), token, tokenOptions(this.ports))
        if (!validToken(token, service, this.ports.now())) throw new AccountError(retry)
        await this.ports.vault.set(service, JSON.stringify(token.toRecord()))
      }
      if (!validToken(token, service, this.ports.now())) throw new AccountError(retry)
      return token
    } catch {
      this.expired.add(service)
      throw new AccountError(retry)
    }
  }

  async status() {
    return this.serialize(async () => {
      const state = async (service: Service): Promise<State> => {
        if (!await this.ports.vault.get(service)) return 'disconnected'
        try { await this.token(service); return 'connected' } catch (e) {
          if (e instanceof AccountError) return 'expired'
          throw e
        }
      }
      return { configured: !!await this.ports.vault.get('client'), gmail: await state('gmail'), calendar: await state('calendar'),
        ...(this.pending ? { pending: this.pending } : {}), ...(this.failure ? { error: this.failure } : {}) }
    })
  }

  async signOut(service: Service): Promise<void> {
    await this.serialize(async () => {
      if (this.pending) throw new AccountError('Finish the current Google sign-in first.')
      const saved = await this.ports.vault.get(service)
      this.failure = undefined
      if (!saved) return
      let revoked = false
      try {
        const token = OAuthToken.fromRecord(JSON.parse(saved))
        const response = await this.ports.fetch('https://oauth2.googleapis.com/revoke', {
          method: 'POST', redirect: 'error', signal: AbortSignal.timeout(10_000),
          headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
          body: new URLSearchParams({ token: token.refreshToken ?? token.accessToken }).toString(),
        })
        revoked = response.ok
      } catch { revoked = false }
      await this.ports.vault.delete(service)
      this.expired.delete(service)
      if (!revoked) this.failure = 'Signed out locally. Could not confirm revocation. Remove access in your Google Account security settings.'
    })
  }

  async settings(params: Record<string, unknown>) {
    try {
      const { action, service } = params
      if (action === 'configure' && typeof params.client_id === 'string' && (params.client_secret === undefined || typeof params.client_secret === 'string')) {
        await this.configure(params.client_id.trim(), params.client_secret?.trim())
      } else if (action === 'signin' && (service === 'gmail' || service === 'calendar')) {
        if (this.pending) throw new AccountError('Finish the current Google sign-in first.')
        // Never block the daemon queue on interactive browser consent. Status
        // exposes the sanitized outcome, never the authorization URL or codes.
        void this.signIn(service).catch(() => { /* signIn recorded the failure */ })
      } else if (action === 'signout' && (service === 'gmail' || service === 'calendar')) {
        await this.signOut(service)
      } else if (action !== 'status') throw new AccountError('Invalid Google settings request.')
      return { ok: true, ...await this.status() }
    } catch (e) { return { ok: false, error: safeMessage(e) } }
  }

  async request(service: Service, path: string, init: RequestInit = {}): Promise<unknown> {
    return this.serialize(async () => {
      const root = roots[service], url = new URL(root + path)
      if (!url.href.startsWith(root + '/')) throw new AccountError('Invalid Google resource.')
      const token = await this.token(service).catch((e: unknown) => { throw new AccountError(safeMessage(e)) })
      const timeout = AbortSignal.timeout(20_000)
      const headers = new Headers({ Authorization: `Bearer ${token.accessToken}`, Accept: 'application/json' })
      if (init.body) headers.set('Content-Type', 'application/json')
      try {
        const response = await this.ports.fetch(url, { ...init, headers, redirect: 'error',
          signal: init.signal ? AbortSignal.any([timeout, init.signal]) : timeout })
        if (response.status === 401) { this.expired.add(service); throw new AccountError(retry) }
        if (response.status === 403) throw new AccountError('Google denied access. Check the API is enabled and sign in again with the listed permissions.')
        if (!response.ok) throw new AccountError(`Google request failed (HTTP ${response.status}). Check the resource and permissions.`)
        if (response.status === 204) return null
        const data: unknown = await response.json()
        const text = JSON.stringify(data)
        if (text.includes(token.accessToken) || (token.refreshToken && text.includes(token.refreshToken))) throw new AccountError('Unsafe Google response withheld.')
        return data
      } catch (e) {
        if (e instanceof AccountError) throw e
        throw new AccountError('Could not confirm the Google request. Check Google before retrying any changes.')
      }
    })
  }
}
