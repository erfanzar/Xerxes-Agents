// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { randomBytes } from 'node:crypto'

import { awaitWithAbort, constantTimeEquals, defaultSleep, requestDeadline } from '../auth/oauthFlows.js'
import { connectorSignInPage, signInPage, type ConnectorSignInResult } from '../auth/signInPage.js'
import { isPlainRecord } from '../core/parse.js'
import { checkUrl, checkUrlDns, type DnsLookup } from '../security/urlSafety.js'
import { buildAuthorizeUrl, generatePkcePair, OAuthToken, type OAuthFetch, type OAuthTokenRecord } from './oauth.js'

export interface ConnectorOAuthSpec {
  readonly url: string
  readonly authOrigins?: readonly string[]
  readonly scopes?: readonly string[]
  /** Fixed endpoints and callback port of a client the user registered by hand. Replaces discovery and registration. */
  readonly app?: { readonly authorizeUrl: string; readonly tokenUrl: string; readonly port: number }
}

/** Vault only. The registration belongs to one resource and one exact issuer (including its tenant path). */
export interface ConnectorOAuthGrant {
  readonly token: OAuthTokenRecord
  readonly resource: string
  readonly issuer: string
  readonly tokenUrl: string
  readonly clientId: string
}

/** Shown beside the client name on consent pages. Services load it themselves, so it must be a public address. */
const CLIENT_LOGO_URL = 'https://raw.githubusercontent.com/erfanzar/Xerxes-Agents/main/assets/logo-128.png'

interface Ports { readonly fetch: OAuthFetch; readonly dnsLookup?: DnsLookup; readonly beforeIO?: () => void }
interface BrowserPorts extends Ports {
  readonly open: (url: string) => Promise<void>
  readonly consentTimeoutMs?: number
  readonly signIn?: { name: string; result: Promise<ConnectorSignInResult>; progress(stage: 'consent' | 'exchange'): void }
}
interface Policy {
  readonly resource: string
  readonly origins: ReadonlySet<string>
  readonly scopes?: readonly string[]
  readonly app?: NonNullable<ConnectorOAuthSpec['app']>
}
interface Context extends Policy {
  readonly ports: Ports
  readonly signal: AbortSignal
}
interface Provider {
  readonly issuer: string
  readonly authorizeUrl: string
  readonly tokenUrl: string
  readonly registerUrl: string
  readonly requireIssuer: boolean
  readonly scopes: readonly string[]
  readonly refresh: boolean
}

// Only locally constructed messages leave this module, never a URL, provider body or exception cause.
const signInErrors = {
  network: 'Could not reach the sign-in service. Check your connection and retry.',
  metadata: 'Could not verify the sign-in service for this endpoint. Check for a Xerxes update or try again later.',
  unsupported: 'This service does not support automatic client registration. Check its setup instructions.',
  registration: 'The service did not complete client registration. Try again later.',
  listener: 'Could not start the local sign-in listener. Close any other sign-in windows and retry.',
  browser: 'Could not open your browser. Check your default browser and retry.',
  denied: 'Access was denied. Retry if you want to grant access.',
  callback: 'Could not verify the response from your browser. Start a new sign-in.',
  exchange: 'The service could not complete the sign-in code exchange. Start a new sign-in.',
  timeout: 'Sign-in timed out. Start a new sign-in and keep Xerxes open.',
  cancelled: 'Connector authorization cancelled.',
}
export class ConnectorSignInError extends Error {
  constructor(readonly reason: keyof typeof signInErrors) { super(signInErrors[reason]) }
}

class ConnectorError extends Error {}
function check(ok: unknown, message = 'Invalid connector OAuth response.'): asserts ok {
  if (!ok) throw new ConnectorError(message)
}
function sanitized(error: unknown, signal: AbortSignal): Error {
  if (signal.aborted) return new ConnectorError('Connector authorization cancelled.')
  return error instanceof ConnectorError ? error : new ConnectorError('Connector authorization failed. Check the connection and sign in again.')
}
const visible = (s: unknown): s is string => typeof s === 'string' && s.length <= 16_384 && /^[\x21-\x7e]+$/.test(s)
function scopeList(value: unknown): string[] {
  check(Array.isArray(value) && value.length <= 128 && value.every(s => visible(s) && !/["\\]/.test(s)) && value.join(' ').length <= 4096,
    'Invalid connector OAuth scopes.')
  return [...new Set<string>(value)]
}
function endpoint(value: unknown, origins?: ReadonlySet<string>): URL {
  const invalid = 'Unsafe or unapproved connector OAuth endpoint.'
  check(visible(value) && /^https:\/\//i.test(value) && !/[#\\]/.test(value) && !/^https:\/\/[^/?]*@/i.test(value), invalid)
  const url = new URL(value)
  check(!url.username && !url.password && checkUrl(url.href).allowed && (!origins || origins.has(url.origin)), invalid)
  // Metadata may carry ordinary routing parameters but not credentials or request overrides.
  for (const key of url.searchParams.keys()) {
    check(!/^(?:request|request_uri|response_mode|access_token|refresh_token|client_secret|code|code_verifier|assertion|client_assertion|resource)$/i.test(key), invalid)
  }
  return url
}
function policy(spec: ConnectorOAuthSpec): Policy {
  const url = endpoint(spec.url), origins = new Set([url.origin])
  // Never send endpoint query credentials to an authorization server or browser as a resource indicator.
  check(!url.href.includes('?') && (spec.authOrigins === undefined || Array.isArray(spec.authOrigins)))
  for (const raw of spec.authOrigins ?? []) {
    const pin = endpoint(raw)
    check(raw === pin.origin || raw === `${pin.origin}/`, 'Invalid connector OAuth origin.')
    origins.add(pin.origin)
  }
  const configured = spec.scopes === undefined ? undefined : scopeList(spec.scopes)
  // Linear advertises read AND write as supported. Never infer write permission from that list.
  const scopes = url.origin === 'https://mcp.linear.app' && !configured?.length ? ['read'] : configured
  // URL.href invents a trailing slash for bare origins; keep the exact registered audience (e.g. Stripe).
  const resource = spec.url === url.origin ? url.origin : url.href
  return { resource, origins, ...(scopes === undefined ? {} : { scopes }), ...(spec.app === undefined ? {} : { app: spec.app }) }
}

async function publicHost(ctx: Context, url: string, signal: AbortSignal): Promise<void> {
  signal.throwIfAborted()
  ctx.ports.beforeIO?.()
  const { dnsLookup } = ctx.ports
  const decision = await awaitWithAbort(checkUrlDns(url, dnsLookup ? { dnsLookup } : {}), signal)
  if (!decision.allowed) throw new ConnectorSignInError('network')
  signal.throwIfAborted()
}

const MAX_BYTES = 128 * 1024
async function readObject(response: Response, signal: AbortSignal): Promise<Record<string, unknown>> {
  check(response.ok && response.body && Number(response.headers.get('content-length')) <= MAX_BYTES)
  const reader = response.body.getReader(), decoder = new TextDecoder('utf-8', { fatal: true })
  let bytes = 0, text = ''
  try {
    while (true) {
      const chunk = await awaitWithAbort(reader.read(), signal)
      if (chunk.done) break
      bytes += chunk.value.byteLength
      check(bytes <= MAX_BYTES)
      text += decoder.decode(chunk.value, { stream: true })
    }
  } finally { reader.releaseLock() }
  const data: unknown = JSON.parse(text + decoder.decode())
  check(isPlainRecord(data) && !('error' in data))
  return data
}

// One guarded transport for discovery, registration and both token grants. Bound DNS, headers and
// streamed (possibly decompressed) bytes together. Never follow redirects, even within the allow-list.
async function request<T>(ctx: Context, url: string, init: RequestInit, consume: (response: Response, signal: AbortSignal) => Promise<T>): Promise<T> {
  const deadline = requestDeadline(15_000, 'Connector OAuth', ctx.signal), { signal } = deadline
  let response: Response | undefined
  try {
    const target = endpoint(url, ctx.origins).href
    await publicHost(ctx, target, signal)
    signal.throwIfAborted()
    ctx.ports.beforeIO?.()
    try { response = await awaitWithAbort(ctx.ports.fetch(target, { ...init, credentials: 'omit', redirect: 'error', signal }), signal) }
    catch { throw new ConnectorSignInError('network') }
    check(!response.redirected && (!response.url || response.url === target) && (response.status < 300 || response.status >= 400))
    const result = await consume(response, signal)
    signal.throwIfAborted()
    return result
  } catch (error) {
    if (signal.aborted && !ctx.signal.aborted) throw new ConnectorSignInError('timeout')
    throw error
  } finally {
    deadline.dispose()
    void response?.body?.cancel().catch(() => { /* response already closed */ })
  }
}

// Split HTTP auth challenges at commas outside quoted strings. A Basic realm or quoted description
// containing "resource_metadata=" is not a Bearer parameter. Reject duplicate security parameters.
function bearer(header: string): { metadata?: string; scope?: string } {
  check(header.length <= 16_384)
  const result: { metadata?: string; scope?: string } = {}
  let start = 0, quoted = false, inBearer = false
  for (let i = 0; i <= header.length; i++) {
    if (quoted && header[i] === '\\') { i++; continue }
    if (header[i] === '"') quoted = !quoted
    if (quoted || (i < header.length && header[i] !== ',')) continue
    let field = header.slice(start, i).trim()
    start = i + 1
    const scheme = /^([^\s=]+)(?:\s+|$)/.exec(field)
    if (scheme && !field.slice(scheme[0].length).startsWith('=')) {
      inBearer = scheme[1]?.toLowerCase() === 'bearer'
      field = field.slice(scheme[0].length)
    }
    if (!inBearer) continue
    const param = /^(resource_metadata|scope)\s*=\s*(?:"((?:[^"\\]|\\.)*)"|([^\s"]+))$/i.exec(field)
    if (!param) continue
    const key = param[1]?.toLowerCase() === 'scope' ? 'scope' : 'metadata'
    check(result[key] === undefined)
    result[key] = param[2]?.replace(/\\(.)/g, '$1') ?? param[3] ?? ''
  }
  check(!quoted)
  return result
}

async function metadata(ctx: Context, locations: string[]): Promise<Record<string, unknown>> {
  for (const url of new Set(locations)) {
    const data = await request(ctx, url, { method: 'GET', headers: { Accept: 'application/json' } }, async (response, signal) => {
      if (response.status === 404 || response.status === 405) return undefined
      return readObject(response, signal)
    })
    if (data) return data
  }
  throw new ConnectorError('Connector OAuth discovery is unavailable.')
}

async function discover(ctx: Context, savedIssuer?: string): Promise<Provider> {
  if (ctx.app) {
    const { origin } = new URL(ctx.resource)
    return {
      issuer: origin, scopes: ctx.scopes ?? [], requireIssuer: false, registerUrl: '', refresh: true,
      authorizeUrl: endpoint(ctx.app.authorizeUrl, ctx.origins).href, tokenUrl: endpoint(ctx.app.tokenUrl, ctx.origins).href,
    }
  }
  // Only an anonymous, bodyless GET for the challenge. Never initialize MCP or replay a tool call.
  const challenge = await request(ctx, ctx.resource, { method: 'GET', headers: { Accept: 'text/event-stream' } }, async response =>
    bearer(response.status === 401 ? response.headers.get('www-authenticate') ?? '' : ''))
  const url = new URL(ctx.resource), root = `${url.origin}/.well-known/oauth-protected-resource`
  const specific = root + url.pathname.replace(/\/$/, '')
  let prm = await metadata(ctx, challenge.metadata !== undefined ? [challenge.metadata] : [specific, root])
  // A generic Linear challenge can point to the origin's own document. It cannot authorize
  // either MCP path. Fetch only that catalog path's document, then enforce the same exact match.
  if (challenge.metadata === root && prm.resource === url.origin && url.origin === 'https://mcp.linear.app' &&
      (url.pathname === '/mcp' || url.pathname === '/mcp/readonly')) prm = await metadata(ctx, [specific])
  check(prm.resource === ctx.resource || (url.pathname === '/' && prm.resource === url.origin), 'Connector OAuth resource mismatch.')
  check(Array.isArray(prm.authorization_servers) && prm.authorization_servers.every(visible))
  const issuer: unknown = prm.authorization_servers.find(value => {
    const candidate = URL.parse(value)
    return candidate && ctx.origins.has(candidate.origin) && (!savedIssuer || savedIssuer === value)
  })
  check(visible(issuer) && !issuer.includes('?'), 'No approved connector OAuth issuer.')
  const server = endpoint(issuer, ctx.origins), path = server.pathname.replace(/\/$/, '')
  const as = await metadata(ctx, [
    `${server.origin}/.well-known/oauth-authorization-server${path}`,
    `${server.origin}/.well-known/openid-configuration${path}`,
    `${server.origin}${path}/.well-known/openid-configuration`,
  ])
  check(as.issuer === issuer, 'Connector OAuth issuer mismatch.')
  check(Array.isArray(as.code_challenge_methods_supported) && as.code_challenge_methods_supported.includes('S256'), 'Connector OAuth requires S256 PKCE.')
  for (const [options, required] of [[as.response_types_supported, 'code'], [as.grant_types_supported, 'authorization_code'],
    [as.token_endpoint_auth_methods_supported, 'none'], [as.response_modes_supported, 'query']] as const) {
    check(options === undefined || (Array.isArray(options) && options.includes(required)), 'Connector does not support native public clients.')
  }
  check(as.authorization_response_iss_parameter_supported === undefined || typeof as.authorization_response_iss_parameter_supported === 'boolean')
  if (!as.registration_endpoint) throw new ConnectorSignInError('unsupported')
  const scopes = ctx.scopes ?? scopeList(challenge.scope?.split(' ') ?? prm.scopes_supported ?? [])
  return {
    issuer, scopes, requireIssuer: as.authorization_response_iss_parameter_supported === true,
    authorizeUrl: endpoint(as.authorization_endpoint, ctx.origins).href,
    registerUrl: endpoint(as.registration_endpoint, ctx.origins).href,
    tokenUrl: endpoint(as.token_endpoint, ctx.origins).href,
    refresh: !Array.isArray(as.grant_types_supported) || as.grant_types_supported.includes('refresh_token'),
  }
}

async function register(ctx: Context, provider: Provider, redirectUri: string): Promise<string> {
  const data = await request(ctx, provider.registerUrl, {
    method: 'POST', headers: { Accept: 'application/json', 'Content-Type': 'application/json' },
    body: JSON.stringify({
      client_name: 'Xerxes', logo_uri: CLIENT_LOGO_URL, application_type: 'native', token_endpoint_auth_method: 'none',
      redirect_uris: [redirectUri], response_types: ['code'], grant_types: provider.refresh ? ['authorization_code', 'refresh_token'] : ['authorization_code'],
      ...(provider.scopes.length ? { scope: provider.scopes.join(' ') } : {}),
    }),
  }, async (response, signal) => {
    check(response.ok, 'Connector rejected native client registration.')
    return readObject(response, signal)
  })
  check(visible(data.client_id) && (data.token_endpoint_auth_method === undefined || data.token_endpoint_auth_method === 'none') &&
    (data.redirect_uris === undefined || (Array.isArray(data.redirect_uris) && data.redirect_uris.length === 1 && data.redirect_uris[0] === redirectUri)),
    'Connector rejected native client registration.')
  return data.client_id
}

async function consent(ctx: Context, provider: Provider, ports: BrowserPorts, appId?: string) {
  ctx.signal.throwIfAborted()
  ports.beforeIO?.()
  const state = randomBytes(32).toString('base64url'), pair = generatePkcePair()
  const result = Promise.withResolvers<string>()
  const name = ports.signIn?.name ?? 'Connector'
  // A client registered by hand has one fixed callback, and Slack only accepts the name localhost there.
  // The listener still binds IPv4 loopback alone, and PKCE makes a code useless to any other local process.
  const host = ctx.app ? 'localhost' : '127.0.0.1'
  let consumed = false
  const server = Bun.serve({
    hostname: '127.0.0.1', port: ctx.app?.port ?? 0, development: false,
    fetch(request, listener) {
      const page = answer(request, listener)
      // A connector with a fixed port reuses it for the next sign-in. A kept-alive connection would still reach this listener.
      page.headers.set('Connection', 'close')
      return page
    },
  })
  function answer(request: Request, listener: typeof server): Response {
    const url = new URL(request.url), q = url.searchParams
    if (consumed || request.method !== 'GET' || url.pathname !== '/callback' || request.headers.get('host') !== `${host}:${server.port}` ||
        q.getAll('state').length !== 1 || !constantTimeEquals(q.get('state') ?? '', state)) return signInPage(name, 'invalid', 400)
    consumed = true
    const code = q.get('code'), issuers = q.getAll('iss')
    // RFC 9207: compare every supplied issuer verbatim, and require it whenever advertised.
    const verified = issuers.length ? issuers.length === 1 && issuers[0] === provider.issuer : !provider.requireIssuer
    if (!verified || q.has('error') || !visible(code) || q.getAll('code').length !== 1) {
      const denied = verified && !q.has('code') && q.getAll('error').length === 1 && q.get('error') === 'access_denied'
      result.reject(new ConnectorSignInError(denied ? 'denied' : 'callback'))
      return signInPage(name, denied ? 'denied' : 'invalid', 400)
    }
    ports.signIn?.progress('exchange')
    result.resolve(code)
    if (!ports.signIn) return signInPage(name, 'received')
    listener.timeout(request, 35) // Allow the bounded 30-second browser handoff to finish.
    return connectorSignInPage(name, ports.signIn.result)
  }
  const deadline = requestDeadline(ports.consentTimeoutMs ?? 180_000, 'Connector sign-in', ctx.signal)
  try {
    const redirectUri = `http://${host}:${server.port}/callback`
    const clientId = appId ?? await register({ ...ctx, signal: deadline.signal }, provider, redirectUri).catch(error => {
      throw error instanceof ConnectorSignInError ? error : new ConnectorSignInError('registration')
    })
    await publicHost(ctx, provider.authorizeUrl, deadline.signal)
    const url = new URL(buildAuthorizeUrl({ ...provider, clientId, redirectUri }, { state, codeChallenge: pair.challenge }))
    if (!ctx.app) url.searchParams.set('resource', ctx.resource)
    else if (provider.scopes.length) url.searchParams.set('scope', provider.scopes.join(',')) // Slack documents commas, not spaces.
    let launched = false
    const opened = Promise.resolve().then(() => {
      deadline.signal.throwIfAborted()
      ports.beforeIO?.()
      return ports.open(url.href)
    }).then(() => {
      launched = true
      if (!consumed) ports.signIn?.progress('consent')
    }, () => { result.reject(new ConnectorSignInError('browser')) })
    const code = await awaitWithAbort(result.promise, deadline.signal)
    // A verified callback proves launch. Let an in-flight opener deliver immediate detach or
    // cancellation before checking trust again, but never wait indefinitely for the tab to close.
    if (!launched) await awaitWithAbort(Promise.race([opened, defaultSleep(100)]), deadline.signal)
    ports.beforeIO?.()
    return { clientId, fields: { grant_type: 'authorization_code', redirect_uri: redirectUri, code, code_verifier: pair.verifier } }
  } catch (error) {
    if (deadline.signal.aborted) throw new ConnectorSignInError('timeout')
    throw error instanceof ConnectorSignInError ? error : new ConnectorSignInError('network')
  } finally {
    deadline.dispose()
    void server.stop(false)
  }
}

function parseToken(raw: unknown, requested: readonly string[]): OAuthTokenRecord {
  check(isPlainRecord(raw))
  const { access_token, token_type, expires_at, refresh_token } = raw
  // RFC 6750 characters plus ':': Cloudflare's OAuth provider, used by hosted MCP servers, issues `user:grant:secret`.
  check(visible(access_token) && /^[-a-zA-Z0-9._~+/:]+=*$/.test(access_token) && typeof token_type === 'string' && token_type.toLowerCase() === 'bearer')
  check(expires_at === null || (typeof expires_at === 'number' && Number.isFinite(expires_at) && expires_at > 0))
  check(refresh_token === null || visible(refresh_token))
  const scopes = scopeList(raw.scopes)
  check(!requested.length || (scopes.length && scopes.every(s => requested.includes(s))), 'Connector returned unexpected OAuth permissions.')
  return { access_token, token_type, expires_at, refresh_token, scopes }
}

function storedGrant({ resource, origins, scopes }: Policy, raw: unknown): ConnectorOAuthGrant {
  check(isPlainRecord(raw) && raw.resource === resource)
  const { issuer, tokenUrl, clientId } = raw
  check(visible(clientId) && visible(issuer) && !issuer.includes('?') && visible(tokenUrl))
  endpoint(issuer, origins)
  check(endpoint(tokenUrl, origins).href === tokenUrl)
  return { resource, issuer, tokenUrl, clientId, token: parseToken(raw.token, scopes ?? []) }
}

/** Parse decoded vault JSON without network access. Expiry and refresh availability are separate lifecycle decisions. */
export function parseConnectorGrant(spec: ConnectorOAuthSpec, raw: unknown): ConnectorOAuthGrant {
  try { return storedGrant(policy(spec), raw) }
  catch { throw new ConnectorError('Invalid stored connector authorization. Sign in again.') }
}

async function issue(ctx: Context, provider: Provider, clientId: string, fields: Record<string, string>, previous?: OAuthTokenRecord): Promise<ConnectorOAuthGrant> {
  const data = await request(ctx, provider.tokenUrl, {
    method: 'POST', headers: { Accept: 'application/json', 'Content-Type': 'application/x-www-form-urlencoded' },
    body: new URLSearchParams({ ...fields, client_id: clientId, ...(ctx.app ? {} : { resource: ctx.resource }) }).toString(),
  }, readObject)
  check(data.resource === undefined || data.resource === ctx.resource)
  check(typeof data.token_type === 'string' && (data.scope === undefined || typeof data.scope === 'string'))
  const parsed = OAuthToken.fromResponse(data)
  check(!parsed.isExpired(0))
  const requested = previous?.scopes ?? provider.scopes
  let scopes = data.scope === undefined ? requested : scopeList(data.scope.split(ctx.app ? /[\s,]+/ : ' ').filter(Boolean))
  // Slack adds to whatever this user already granted their own app, so more than we asked for is not a surprise there.
  if (ctx.app) scopes = scopes.filter(scope => requested.includes(scope))
  const token = {
    ...parsed.toRecord(), scopes,
    refresh_token: parsed.refreshToken ?? previous?.refresh_token ?? null,
  }
  return { resource: ctx.resource, issuer: provider.issuer, tokenUrl: provider.tokenUrl, clientId, token: parseToken(token, requested) }
}

/** `appId` is the public client ID of the user's own app, required exactly when the connector has one. */
export async function authorizeConnector(spec: ConnectorOAuthSpec, ports: BrowserPorts, signal: AbortSignal, appId?: string): Promise<ConnectorOAuthGrant> {
  let step: 'metadata' | 'listener' | 'exchange' = 'metadata'
  try {
    signal.throwIfAborted()
    check(!!spec.app === visible(appId))
    const ctx = { ...policy(spec), ports, signal }, provider = await discover(ctx)
    step = 'listener'
    const { clientId, fields } = await consent(ctx, provider, ports, appId)
    step = 'exchange'
    return await issue(ctx, provider, clientId, fields)
  } catch (error) {
    if (signal.aborted) throw new ConnectorSignInError('cancelled')
    if (error instanceof ConnectorSignInError) throw error
    throw new ConnectorSignInError(step)
  }
}

export async function refreshConnector(spec: ConnectorOAuthSpec, grant: ConnectorOAuthGrant, ports: Ports, signal: AbortSignal): Promise<ConnectorOAuthGrant> {
  try {
    signal.throwIfAborted()
    const ctx = { ...policy(spec), ports, signal }
    // Check vault input before any I/O. Then independently rediscover the exact issuer and token
    // endpoint: even a valid-looking replacement path on an approved origin must not receive secrets.
    const { issuer, tokenUrl, clientId, token } = storedGrant(ctx, grant)
    check(token.refresh_token, 'Connector access expired. Sign in again.')
    const provider = await discover(ctx, issuer)
    check(provider.refresh && provider.issuer === issuer && provider.tokenUrl === tokenUrl, 'Connector authorization changed. Sign in again.')
    return await issue(ctx, provider, clientId, { grant_type: 'refresh_token', refresh_token: token.refresh_token }, token)
  } catch (error) { throw sanitized(error, signal) }
}
