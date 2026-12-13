// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ClientError, ConfigurationError } from '../core/errors.js'
import { isPlainRecord } from '../core/parse.js'
import type { JsonValue } from '../types/toolCalls.js'

const BROWSERBASE_SESSIONS_URL = 'https://api.browserbase.com/v1/sessions'
const BROWSER_USE_SESSIONS_URL = 'https://api.browser-use.com/v1/sessions'
const SENSITIVE_METADATA_KEY = /(api[_-]?key|authorization|bearer|cookie|credential|password|secret|token)/i

export const SUPPORTED_BROWSER_PROVIDERS = Object.freeze(['local', 'camofox', 'browserbase', 'browser_use', 'firecrawl'] as const)
export type BrowserProviderName = (typeof SUPPORTED_BROWSER_PROVIDERS)[number]
export type BrowserProviderSessionKind = 'local' | 'remote' | 'request'
export type BrowserProviderSessionMetadata = Readonly<Record<string, JsonValue>>

export interface BrowserProviderSessionRecord {
  readonly cdp_url_present: boolean
  readonly kind: BrowserProviderSessionKind
  readonly metadata: BrowserProviderSessionMetadata
  readonly provider: BrowserProviderName
  readonly session_id: string
}

export interface BrowserProviderSessionOptions {
  readonly cdpUrl?: string
  readonly kind: BrowserProviderSessionKind
  readonly metadata?: Readonly<Record<string, JsonValue>>
  readonly provider: BrowserProviderName
  readonly sessionId: string
}

export class BrowserProviderSession {
  readonly kind: BrowserProviderSessionKind
  readonly metadata: BrowserProviderSessionMetadata
  readonly provider: BrowserProviderName
  readonly sessionId: string
  #cdpUrl: string | undefined

  constructor(options: BrowserProviderSessionOptions) {
    if (!(SUPPORTED_BROWSER_PROVIDERS as readonly string[]).includes(options.provider)) {
      throw new TypeError('browser provider session must use a supported provider')
    }
    if (!options.sessionId.trim()) throw new TypeError('browser provider session id must not be empty')
    if (options.cdpUrl !== undefined && (typeof options.cdpUrl !== 'string' || !options.cdpUrl.trim())) {
      throw new TypeError('browser provider connection URL must be a non-empty string')
    }
    this.provider = options.provider
    this.sessionId = options.sessionId
    this.kind = options.kind
    this.metadata = copyMetadata(options.metadata ?? {})
    this.#cdpUrl = options.cdpUrl
    Object.freeze(this)
  }

  cdpUrlForHost(): string | undefined { return this.#cdpUrl }

  toRecord(): BrowserProviderSessionRecord {
    return Object.freeze({ provider: this.provider, session_id: this.sessionId, kind: this.kind, metadata: copyMetadata(this.metadata), cdp_url_present: this.#cdpUrl !== undefined })
  }

  toJSON(): BrowserProviderSessionRecord { return this.toRecord() }
}

export interface BrowserProviderOpenOptions { readonly headless?: boolean }
export interface BrowserProvider { readonly name: BrowserProviderName; close(session: BrowserProviderSession): Promise<void>; open(options?: BrowserProviderOpenOptions): Promise<BrowserProviderSession> }
export type BrowserProviderFetcher = (url: string, init: RequestInit) => Promise<Response>
export type BrowserProviderSessionIdFactory = () => string

export interface LocalBrowserHostOpenOptions { readonly headless: boolean }
export interface LocalBrowserHostSession { readonly cdpUrl?: string; readonly id: string }
export interface LocalBrowserHost { closeBrowser(session: LocalBrowserHostSession): Promise<void>; openBrowser(options: LocalBrowserHostOpenOptions): Promise<LocalBrowserHostSession> }
export interface LocalProviderOptions { readonly host?: LocalBrowserHost; readonly idFactory?: BrowserProviderSessionIdFactory }

export class LocalProvider implements BrowserProvider {
  readonly name = 'local' as const
  readonly #host: LocalBrowserHost | undefined
  readonly #idFactory: BrowserProviderSessionIdFactory
  readonly #sessions = new Map<string, LocalBrowserHostSession>()

  constructor(options: LocalProviderOptions = {}) {
    this.#host = options.host
    this.#idFactory = options.idFactory ?? defaultSessionId
  }

  async open(options: BrowserProviderOpenOptions = {}): Promise<BrowserProviderSession> {
    const host = this.#host
    if (!host) throw new ConfigurationError('local.host', 'must be injected before opening a local browser session')
    const sessionId = nextSessionId(this.#idFactory, this.name)
    if (this.#sessions.has(sessionId)) throw new ClientError(this.name, 'session identifier is already active')
    const h = options.headless ?? true
    const hs = await externalCall(this.name, 'browser host could not open a session', () => host.openBrowser({ headless: h }))
    if (typeof hs !== 'object' || hs === null || typeof hs.id !== 'string' || !hs.id.trim()) throw new ClientError(this.name, 'browser host returned an invalid session')
    if (hs.cdpUrl !== undefined && (typeof hs.cdpUrl !== 'string' || !hs.cdpUrl.trim())) throw new ClientError(this.name, 'browser host returned an invalid connection URL')
    this.#sessions.set(sessionId, hs)
    return new BrowserProviderSession({ provider: this.name, sessionId, kind: 'local', metadata: { headless: h }, ...(hs.cdpUrl === undefined ? {} : { cdpUrl: hs.cdpUrl }) })
  }

  async close(session: BrowserProviderSession): Promise<void> {
    if (session.provider !== this.name) return
    const hs = this.#sessions.get(session.sessionId)
    if (!hs) return
    this.#sessions.delete(session.sessionId)
    if (this.#host) await externalCall(this.name, 'browser host could not close the session', () => this.#host!.closeBrowser(hs))
  }
}

export interface CamofoxSpawnRequest { readonly command: readonly string[]; readonly headless: boolean }
export interface CamofoxProcess { close(): Promise<void>; readonly cdpUrl?: string; readonly id: string }
export interface CamofoxSpawner { spawn(request: CamofoxSpawnRequest): Promise<CamofoxProcess> }
export interface CamofoxProviderOptions { readonly command?: readonly string[]; readonly idFactory?: BrowserProviderSessionIdFactory; readonly spawner?: CamofoxSpawner }

export class CamofoxProvider implements BrowserProvider {
  readonly name = 'camofox' as const
  readonly #command: readonly string[] | undefined
  readonly #idFactory: BrowserProviderSessionIdFactory
  readonly #processes = new Map<string, CamofoxProcess>()
  readonly #spawner: CamofoxSpawner | undefined

  constructor(options: CamofoxProviderOptions = {}) {
    if (options.command !== undefined) {
      if (!options.command.length || options.command.some(p => typeof p !== 'string' || !p.trim())) {
        throw new ConfigurationError('camofox.command', 'must contain non-empty command parts')
      }
      this.#command = Object.freeze([...options.command])
    }
    this.#spawner = options.spawner
    this.#idFactory = options.idFactory ?? defaultSessionId
  }

  async open(options: BrowserProviderOpenOptions = {}): Promise<BrowserProviderSession> {
    if (!this.#spawner) throw new ConfigurationError('camofox.spawner', 'must be injected before opening a Camofox session')
    if (!this.#command) throw new ConfigurationError('camofox.command', 'must be explicitly configured before opening a Camofox session')
    const sessionId = nextSessionId(this.#idFactory, this.name)
    if (this.#processes.has(sessionId)) throw new ClientError(this.name, 'session identifier is already active')
    const h = options.headless ?? true
    const proc = await externalCall(this.name, 'Camofox host could not start a session', () => this.#spawner!.spawn({ command: this.#command!, headless: h }))
    if (typeof proc !== 'object' || proc === null || typeof proc.id !== 'string' || !proc.id.trim() || typeof proc.close !== 'function') {
      throw new ClientError('camofox', 'Camofox host returned an invalid process handle')
    }
    if (proc.cdpUrl !== undefined && (typeof proc.cdpUrl !== 'string' || !proc.cdpUrl.trim())) {
      throw new ClientError('camofox', 'Camofox host returned an invalid connection URL')
    }
    this.#processes.set(sessionId, proc)
    return new BrowserProviderSession({ provider: this.name, sessionId, kind: 'local', metadata: { headless: h }, ...(proc.cdpUrl === undefined ? {} : { cdpUrl: proc.cdpUrl }) })
  }

  async close(session: BrowserProviderSession): Promise<void> {
    if (session.provider !== this.name) return
    const proc = this.#processes.get(session.sessionId)
    if (!proc) return
    this.#processes.delete(session.sessionId)
    await externalCall(this.name, 'Camofox host could not close the session', () => proc.close())
  }
}

export interface BrowserbaseProviderConfig { readonly apiKey: string; readonly endpoint?: string; readonly projectId: string }
export interface BrowserbaseProviderOptions { readonly config?: BrowserbaseProviderConfig; readonly fetcher?: BrowserProviderFetcher; readonly idFactory?: BrowserProviderSessionIdFactory }

export class BrowserbaseProvider implements BrowserProvider {
  readonly name = 'browserbase' as const
  readonly #config: BrowserbaseProviderConfig | undefined
  readonly #fetcher: BrowserProviderFetcher | undefined
  readonly #idFactory: BrowserProviderSessionIdFactory
  readonly #remoteSessionIds = new Map<string, string>()

  constructor(options: BrowserbaseProviderOptions = {}) {
    this.#config = options.config; this.#fetcher = options.fetcher; this.#idFactory = options.idFactory ?? defaultSessionId
  }

  async open(_options: BrowserProviderOpenOptions = {}): Promise<BrowserProviderSession> {
    const cfg = requireBrowserbaseConfig(this.#config)
    const fetcher = requiredFetcher(this.#fetcher, this.name)
    const url = httpsEndpoint(cfg.endpoint, BROWSERBASE_SESSIONS_URL, 'browserbase.endpoint')
    return openRemoteSession(this.name, fetcher, url, { 'content-type': 'application/json', 'x-bb-api-key': cfg.apiKey }, { projectId: cfg.projectId }, 'connectUrl', this.#idFactory, this.#remoteSessionIds)
  }

  async close(session: BrowserProviderSession): Promise<void> {
    if (session.provider !== this.name) return
    const remoteId = this.#remoteSessionIds.get(session.sessionId)
    if (remoteId === undefined) return
    const cfg = requireBrowserbaseConfig(this.#config)
    const url = httpsEndpoint(cfg.endpoint, BROWSERBASE_SESSIONS_URL, 'browserbase.endpoint')
    await closeSession(this.name, requiredFetcher(this.#fetcher, this.name), sessionResourceUrl(url, remoteId), { 'content-type': 'application/json', 'x-bb-api-key': cfg.apiKey }, { method: 'POST', body: JSON.stringify({ status: 'REQUEST_RELEASE' }) })
    this.#remoteSessionIds.delete(session.sessionId)
  }
}

export interface BrowserUseProviderConfig { readonly apiKey: string; readonly endpoint?: string }
export interface BrowserUseProviderOptions { readonly config?: BrowserUseProviderConfig; readonly fetcher?: BrowserProviderFetcher; readonly idFactory?: BrowserProviderSessionIdFactory }

export class BrowserUseProvider implements BrowserProvider {
  readonly name = 'browser_use' as const
  readonly #config: BrowserUseProviderConfig | undefined
  readonly #fetcher: BrowserProviderFetcher | undefined
  readonly #idFactory: BrowserProviderSessionIdFactory
  readonly #remoteSessionIds = new Map<string, string>()

  constructor(options: BrowserUseProviderOptions = {}) {
    this.#config = options.config; this.#fetcher = options.fetcher; this.#idFactory = options.idFactory ?? defaultSessionId
  }

  async open(options: BrowserProviderOpenOptions = {}): Promise<BrowserProviderSession> {
    const cfg = requireBrowserUseConfig(this.#config)
    const fetcher = requiredFetcher(this.#fetcher, this.name)
    const url = httpsEndpoint(cfg.endpoint, BROWSER_USE_SESSIONS_URL, 'browser_use.endpoint')
    const h = options.headless ?? true
    return openRemoteSession(this.name, fetcher, url, { authorization: `Bearer ${cfg.apiKey}`, 'content-type': 'application/json' }, { headless: h }, 'cdp_url', this.#idFactory, this.#remoteSessionIds, { headless: h })
  }

  async close(session: BrowserProviderSession): Promise<void> {
    if (session.provider !== this.name) return
    const remoteId = this.#remoteSessionIds.get(session.sessionId)
    if (remoteId === undefined) return
    const cfg = requireBrowserUseConfig(this.#config)
    const url = httpsEndpoint(cfg.endpoint, BROWSER_USE_SESSIONS_URL, 'browser_use.endpoint')
    await closeSession(this.name, requiredFetcher(this.#fetcher, this.name), sessionResourceUrl(url, remoteId), { authorization: `Bearer ${cfg.apiKey}` })
    this.#remoteSessionIds.delete(session.sessionId)
  }
}

export interface FirecrawlProviderConfig { readonly apiKey: string }
export interface FirecrawlProviderOptions { readonly config?: FirecrawlProviderConfig; readonly idFactory?: BrowserProviderSessionIdFactory }

export class FirecrawlProvider implements BrowserProvider {
  readonly name = 'firecrawl' as const
  readonly #config: FirecrawlProviderConfig | undefined
  readonly #idFactory: BrowserProviderSessionIdFactory

  constructor(options: FirecrawlProviderOptions = {}) {
    this.#config = options.config; this.#idFactory = options.idFactory ?? defaultSessionId
  }

  async open(options: BrowserProviderOpenOptions = {}): Promise<BrowserProviderSession> {
    if (!this.#config) throw new ConfigurationError('firecrawl.config', 'must be injected before opening a Firecrawl session')
    requiredConfigString(this.#config.apiKey, 'firecrawl.apiKey')
    return new BrowserProviderSession({ provider: this.name, sessionId: nextSessionId(this.#idFactory, this.name), kind: 'request', metadata: { headless: options.headless ?? true } })
  }

  async close(_session: BrowserProviderSession): Promise<void> {}
}

export class BrowserProviderRegistry {
  readonly #providers = new Map<BrowserProviderName, BrowserProvider>()
  constructor(providers: readonly BrowserProvider[] = []) { for (const p of providers) this.register(p) }
  register(provider: BrowserProvider): void { this.#providers.set(provider.name, provider) }
  get(name: BrowserProviderName): BrowserProvider | undefined { return this.#providers.get(name) }
  names(): readonly BrowserProviderName[] { return Object.freeze(SUPPORTED_BROWSER_PROVIDERS.filter(n => this.#providers.has(n))) }

  async open(name: BrowserProviderName, options: BrowserProviderOpenOptions = {}): Promise<BrowserProviderSession> {
    const p = this.#providers.get(name)
    if (!p) throw new ConfigurationError(`browserProvider.${name}`, 'is not registered')
    const session = await p.open(options)
    if (session.provider !== name) throw new ClientError(name, 'provider returned a session for a different provider')
    return session
  }

  async close(session: BrowserProviderSession): Promise<void> {
    const p = this.#providers.get(session.provider)
    if (!p) throw new ConfigurationError(`browserProvider.${session.provider}`, 'is not registered')
    await p.close(session)
  }
}

export interface BuiltinBrowserProviderOptions {
  readonly browserbase?: BrowserbaseProviderOptions
  readonly browserUse?: BrowserUseProviderOptions
  readonly camofox?: CamofoxProviderOptions
  readonly firecrawl?: FirecrawlProviderOptions
  readonly local?: LocalProviderOptions
}

export const createBrowserProviderRegistry = (options: BuiltinBrowserProviderOptions = {}): BrowserProviderRegistry =>
  new BrowserProviderRegistry([
    new LocalProvider(options.local), new CamofoxProvider(options.camofox),
    new BrowserbaseProvider(options.browserbase), new BrowserUseProvider(options.browserUse), new FirecrawlProvider(options.firecrawl),
  ])

const defaultSessionId = (): string => crypto.randomUUID().replaceAll('-', '')

function nextSessionId(factory: BrowserProviderSessionIdFactory, provider: BrowserProviderName): string {
  const id = factory()
  if (typeof id !== 'string' || !id.trim()) throw new ConfigurationError(`browserProvider.${provider}.idFactory`, 'must return a non-empty session identifier')
  return id
}

function requiredConfigString(value: string, key: string): string {
  if (typeof value !== 'string' || !value.trim()) throw new ConfigurationError(key, 'must be supplied through the injected provider configuration')
  return value
}

function requireBrowserbaseConfig(cfg: BrowserbaseProviderConfig | undefined): BrowserbaseProviderConfig {
  if (!cfg) throw new ConfigurationError('browserbase.config', 'must be injected before opening a Browserbase session')
  return { apiKey: requiredConfigString(cfg.apiKey, 'browserbase.apiKey'), projectId: requiredConfigString(cfg.projectId, 'browserbase.projectId'), ...(cfg.endpoint === undefined ? {} : { endpoint: cfg.endpoint }) }
}

function requireBrowserUseConfig(cfg: BrowserUseProviderConfig | undefined): BrowserUseProviderConfig {
  if (!cfg) throw new ConfigurationError('browser_use.config', 'must be injected before opening a Browser Use session')
  return { apiKey: requiredConfigString(cfg.apiKey, 'browser_use.apiKey'), ...(cfg.endpoint === undefined ? {} : { endpoint: cfg.endpoint }) }
}

function requiredFetcher(fetcher: BrowserProviderFetcher | undefined, provider: BrowserProviderName): BrowserProviderFetcher {
  if (!fetcher) throw new ConfigurationError(`${provider}.fetcher`, 'must be injected before opening a remote browser session')
  return fetcher
}

function httpsEndpoint(value: string | undefined, fallback: string, key: string): string {
  if (value === undefined) return fallback
  if (!value.trim()) throw new ConfigurationError(key, 'must be an absolute HTTPS URL')
  try {
    const parsed = new URL(value)
    if (parsed.protocol !== 'https:' || parsed.username || parsed.password) throw new Error('invalid')
    return parsed.toString()
  } catch { throw new ConfigurationError(key, 'must be an absolute HTTPS URL') }
}

async function openRemoteSession(
  provider: BrowserProviderName, fetcher: BrowserProviderFetcher, url: string,
  headers: Readonly<Record<string, string>>, body: Record<string, JsonValue>, cdpKey: string,
  idFactory: BrowserProviderSessionIdFactory, remoteIds: Map<string, string>, metadata?: Readonly<Record<string, JsonValue>>,
): Promise<BrowserProviderSession> {
  let response: Response
  try { response = await fetcher(url, { method: 'POST', headers, body: JSON.stringify(body) }) } catch { throw new ClientError(provider, 'session request failed') }
  if (!response.ok) throw new ClientError(provider, `session request failed with status ${response.status}`)
  let payload: unknown
  try { payload = await response.json() } catch { throw new ClientError(provider, 'session response was not valid JSON') }
  if (!isPlainRecord(payload)) throw new ClientError(provider, 'session response was not a JSON object')
  const cdpUrl = payload[cdpKey], remoteId = payload.id
  if (typeof cdpUrl !== 'string' || !cdpUrl.trim()) throw new ClientError(provider, 'session response did not include a connection URL')
  if (typeof remoteId !== 'string' || !remoteId.trim()) throw new ClientError(provider, 'session response did not include a provider session identifier required for closure')
  const sessionId = nextSessionId(idFactory, provider)
  remoteIds.set(sessionId, remoteId)
  return new BrowserProviderSession({ provider, sessionId, kind: 'remote', cdpUrl, ...(metadata === undefined ? {} : { metadata }) })
}

const sessionResourceUrl = (sessionsUrl: string, sessionId: string): string =>
  new URL(encodeURIComponent(sessionId), sessionsUrl.endsWith('/') ? sessionsUrl : `${sessionsUrl}/`).toString()

async function closeSession(provider: BrowserProviderName, fetcher: BrowserProviderFetcher, url: string, headers: Readonly<Record<string, string>>, req: Readonly<Pick<RequestInit, 'body' | 'method'>> = { method: 'DELETE' }): Promise<void> {
  let response: Response
  try { response = await fetcher(url, { ...req, headers }) } catch { throw new ClientError(provider, 'session close failed') }
  if (!response.ok) throw new ClientError(provider, `session close failed with status ${response.status}`)
}

async function externalCall<T>(provider: BrowserProviderName, message: string, op: () => Promise<T>): Promise<T> {
  try { return await op() } catch { throw new ClientError(provider, message) }
}

function copyMetadata(metadata: Readonly<Record<string, unknown>>): BrowserProviderSessionMetadata {
  const out: Record<string, JsonValue> = {}
  for (const [k, v] of Object.entries(metadata)) if (!SENSITIVE_METADATA_KEY.test(k)) out[k] = copyJsonValue(v)
  return Object.freeze(out)
}

function copyJsonValue(value: unknown): JsonValue {
  if (value === null || typeof value === 'boolean' || typeof value === 'string') return value
  if (typeof value === 'number') {
    if (Number.isFinite(value)) return value
    throw new TypeError('browser provider session metadata must contain JSON-serializable values')
  }
  if (Array.isArray(value)) return Object.freeze(value.map(copyJsonValue)) as unknown as JsonValue
  if (isPlainRecord(value)) return copyMetadata(value) as JsonValue
  throw new TypeError('browser provider session metadata must contain JSON-serializable values')
}
