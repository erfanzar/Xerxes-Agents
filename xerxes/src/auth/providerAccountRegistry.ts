// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { randomUUID } from 'node:crypto'
import { mkdir, readFile, rm, stat, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { ProfileStore, type ProviderProfile } from '../bridge/profiles.js'
import { isMissingFileError } from '../core/atomicFs.js'
import { ConfigurationError } from '../core/errors.js'
import { xerxesHome } from '../daemon/paths.js'
import { AnthropicOAuthSession } from './anthropicOAuth.js'
import { claudeCodeLogin } from './claudeCodeLogin.js'
import { CodexSession, codexAuthHeaders, fetchCodexModelCatalog, importCodexCliTokens } from './codexAuth.js'
import { loginWithChatGpt, openInBrowser } from './codexLogin.js'
import { writeOAuthCredentialFile } from './oauthFlows.js'
import { profileQuota, type ProfileQuota } from './profileUsage.js'
import { CredentialStorage } from './storage.js'
import { fetchClaudeUsage, fetchCodexUsage, type ProviderUsageReport, type UsageRequestOptions } from './usage.js'

export type OAuthAccountKind = 'claude' | 'codex' | 'claude-code'
export type ProviderAccountKind = OAuthAccountKind | 'api_key'
export interface ProviderAccountMetadata { readonly id: string; readonly kind: OAuthAccountKind; readonly label: string; readonly profileName: string; readonly createdAt: string }
export interface ProviderAccountSummary extends Omit<ProviderAccountMetadata, 'kind'> { readonly kind: ProviderAccountKind; readonly provider: string; readonly model: string }
export interface OAuthSyncPayload { readonly kind: OAuthAccountKind; readonly accountId: string; readonly label: string; readonly profile: ProviderProfile; readonly credential: unknown }
export interface ApiKeySyncPayload { readonly kind: 'api_key'; readonly profile: ProviderProfile }
export type ProviderSyncPayload = OAuthSyncPayload | ApiKeySyncPayload
export interface ProviderAccountRegistryOptions { readonly codexModels?: (accountId: string) => Promise<readonly string[]> }
interface RegistryDocument { readonly accounts: readonly ProviderAccountMetadata[] }

const CODEX_BASE_URL = 'https://chatgpt.com/backend-api/codex', CODEX_FALLBACK_MODEL = 'gpt-6.1-sol'
const LEGACY_CODEX_MODEL = 'gpt-5.6-codex', LEGACY_CLAUDE_MODEL = 'claude-sonnet-4-5'
const BLOCKED_CLAUDE_ENV = new Set(['CLAUDE_CODE_OAUTH_TOKEN', 'CLAUDE_CODE_USE_BEDROCK', 'CLAUDE_CODE_USE_VERTEX'])
const apiAccountSummary = (p: ProviderProfile): ProviderAccountSummary => ({ id: `api:${p.name}`, kind: 'api_key', label: p.name, profileName: p.name, createdAt: '', provider: p.provider, model: p.model })
const defaultBase = (kind: OAuthAccountKind) => kind === 'codex'
  ? { provider: 'openai-codex', baseUrl: CODEX_BASE_URL, model: CODEX_FALLBACK_MODEL }
  : { provider: 'claude-code', baseUrl: 'https://api.anthropic.com', model: 'claude-code/sonnet' }

const registryLocks = new Map<string, Promise<unknown>>()
function withRegistryLock<T>(key: string, work: () => Promise<T>): Promise<T> {
  const current = (registryLocks.get(key) ?? Promise.resolve()).catch(() => undefined).then(work)
  registryLocks.set(key, current)
  void current.catch(() => undefined).finally(() => { if (registryLocks.get(key) === current) registryLocks.delete(key) })
  return current
}

function uniqueProfileName(store: ProfileStore, kind: OAuthAccountKind, label: string): string {
  const base = `${kind}-${label}`
  let name = base, suffix = 2
  while (store.get(name)) name = `${base}-${suffix++}`
  return name
}

export class ProviderAccountRegistry {
  constructor(
    private readonly root = join(xerxesHome(), 'provider-accounts'),
    private readonly profilesFile = join(xerxesHome(), 'profiles.json'),
    private readonly environment: Readonly<Record<string, string | undefined>> = process.env,
    private readonly options: ProviderAccountRegistryOptions = {},
  ) {}

  private async liveCodexModel(id: string): Promise<string | undefined> {
    try {
      if (this.options.codexModels) return (await this.options.codexModels(id))[0]
      const signal = AbortSignal.timeout(10_000)
      return (await fetchCodexModelCatalog(await this.sessionOptions(id).codexSession.credential(signal), { baseUrl: CODEX_BASE_URL, signal }))[0]?.id
    } catch { return undefined }
  }

  private async repairLegacyDefaults(account: ProviderAccountMetadata, linked: ProviderProfile, store: ProfileStore): Promise<void> {
    if (linked.oauth_account_id !== account.id || linked.api_key.trim()) return
    if (account.kind === 'claude' && linked.provider === 'anthropic') {
      store.updateConnection(account.profileName, { provider: 'claude-code', ...(linked.model === LEGACY_CLAUDE_MODEL ? { model: 'claude-code/sonnet' } : {}) })
    } else if (account.kind === 'codex' && linked.model === LEGACY_CODEX_MODEL) {
      const model = await this.liveCodexModel(account.id)
      if (model) store.updateConnection(account.profileName, { model })
    }
  }

  private directory(id: string): string { if (!/^[a-f0-9-]{36}$/.test(id)) throw new Error('Invalid provider account id'); return join(this.root, id) }
  private pendingPath(id: string): string { this.directory(id); return join(this.root, 'pending', `${id}.json`) }
  private saveDocument(document: RegistryDocument): Promise<void> { return writeOAuthCredentialFile(join(this.root, 'accounts.json'), document) }

  private async document(): Promise<RegistryDocument> {
    try { const v = JSON.parse(await readFile(join(this.root, 'accounts.json'), 'utf8')) as RegistryDocument; return { accounts: Array.isArray(v.accounts) ? v.accounts : [] } }
    catch (e) { if (isMissingFileError(e)) return { accounts: [] }; throw e }
  }

  private async metadata(id: string): Promise<ProviderAccountMetadata> {
    const account = (await this.accounts()).find(r => r.id === id)
    if (!account) throw new Error('Provider account not found')
    return account
  }

  private async accounts(): Promise<readonly ProviderAccountMetadata[]> {
    const owners = new Map(new ProfileStore(this.profilesFile).list().map(p => [p.name, p.oauth_account_id]))
    const byProfile = new Map<string, ProviderAccountMetadata>()
    for (const row of (await this.document()).accounts) {
      const cur = byProfile.get(row.profileName)
      if (!cur) { byProfile.set(row.profileName, row); continue }
      const owner = owners.get(row.profileName)
      byProfile.set(row.profileName, cur.id === owner ? cur : row.id === owner ? row : Date.parse(row.createdAt) > Date.parse(cur.createdAt) ? row : cur)
    }
    return [...byProfile.values()]
  }

  private async readSavedCredential(kind: OAuthAccountKind, dir: string): Promise<unknown> {
    return kind === 'codex' ? (await importCodexCliTokens({ CODEX_HOME: join(dir, '.codex') }, dir))?.toRecord() : await new AnthropicOAuthSession({ xerxesHome: dir }).stored()
  }

  private async relinkMissingProfile(account: ProviderAccountMetadata, store: ProfileStore): Promise<void> {
    const dir = this.directory(account.id)
    const credPath = account.kind === 'codex' ? join(dir, '.codex', 'auth.json') : join(dir, 'auth', 'anthropic-oauth.json')
    if (!await stat(credPath).then(i => i.isFile(), () => false)) return
    const defaults = defaultBase(account.kind), live = account.kind === 'codex' ? await this.liveCodexModel(account.id) : undefined
    store.save({ name: account.profileName, apiKey: '', model: live ?? defaults.model, provider: defaults.provider, baseUrl: defaults.baseUrl, setActive: false, oauthAccountId: account.id })
  }

  async list(): Promise<readonly ProviderAccountSummary[]> {
    const oauth = await this.accounts(), store = new ProfileStore(this.profilesFile)
    for (const a of oauth) { const linked = store.get(a.profileName); if (!linked) await this.relinkMissingProfile(a, store); else await this.repairLegacyDefaults(a, linked, store) }
    const profiles = store.list(), result: ProviderAccountSummary[] = []
    for (const a of oauth) { const p = profiles.find(r => r.name === a.profileName); if (p) result.push({ ...a, provider: p.provider, model: p.model }) }
    for (const p of profiles) if (!p.oauth_account_id && p.api_key.trim()) result.push(apiAccountSummary(p))
    return result
  }

  async createGemini(label: string, apiKey: string, model: string): Promise<ProviderAccountSummary> {
    if (typeof label !== 'string' || !label.trim() || label.trim().length > 80 || /[\x00-\x1f\x7f/\\]/.test(label)) throw new Error('A valid Gemini account label is required')
    if (typeof apiKey !== 'string' || !apiKey.trim() || apiKey.length > 32768 || /[^\x21-\x7e]/.test(apiKey.trim())) throw new Error('A valid Gemini API key is required')
    if (typeof model !== 'string' || model.length > 512 || !/^(?:models\/)?gemini-[A-Za-z0-9._-]+$/.test(model.trim())) throw new Error('A Gemini model id is required')
    const profiles = new ProfileStore(this.profilesFile), name = `gemini-${label.trim()}`
    if (profiles.list().some(p => p.name.toLowerCase() === name.toLowerCase())) throw new Error('A profile with this Gemini account name already exists; choose a different label')
    try {
      return apiAccountSummary(profiles.save({ name, provider: 'gemini', baseUrl: 'https://generativelanguage.googleapis.com/v1beta', apiKey: apiKey.trim(), model: model.trim(), isolatedAuth: true, setActive: false }))
    } catch { throw new Error('Could not save Gemini account; check local profile storage') }
  }

  private apiProfile(id: string): ProviderProfile {
    const name = id.slice(4), profile = new ProfileStore(this.profilesFile).get(name)
    if (!name || !profile || profile.name !== name) throw new Error('Provider profile not found')
    if (profile.oauth_account_id || !profile.api_key.trim()) throw new Error('This account has no dedicated API key')
    return profile
  }

  private newAccount(kind: OAuthAccountKind, label: string): ProviderAccountMetadata {
    const clean = label.trim()
    if (!clean || clean.length > 80 || /[\x00-\x1f\x7f/\\]/.test(clean)) throw new Error('Account label is required')
    return { id: randomUUID(), kind, label: clean, profileName: uniqueProfileName(new ProfileStore(this.profilesFile), kind, clean), createdAt: new Date().toISOString() }
  }

  private async register(account: ProviderAccountMetadata, model?: string): Promise<ProviderAccountMetadata> {
    return withRegistryLock(this.root, async () => {
      const doc = await this.document(), store = new ProfileStore(this.profilesFile)
      const registered = store.get(account.profileName) ? { ...account, profileName: uniqueProfileName(store, account.kind, account.label) } : account
      const d = defaultBase(registered.kind)
      store.save({ name: registered.profileName, apiKey: '', model: model ?? d.model, provider: d.provider, baseUrl: d.baseUrl, setActive: false, oauthAccountId: registered.id })
      try { await this.saveDocument({ accounts: [...doc.accounts.filter(r => r.id !== registered.id && r.profileName !== registered.profileName), registered] }) }
      catch (e) { new ProfileStore(this.profilesFile).delete(registered.profileName); throw e }
      await mkdir(this.directory(registered.id), { recursive: true, mode: 0o700 })
      return registered
    })
  }

  private async pending(id: string): Promise<ProviderAccountMetadata | undefined> {
    try { return JSON.parse(await readFile(this.pendingPath(id), 'utf8')) as ProviderAccountMetadata }
    catch (e) { if (isMissingFileError(e)) return undefined; throw e }
  }

  async prepare(kind: OAuthAccountKind, label: string): Promise<ProviderAccountMetadata> {
    const account = this.newAccount(kind, label)
    await mkdir(this.directory(account.id), { recursive: true, mode: 0o700 })
    try {
      await mkdir(join(this.root, 'pending'), { recursive: true, mode: 0o700 })
      await writeFile(this.pendingPath(account.id), `${JSON.stringify(account, null, 2)}\n`, { mode: 0o600, flag: 'wx' })
    } catch (e) { await rm(this.directory(account.id), { recursive: true, force: true }); throw e }
    return account
  }

  async finishLogin(id: string): Promise<ProviderAccountMetadata> {
    const account = await this.pending(id)
    if (!account) return this.metadata(id)
    if (!await this.readSavedCredential(account.kind, this.directory(id))) throw new Error('Provider account has no saved credential')
    const registered = await this.register(account, account.kind === 'codex' ? await this.liveCodexModel(id) : undefined)
    await rm(this.pendingPath(id), { force: true })
    return registered
  }

  async discard(id: string): Promise<void> {
    if (!await this.pending(id)) return
    await rm(this.directory(id), { recursive: true, force: true }); await rm(this.pendingPath(id), { force: true })
  }

  async create(kind: OAuthAccountKind, label: string): Promise<ProviderAccountMetadata> { return this.register(this.newAccount(kind, label)) }

  async login(id: string, openUrl: (url: string) => void = openInBrowser, onAuthorizationUrl: (url: string) => void = () => {}): Promise<ProviderAccountMetadata> {
    const pending = await this.pending(id), account = pending ?? await this.metadata(id), dir = this.directory(id)
    if (account.kind === 'codex') {
      const { token } = await loginWithChatGpt({ openUrl, onAuthorizationUrl })
      await new CodexSession({ storage: new CredentialStorage(join(dir, 'credentials')), environment: { CODEX_HOME: join(dir, '.codex') }, homeDirectory: dir }).store(token)
      await writeOAuthCredentialFile(join(dir, '.codex', 'auth.json'), { tokens: token.toRecord() })
    } else await new AnthropicOAuthSession({ xerxesHome: dir }).login({ openUrl, onAuthorizationUrl })
    return pending ? this.finishLogin(id) : account
  }

  sessionOptions(id: string): { codexSession: CodexSession; anthropicOAuthSession: AnthropicOAuthSession; claudeEnvironment: Record<string, string>; isolatedAuth: true } {
    const dir = this.directory(id), claudeEnvironment: Record<string, string> = {}
    for (const [k, v] of Object.entries(this.environment)) if (v !== undefined && !k.startsWith('ANTHROPIC_') && !BLOCKED_CLAUDE_ENV.has(k)) claudeEnvironment[k] = v
    claudeEnvironment.CLAUDE_CONFIG_DIR = dir
    return {
      codexSession: new CodexSession({ storage: new CredentialStorage(join(dir, 'credentials')), environment: { CODEX_HOME: join(dir, '.codex') }, homeDirectory: dir }),
      anthropicOAuthSession: new AnthropicOAuthSession({ xerxesHome: dir, environment: {} }),
      claudeEnvironment, isolatedAuth: true,
    }
  }

  async usage(id: string): Promise<ProfileQuota | ProviderUsageReport> {
    if (id.startsWith('api:')) {
      const p = this.apiProfile(id)
      return p.provider === 'gemini' ? { status: 'unknown', remaining_tokens: null, reason: 'Gemini API-key quotas are unsupported. Recorded consumption is not remaining quota or a provider balance.' } : profileQuota(p)
    }
    return this.subscriptionUsage(id)
  }

  async subscriptionUsage(id: string, options: UsageRequestOptions = {}): Promise<ProviderUsageReport> {
    options.signal?.throwIfAborted()
    const account = await this.metadata(id), sessions = this.sessionOptions(id), request: UsageRequestOptions = { ...options, environment: {} }
    const signedOut = (e: unknown): never => {
      if (e instanceof ConfigurationError) throw new ConfigurationError('provider_account', `${account.label} has no saved sign-in. Sign in to this account again from Account Center.`)
      throw e
    }
    if (account.kind === 'codex') return fetchCodexUsage(codexAuthHeaders(await sessions.codexSession.credential(options.signal).catch(signedOut)), request)
    if (account.kind === 'claude-code' && !await sessions.anthropicOAuthSession.stored()) {
      return fetchClaudeUsage((await claudeCodeLogin({ environment: { CLAUDE_CONFIG_DIR: this.directory(id) }, readKeychain: async () => undefined }).catch(signedOut)).accessToken, request)
    }
    return fetchClaudeUsage((await sessions.anthropicOAuthSession.credential(options.signal).catch(signedOut)).access, request)
  }

  async syncPayload(id: string): Promise<ProviderSyncPayload> {
    if (id.startsWith('api:')) return { kind: 'api_key', profile: this.apiProfile(id) }
    const account = await this.metadata(id), profile = new ProfileStore(this.profilesFile).get(account.profileName)
    if (!profile) throw new Error('Linked provider profile not found')
    const credential = await this.readSavedCredential(account.kind, this.directory(id))
    if (!credential) throw new Error('Provider account has no saved credential')
    return { kind: account.kind, accountId: id, label: account.label, profile, credential }
  }

  async remove(id: string): Promise<void> {
    if (id.startsWith('api:')) {
      const p = this.apiProfile(id)
      if (p.provider !== 'gemini') throw new Error('Delete other API-key profiles from their profile editor')
      try { if (!new ProfileStore(this.profilesFile).delete(p.name)) throw new Error('Provider profile not found') }
      catch { throw new Error('Could not remove Gemini account; check local profile storage') }
      return
    }
    await withRegistryLock(this.root, async () => {
      const account = await this.metadata(id)
      new ProfileStore(this.profilesFile).delete(account.profileName)
      await rm(this.directory(id), { recursive: true, force: true })
      await this.saveDocument({ accounts: (await this.document()).accounts.filter(r => r.id !== id) })
    })
  }
}
