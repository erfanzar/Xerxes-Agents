// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { spawn } from 'node:child_process'
import { randomUUID } from 'node:crypto'
import { access, constants, readFile } from 'node:fs/promises'
import { homedir } from 'node:os'
import { join } from 'node:path'

import { loadAgyRuntimeEnv } from '../../auth/agyRuntimeEnv.js'
import type { ProviderAccountRegistry } from '../../auth/providerAccountRegistry.js'
import { isRecord } from '../../core/parse.js'
import { cliSearchDirectories } from './localProviderSetup.js'
import type { RemoteTarget } from './remote.js'
import { runSshSecretScript, type SecretProcessSpawner } from './remoteCredentials.js'

export type AgyCredentialMode = 'adc' | 'gemini_api_key' | 'keyring'
export type AgyTransferMode = Exclude<AgyCredentialMode, 'keyring'>
export interface AgyCredentialSourceStatus {
  readonly mode: AgyCredentialMode; readonly label: string; readonly available: boolean
  readonly detail: string; readonly headlessSafe: boolean; readonly transferable: boolean; readonly accountId?: string
}
export interface AgyLocalStatus {
  readonly agyInstalled: boolean; readonly sources: readonly AgyCredentialSourceStatus[]
  readonly recommendedMode: AgyTransferMode | null; readonly canSync: boolean
  readonly destination: string | null; readonly syncedDestination: string | null; readonly syncedMode: AgyTransferMode | null
}
export interface AgyAdcSyncPayload { readonly kind: 'agy'; readonly mode: 'adc'; readonly adc: Record<string, unknown>; readonly quotaProject?: string; readonly location?: string }
export interface AgyGeminiApiKeySyncPayload { readonly kind: 'agy'; readonly mode: 'gemini_api_key'; readonly apiKey: string; readonly baseUrl?: string }
export type AgyRemoteSyncPayload = AgyAdcSyncPayload | AgyGeminiApiKeySyncPayload
export interface AgyInspectOptions {
  readonly home?: string; readonly env?: Readonly<Record<string, string | undefined>>
  readonly registry?: Pick<ProviderAccountRegistry, 'list' | 'syncPayload'>; readonly hasKeyringEntry?: () => Promise<boolean>
}
interface AgySyncReview { readonly id: string; readonly mode: AgyTransferMode; readonly accountId?: string; readonly target: string; readonly expiresAt: number }

const MAX_ADC_BYTES = 128_000, MAX_TOOL_OUTPUT_BYTES = 16_384
const cleanShortString = (v: unknown, max = 256): string | undefined => {
  if (typeof v !== 'string') return undefined
  const t = v.trim(); return t && t.length <= max && !/[\0\r\n]/.test(t) ? t : undefined
}
const canAccess = (path: string, mode: number): Promise<boolean> => access(path, mode).then(() => true, () => false)
const readJsonFile = async (path: string): Promise<Record<string, unknown> | undefined> => {
  try { const p: unknown = JSON.parse(await readFile(path, 'utf8')); return isRecord(p) ? p : undefined } catch { return undefined }
}

async function findAgyBinary(env: Readonly<Record<string, string | undefined>>, home: string): Promise<boolean> {
  for (const dir of [...(env.PATH ?? '').split(':').filter(Boolean), ...cliSearchDirectories(home)]) {
    if (await canAccess(join(dir, 'agy'), constants.X_OK)) return true
  }
  return false
}

export const adcCredentialsPath = (home = homedir()): string => join(home, '.config', 'gcloud', 'application_default_credentials.json')
export const agyOauthTokenPath = (home = homedir()): string => join(home, '.gemini', 'antigravity-cli', 'antigravity-oauth-token')
export const isAgyTransferMode = (value: unknown): value is AgyTransferMode => value === 'adc' || value === 'gemini_api_key'

function runTool(binary: string, args: readonly string[], timeoutMs = 4000): Promise<{ code: number; stdout: string }> {
  return new Promise(resolve => {
    let stdout = '', settled = false
    const child = spawn(binary, [...args], { stdio: ['ignore', 'pipe', 'ignore'] })
    const finish = (code: number) => { if (!settled) { settled = true; clearTimeout(timer); resolve({ code, stdout }) } }
    const timer = setTimeout(() => { child.kill('SIGKILL'); finish(-1) }, timeoutMs); timer.unref?.()
    child.stdout?.on('data', chunk => { if (stdout.length < MAX_TOOL_OUTPUT_BYTES) stdout += String(chunk) })
    child.once('error', () => finish(-1)); child.once('close', code => finish(code ?? -1))
  })
}

async function defaultHasKeyringEntry(): Promise<boolean> {
  if (process.platform === 'darwin') return (await runTool('/usr/bin/security', ['find-generic-password', '-s', 'gemini', '-a', 'antigravity'])).code === 0
  if (process.platform === 'linux' && process.env.DBUS_SESSION_BUS_ADDRESS) {
    const res = await runTool('gdbus', ['call', '--session', '--dest', 'org.freedesktop.secrets', '--object-path', '/org/freedesktop/secrets', '--method', 'org.freedesktop.Secret.Service.SearchItems', "{'service': 'gemini', 'account': 'antigravity'}"])
    return res.code === 0 && res.stdout.includes('/org/freedesktop/secrets/')
  }
  return false
}

/** Inspect local `agy` credential sources; returns strictly secret-free metadata. */
export async function inspectLocalAgyCredentials(
  options: AgyInspectOptions = {},
  context: { readonly destination?: string | null; readonly syncedDestination?: string | null; readonly syncedMode?: AgyTransferMode | null } = {},
): Promise<AgyLocalStatus> {
  const home = options.home ?? homedir(), env = options.env ?? process.env
  const [agyInstalled, adcDoc, runtimeEnv, accounts, keyringInOs, fileOauthPresent] = await Promise.all([
    findAgyBinary(env, home), readJsonFile(adcCredentialsPath(home)), loadAgyRuntimeEnv(home),
    options.registry ? options.registry.list().catch(() => []) : Promise.resolve([]),
    (options.hasKeyringEntry ?? defaultHasKeyringEntry)().catch(() => false),
    canAccess(agyOauthTokenPath(home), constants.R_OK).catch(() => false),
  ])
  const subscriptionPresent = keyringInOs || fileOauthPresent
  const adcType = adcDoc ? cleanShortString(adcDoc.type, 64) : undefined, adcProject = adcDoc ? cleanShortString(adcDoc.quota_project_id, 128) : undefined
  const adcAvailable = Boolean(adcDoc && adcType), geminiAccount = accounts.find(a => a.provider === 'gemini')
  const envGeminiKeyPresent = Boolean(cleanShortString(env.GEMINI_API_KEY, 4096) || cleanShortString(runtimeEnv.GEMINI_API_KEY, 4096))
  const geminiAvailable = Boolean(geminiAccount || envGeminiKeyPresent), destination = context.destination ?? null
  const sources: AgyCredentialSourceStatus[] = [
    {
      mode: 'keyring', label: 'Gemini Subscription (Antigravity)', available: subscriptionPresent, headlessSafe: false, transferable: false,
      detail: subscriptionPresent
        ? 'Signed in to Antigravity on this computer. This sign-in stays here; on an SSH host, run `agy acp --login` there, or transfer Google Cloud ADC / a Gemini API key (recommended for headless and third-party harness use).'
        : 'Not signed in locally yet. Run `agy acp --login` in a terminal, or configure Google Cloud ADC / a Gemini API key (recommended for headless and third-party harness use).',
    },
    {
      mode: 'adc', label: 'Google Cloud ADC', available: adcAvailable, headlessSafe: true, transferable: true,
      detail: adcAvailable
        ? `Local Application Default Credentials (${adcType}${adcProject ? ` · ${adcProject}` : ''}). Works on headless Linux SSH hosts.`
        : 'Not found at ~/.config/gcloud/application_default_credentials.json. Run `gcloud auth application-default login` to enable headless ADC.',
    },
    {
      mode: 'gemini_api_key', label: 'Gemini API key', available: geminiAvailable, headlessSafe: true, transferable: true,
      detail: geminiAccount ? `Uses saved Gemini account "${geminiAccount.label}" for headless agy sessions (modelProvider: gemini).`
        : envGeminiKeyPresent ? 'Uses local GEMINI_API_KEY for headless agy sessions (modelProvider: gemini).'
        : 'Add a Gemini API-key account above or set GEMINI_API_KEY to transfer key-based agy auth.',
      ...(geminiAccount ? { accountId: geminiAccount.id } : {}),
    },
  ]
  return {
    agyInstalled, sources, recommendedMode: adcAvailable ? 'adc' : geminiAvailable ? 'gemini_api_key' : null,
    canSync: Boolean(destination), destination, syncedDestination: context.syncedDestination ?? null, syncedMode: context.syncedMode ?? null,
  }
}

/** Read a confirmed local transferable `agy` credential bundle (ADC or Gemini API key only). */
export async function readLocalAgyCredentialPayload(mode: AgyTransferMode, options: AgyInspectOptions & { readonly accountId?: string } = {}): Promise<AgyRemoteSyncPayload> {
  const home = options.home ?? homedir(), env = options.env ?? process.env
  if (mode === 'adc') {
    const raw = await readFile(adcCredentialsPath(home), 'utf8')
    if (Buffer.byteLength(raw, 'utf8') > MAX_ADC_BYTES) throw new Error('Local ADC credential file exceeds size limit')
    const parsed: unknown = JSON.parse(raw)
    if (!isRecord(parsed) || typeof parsed.type !== 'string' || !parsed.type.trim()) throw new Error('Local ADC credential file is invalid')
    const runtimeEnv = await loadAgyRuntimeEnv(home)
    const quotaProject = cleanShortString(env.GOOGLE_CLOUD_QUOTA_PROJECT ?? runtimeEnv.GOOGLE_CLOUD_QUOTA_PROJECT ?? parsed.quota_project_id, 128)
    const location = cleanShortString(env.GOOGLE_CLOUD_LOCATION ?? runtimeEnv.GOOGLE_CLOUD_LOCATION, 64)
    return { kind: 'agy', mode: 'adc', adc: parsed, ...(quotaProject ? { quotaProject } : {}), ...(location ? { location } : {}) }
  }
  if (mode === 'gemini_api_key') {
    const runtimeEnv = await loadAgyRuntimeEnv(home), baseUrl = cleanShortString(env.GOOGLE_GEMINI_BASE_URL ?? runtimeEnv.GOOGLE_GEMINI_BASE_URL, 2048)
    let apiKey = ''
    if (options.registry) {
      const accounts = await options.registry.list()
      const picked = options.accountId ? accounts.find(r => r.id === options.accountId && r.provider === 'gemini') : accounts.find(r => r.provider === 'gemini')
      if (picked) { const payload = await options.registry.syncPayload(picked.id); if (payload.profile.api_key.trim()) apiKey = payload.profile.api_key.trim() }
    }
    if (!apiKey) apiKey = cleanShortString(env.GEMINI_API_KEY ?? runtimeEnv.GEMINI_API_KEY, 4096) ?? ''
    if (!apiKey) throw new Error('No local Gemini API key is available to transfer for agy')
    return { kind: 'agy', mode: 'gemini_api_key', apiKey, ...(baseUrl ? { baseUrl } : {}) }
  }
  throw new Error(`Antigravity credential mode "${String(mode)}" cannot be transferred`)
}

/** Static remote receiver script run via `bun -e` over SSH stdin (atomic 0600, never echoes secrets). */
export function remoteAgyReceiverSource(): string {
  return String.raw`
import { mkdir, readFile, rename, rm, writeFile } from 'node:fs/promises'
import { dirname, join } from 'node:path'
const input = await new Response(Bun.stdin.stream()).text()
if (input.length > 262144) throw new Error('agy payload too large')
const value = JSON.parse(input), home = process.env.HOME
if (!value || typeof value !== 'object' || Array.isArray(value) || value.kind !== 'agy') throw new Error('invalid agy payload')
if (!home) throw new Error('missing HOME')
async function atomicJson(file, data) {
  const dir = dirname(file), temp = join(dir, '.xerxes-agy-' + process.pid + '-' + Math.random().toString(16).slice(2) + '.tmp')
  await mkdir(dir, { recursive: true, mode: 0o700 })
  try { await writeFile(temp, JSON.stringify(data, null, 2) + '\n', { mode: 0o600, flag: 'wx' }); await rename(temp, file) }
  catch (e) { await rm(temp, { force: true }).catch(() => undefined); throw e }
}
async function readObj(file) {
  try { const p = JSON.parse(await readFile(file, 'utf8')); return p && typeof p === 'object' && !Array.isArray(p) ? p : {} }
  catch (e) { if (e && e.code === 'ENOENT') return {}; throw e }
}
const envFile = join(home, '.xerxes', 'provider-accounts', 'agy', 'env.json')
if (value.mode === 'adc') {
  if (!value.adc || typeof value.adc !== 'object' || Array.isArray(value.adc) || typeof value.adc.type !== 'string' || !value.adc.type.trim()) throw new Error('invalid adc credential')
  await atomicJson(join(home, '.config', 'gcloud', 'application_default_credentials.json'), value.adc)
  const cfgFile = join(home, '.gemini', 'config', 'config.json'), cfg = await readObj(cfgFile)
  const us = cfg.userSettings && typeof cfg.userSettings === 'object' && !Array.isArray(cfg.userSettings) ? cfg.userSettings : {}
  await atomicJson(cfgFile, { ...cfg, userSettings: { ...us, enableAdc: true } })
  const nextEnv = { ...(await readObj(envFile)), AGY_ADC_AUTH: 'true' }
  if (typeof value.quotaProject === 'string' && value.quotaProject.trim()) nextEnv.GOOGLE_CLOUD_QUOTA_PROJECT = value.quotaProject.trim()
  if (typeof value.location === 'string' && value.location.trim()) nextEnv.GOOGLE_CLOUD_LOCATION = value.location.trim()
  await atomicJson(envFile, nextEnv)
  console.log(JSON.stringify({ ok: true, provider: 'agy', mode: 'adc' })); process.exit(0)
}
if (value.mode === 'gemini_api_key') {
  if (typeof value.apiKey !== 'string' || !value.apiKey.trim() || value.apiKey.length > 16384 || /[\0\r\n]/.test(value.apiKey)) throw new Error('invalid gemini api key')
  const sFile = join(home, '.gemini', 'antigravity-cli', 'settings.json')
  await atomicJson(sFile, { ...(await readObj(sFile)), modelProvider: 'gemini' })
  const nextEnv = { ...(await readObj(envFile)), GEMINI_API_KEY: value.apiKey.trim() }
  if (typeof value.baseUrl === 'string' && value.baseUrl.trim() && value.baseUrl.length <= 2048 && !/[\0\r\n]/.test(value.baseUrl)) nextEnv.GOOGLE_GEMINI_BASE_URL = value.baseUrl.trim()
  await atomicJson(envFile, nextEnv)
  console.log(JSON.stringify({ ok: true, provider: 'agy', mode: 'gemini_api_key' })); process.exit(0)
}
throw new Error('unsupported agy credential mode')
`
}

export const spawnAgySecretWriter = (target: RemoteTarget, payload: AgyRemoteSyncPayload, signal: AbortSignal, timeoutMs = 30_000, spawnImpl?: SecretProcessSpawner): Promise<string> =>
  runSshSecretScript(target, remoteAgyReceiverSource(), payload, signal, 'Remote agy credential transfer', timeoutMs, spawnImpl)

export function remoteAgyReceipt(output: string): AgyTransferMode {
  for (const line of output.split('\n').reverse()) {
    try { const v: unknown = JSON.parse(line.trim()); if (isRecord(v) && v.ok === true && v.provider === 'agy' && isAgyTransferMode(v.mode)) return v.mode } catch {}
  }
  throw new Error('Remote agy credential transfer was not acknowledged')
}

const STAGE_HINTS = {
  source: 'source: the local agy credential could not be read', transfer: 'transfer: the SSH credential transfer did not complete',
  receipt: 'receipt: the remote host replied without a valid receipt', identity: 'identity: the remote host acknowledged a different mode',
} as const

export class AgyCredentialTransfer {
  private review: AgySyncReview | undefined; private syncedDestination: string | null = null; private syncedMode: AgyTransferMode | null = null
  constructor(
    private readonly remote: RemoteTarget | undefined, private readonly inspectOptions: AgyInspectOptions = {},
    private readonly now: () => number = Date.now, private readonly writer?: (payload: AgyRemoteSyncPayload) => Promise<string>,
  ) {}

  status(): Promise<AgyLocalStatus> {
    return inspectLocalAgyCredentials(this.inspectOptions, { destination: this.remote?.target ?? null, syncedDestination: this.syncedDestination, syncedMode: this.syncedMode })
  }

  async reviewSync(requestedMode?: unknown, accountId?: string): Promise<Record<string, unknown>> {
    if (!this.remote) throw new Error('Open an SSH workspace to transfer Antigravity (agy) credentials')
    const current = await this.status()
    let mode: AgyTransferMode
    if (requestedMode !== undefined && requestedMode !== '') {
      if (requestedMode === 'keyring') throw new Error('The Antigravity sign-in stays on this computer. Run `agy acp --login` on the SSH host, or transfer Google Cloud ADC or a Gemini API key.')
      if (!isAgyTransferMode(requestedMode)) throw new Error('Choose Google Cloud ADC or a Gemini API key for agy transfer')
      mode = requestedMode
    } else if (current.recommendedMode) mode = current.recommendedMode
    else throw new Error('No local Antigravity (agy) credentials were found on this computer')
    const source = current.sources.find(item => item.mode === mode)
    if (!source?.available) throw new Error(`Antigravity (${mode}) credentials are not available on this computer`)
    const id = randomUUID(), resolvedAccountId = accountId?.trim() || source.accountId, expiresAt = this.now() + 300_000
    this.review = { id, mode, ...(resolvedAccountId ? { accountId: resolvedAccountId } : {}), target: this.remote.target, expiresAt }
    return { ok: true, review: id, mode, label: source.label, headless_safe: source.headlessSafe, destination: this.remote.target, expires_at: expiresAt }
  }

  async confirmSync(reviewId: string, confirm: boolean): Promise<Record<string, unknown>> {
    const review = this.review, remote = this.remote
    if (!remote || !confirm || !review || review.id !== reviewId || review.target !== remote.target || review.expiresAt < this.now()) {
      throw new Error('Antigravity credential transfer review expired; review it again')
    }
    this.review = undefined
    let stage: keyof typeof STAGE_HINTS = 'source'
    try {
      const payload = await readLocalAgyCredentialPayload(review.mode, { ...this.inspectOptions, ...(review.accountId ? { accountId: review.accountId } : {}) })
      stage = 'transfer'; const output = this.writer ? await this.writer(payload) : await spawnAgySecretWriter(remote, payload, new AbortController().signal)
      stage = 'receipt'; const acknowledged = remoteAgyReceipt(output)
      stage = 'identity'; if (acknowledged !== review.mode) throw new Error('mode mismatch')
      this.syncedDestination = remote.target; this.syncedMode = acknowledged
      return { ok: true, provider: 'agy', mode: acknowledged, destination: remote.target }
    } catch { throw new Error(`Antigravity (agy) credential transfer was not acknowledged (${STAGE_HINTS[stage]}); review the transfer again before retrying`) }
  }
}
