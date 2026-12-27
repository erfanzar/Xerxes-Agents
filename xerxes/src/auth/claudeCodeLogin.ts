// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { readFile } from 'node:fs/promises'
import { homedir } from 'node:os'
import { join } from 'node:path'

import { ConfigurationError } from '../core/errors.js'
import { planSpawn } from '../core/windowsSpawn.js'
import { asRecord, finiteNumber, optionalString } from '../core/parse.js'

export const CLAUDE_CODE_KEYCHAIN_SERVICE = 'Claude Code-credentials'

export interface ClaudeCodeLogin {
  readonly accessToken: string
  readonly expiresAt?: number
  readonly subscriptionType?: string
}

export interface ClaudeCodeLoginOptions {
  readonly environment?: Readonly<Record<string, string | undefined>>
  readonly platform?: NodeJS.Platform
  readonly now?: () => number
  readonly readKeychain?: () => Promise<string | undefined>
  readonly readFileText?: (path: string) => Promise<string>
}

export function parseClaudeCodeCredential(text: string): ClaudeCodeLogin | undefined {
  let doc: unknown
  try { doc = JSON.parse(text) } catch { return undefined }
  const rec = asRecord(asRecord(doc)?.claudeAiOauth)
  const accessToken = optionalString(rec?.accessToken)
  if (!accessToken) return undefined
  const expiresAt = finiteNumber(rec?.expiresAt)
  const subscriptionType = optionalString(rec?.subscriptionType)
  return { accessToken, ...(expiresAt === undefined ? {} : { expiresAt }), ...(subscriptionType ? { subscriptionType } : {}) }
}

interface SourceRead { readonly text?: string; readonly problem?: string }

async function keychainCredential(): Promise<SourceRead> {
  const child = Bun.spawn(['/usr/bin/security', 'find-generic-password', '-s', CLAUDE_CODE_KEYCHAIN_SERVICE, '-w'], { stdout: 'pipe', stderr: 'ignore' })
  let timedOut = false
  const timer = setTimeout(() => { timedOut = true; child.kill() }, 30_000)
  timer.unref?.()
  try {
    const [text, code] = await Promise.all([new Response(child.stdout).text(), child.exited])
    if (code === 0 && text.trim()) return { text: text.trim() }
    if (code === 44) return {}
    return { problem: timedOut ? 'the macOS keychain prompt was not answered' : 'macOS keychain access was denied' }
  } finally { clearTimeout(timer) }
}

export function claudeExecutable(environment: Readonly<Record<string, string | undefined>>): string | undefined {
  const home = environment.HOME?.trim() || homedir()
  const bunBin = join(environment.BUN_INSTALL?.trim() || join(home, '.bun'), 'bin')
  const extra = [join(home, '.local', 'bin'), join(home, '.claude', 'local'), bunBin, '/opt/homebrew/bin', '/usr/local/bin']
  return Bun.which('claude', { PATH: [environment.PATH ?? '', ...extra].filter(Boolean).join(':') }) ?? undefined
}

/** What Claude Code says about its own login. The address and plan are for showing which account is used; no token is read. */
export interface ClaudeCodeAuthStatus { readonly loggedIn: boolean; readonly email?: string; readonly plan?: string }

export function parseClaudeCodeAuthStatus(text: string): ClaudeCodeAuthStatus | undefined {
  let doc: unknown
  try { doc = JSON.parse(text) } catch { return undefined }
  const rec = asRecord(doc)
  if (typeof rec?.loggedIn !== 'boolean') return undefined
  const email = optionalString(rec.email), plan = optionalString(rec.subscriptionType)
  return { loggedIn: rec.loggedIn, ...(email ? { email } : {}), ...(plan ? { plan } : {}) }
}

/**
 * Ask Claude Code whether it is signed in, started the way Xerxes runs it: the person's own settings are left
 * out, so a key helper or gateway set up there does not count as a login Xerxes can use. Undefined when this
 * version cannot say; it exits with 1 when signed out, so only its answer counts.
 */
export async function claudeCodeAuthStatus(executable: string, environment: Readonly<Record<string, string>>, timeoutMs = 8_000): Promise<ClaudeCodeAuthStatus | undefined> {
  const plan = planSpawn(executable, ['--setting-sources', '', 'auth', 'status'], { env: environment })
  const child = Bun.spawn(plan.argv, { env: { ...environment }, cwd: homedir(), stdin: 'ignore', stdout: 'pipe', stderr: 'ignore', ...(plan.windowsVerbatimArguments ? { windowsVerbatimArguments: true } : {}) })
  const timer = setTimeout(() => child.kill(), timeoutMs)
  timer.unref?.()
  try {
    const [text] = await Promise.all([new Response(child.stdout).text(), child.exited])
    return parseClaudeCodeAuthStatus(text)
  } finally { clearTimeout(timer) }
}

const when = (epoch: number) => new Date(epoch).toLocaleString([], { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' })

export async function claudeCodeLogin(options: ClaudeCodeLoginOptions = {}): Promise<ClaudeCodeLogin> {
  const env = options.environment ?? process.env
  if (/^(0|off|false|no)$/i.test(env.XERXES_CLAUDE_CODE_LOGIN?.trim() ?? '')) {
    throw new ConfigurationError('claude_code', 'Reading the Claude Code sign-in is turned off (XERXES_CLAUDE_CODE_LOGIN).')
  }
  const now = options.now ?? Date.now
  const sources: Array<() => Promise<SourceRead>> = []
  if ((options.platform ?? process.platform) === 'darwin') {
    sources.push(options.readKeychain ? async () => ({ text: (await options.readKeychain!()) ?? '' }) : keychainCredential)
  }
  const dir = env.CLAUDE_CONFIG_DIR?.trim() || join(env.HOME?.trim() || homedir(), '.claude')
  const read = options.readFileText ?? ((p: string) => readFile(p, 'utf8'))
  sources.push(async () => ({ text: await read(join(dir, '.credentials.json')).catch(() => '') }))

  let newest: ClaudeCodeLogin | undefined
  const problems: string[] = []
  for (const source of sources) {
    const result = await source().catch((): SourceRead => ({}))
    if (result.problem) problems.push(result.problem)
    const login = parseClaudeCodeCredential(result.text ?? '')
    if (login && (!newest || (login.expiresAt ?? Infinity) > (newest.expiresAt ?? Infinity))) newest = login
  }
  if (newest && (newest.expiresAt === undefined || newest.expiresAt > now())) return newest
  if (newest) {
    throw new Error(`You're signed in, but Claude Code's saved access token lapsed ${when(newest.expiresAt!)}. Claude Code renews it on its next request — use the Claude Code profile once or run 'claude' — and this card fills in.`)
  }
  if (problems.length) throw new Error(`Could not read Claude Code’s sign-in: ${problems.join('; ')}. Allow access when macOS asks, then refresh.`)
  throw new ConfigurationError('claude_code', "No Claude Code sign-in found. Run 'claude' and sign in with your Claude plan.")
}
