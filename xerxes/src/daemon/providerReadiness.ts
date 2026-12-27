// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { homedir } from 'node:os'
import { delimiter, join } from 'node:path'
import type { ClaudeCodeAuthStatus } from '../auth/claudeCodeLogin.js'
import type { CodexSession, importCodexCliTokens } from '../auth/codexAuth.js'
import { ConfigurationError } from '../core/errors.js'

const OAUTH_ACCOUNT_ID = /^[a-f0-9-]{36}$/

export type SignInReadinessState = 'ready' | 'not_signed_in' | 'not_installed' | 'unknown'
/** Whose account a sign-in is, and what keeps it: Claude Code, Codex, or Xerxes itself. */
export interface SignInAccount { readonly email?: string; readonly plan?: string; readonly via: 'claude_code' | 'codex' | 'xerxes' }
export interface SignInReadiness { readonly state: SignInReadinessState; readonly reason?: string; readonly account?: SignInAccount }
export interface SignInReadinessTarget { readonly oauthAccountId?: string; readonly isolatedAuth?: boolean }
export type SignInReadinessProbe = (provider: string, target?: SignInReadinessTarget) => Promise<SignInReadiness>
export interface SignInReadinessDeps {
  readonly environment?: Readonly<Record<string, string | undefined>>
  readonly executable?: (environment: Readonly<Record<string, string | undefined>>) => string | undefined
  readonly login?: (environment: Readonly<Record<string, string | undefined>>) => Promise<unknown>
  /** Claude Code's own word on its login; undefined when it cannot say, and then `login` decides. */
  readonly authStatus?: (executable: string, environment: Readonly<Record<string, string | undefined>>) => Promise<ClaudeCodeAuthStatus | undefined>
  readonly codexExecutable?: (environment: Readonly<Record<string, string | undefined>>) => string | undefined
  readonly codexSession?: Pick<CodexSession, 'stored'>
  readonly codexCliTokens?: typeof importCodexCliTokens
  readonly homeDirectory?: string; readonly accountsRoot?: string; readonly now?: () => number; readonly cacheMs?: number
}

function codexExecutable(env: Readonly<Record<string, string | undefined>>): string | undefined {
  const home = env.HOME?.trim() || homedir()
  const extra = [join(home, '.local', 'bin'), join(env.BUN_INSTALL?.trim() || join(home, '.bun'), 'bin'), '/opt/homebrew/bin', '/usr/local/bin']
  return Bun.which('codex', { PATH: [env.PATH ?? '', ...extra].filter(Boolean).join(delimiter) }) ?? undefined
}

const parseAccountId = (target?: SignInReadinessTarget): string | undefined => {
  const raw = target?.oauthAccountId?.trim()
  return raw && OAUTH_ACCOUNT_ID.test(raw) ? raw : undefined
}

function classifyClaudeError(error: unknown, isolated: boolean): SignInReadiness {
  if (error instanceof ConfigurationError) return { state: 'not_signed_in', reason: `${isolated ? 'This Claude Code account' : 'Claude Code'} is not signed in on this machine.` }
  if (error instanceof Error && /lapsed/i.test(error.message)) return { state: 'ready' }
  return { state: 'unknown', reason: 'Could not read Claude Code\'s sign-in on this machine.' }
}

async function askClaudeCode(executable: string, env: Readonly<Record<string, string | undefined>>): Promise<ClaudeCodeAuthStatus | undefined> {
  const [{ claudeCodeAuthStatus }, { claudeCodeEnvironment }] = await Promise.all([import('../auth/claudeCodeLogin.js'), import('../llms/claudeCode.js')])
  return claudeCodeAuthStatus(executable, claudeCodeEnvironment(env))
}

/** A plan in words people know; internal names a provider uses for its own plans are left out. */
export function planName(raw: string | undefined): string | undefined {
  const known = raw && /(enterprise|business|team|edu|plus|max|pro|free)(?=plan|[^a-z]|$)/i.exec(raw)?.[0].toLowerCase()
  return known ? known[0]!.toUpperCase() + known.slice(1) : undefined
}
const accountOf = (via: SignInAccount['via'], email?: string, plan?: string): { readonly account: SignInAccount } => {
  const named = planName(plan)
  return { account: { via, ...(email ? { email } : {}), ...(named ? { plan: named } : {}) } }
}

export function createSignInReadinessProbe(deps: SignInReadinessDeps = {}): SignInReadinessProbe {
  const env = deps.environment ?? process.env
  const homeDirectory = deps.homeDirectory ?? (env.HOME?.trim() || homedir())
  const accountsRoot = deps.accountsRoot ?? (env.XERXES_HOME?.trim() ? join(env.XERXES_HOME.trim(), 'provider-accounts') : join(homeDirectory, '.xerxes', 'provider-accounts'))
  const codexInstalled = deps.codexExecutable ?? codexExecutable, now = deps.now ?? Date.now, cacheMs = deps.cacheMs ?? 30_000
  const cache = new Map<string, { readonly at: number; readonly value: Promise<SignInReadiness> }>()
  let sharedCodexSession = deps.codexSession

  const probe = async (provider: string, target?: SignInReadinessTarget): Promise<SignInReadiness> => {
    const accountId = parseAccountId(target), isolated = target?.isolatedAuth === true || Boolean(accountId)
    const accountDir = accountId ? join(accountsRoot, accountId) : undefined
    if (provider === 'openai-codex') {
      try {
        const codexMod = await import('../auth/codexAuth.js')
        const isLive = (t: Awaited<ReturnType<CodexSession['stored']>>): boolean => Boolean(t && (t.refreshToken?.trim() || !t.isExpired(codexMod.CODEX_REFRESH_SKEW_SECONDS, now() / 1000)))
        const ready = (token: NonNullable<Awaited<ReturnType<CodexSession['stored']>>>, via: SignInAccount['via']): SignInReadiness => {
          const claims = codexMod.codexClaims(token.accessToken)
          return { state: 'ready', ...accountOf(via, claims.email, claims.planType) }
        }
        if (isolated) {
          if (!accountDir) return { state: 'not_signed_in', reason: 'This Codex account has no saved sign-in on this machine.' }
          const { CredentialStorage } = await import('../auth/storage.js')
          const accountEnv = { CODEX_HOME: join(accountDir, '.codex') }
          const session = new codexMod.CodexSession({ storage: new CredentialStorage(join(accountDir, 'credentials')), environment: accountEnv, homeDirectory: accountDir })
          const own = (await Promise.all([session.stored(), codexMod.importCodexCliTokens(accountEnv, accountDir)])).find(isLive)
          return own ? ready(own, 'xerxes') : { state: 'not_signed_in', reason: 'This Codex account is not signed in on this machine.' }
        }
        sharedCodexSession ??= new codexMod.CodexSession({ environment: env, homeDirectory })
        const cliTokens = deps.codexCliTokens ?? codexMod.importCodexCliTokens
        const [kept, cli] = await Promise.all([sharedCodexSession.stored(), cliTokens(env, homeDirectory)])
        // Xerxes keeps a copy of Codex's sign-in, so the same account in both is still Codex's.
        const keptId = kept && codexMod.codexClaims(kept.accessToken).accountId, sameAccount = keptId && cli && codexMod.codexClaims(cli.accessToken).accountId === keptId
        if (isLive(kept)) return ready(kept!, sameAccount ? 'codex' : 'xerxes')
        if (isLive(cli)) return ready(cli!, 'codex')
        return codexInstalled(env) ? { state: 'not_signed_in', reason: 'Codex is not signed in on this machine.' } : { state: 'not_installed', reason: 'Codex CLI is not installed on this machine.' }
      } catch { return { state: 'unknown', reason: 'Could not read Codex\'s sign-in on this machine.' } }
    }
    if (provider !== 'claude-code') return { state: 'unknown', reason: 'This machine does not check that provider\'s sign-in.' }
    const claudeMod = deps.executable && deps.login && !isolated ? undefined : await import('../auth/claudeCodeLogin.js')
    const executable = (deps.executable ?? claudeMod!.claudeExecutable)(env)
    if (!executable) return { state: 'not_installed', reason: 'Claude Code is not installed on this machine.' }
    if (isolated) {
      if (!accountDir) return { state: 'not_signed_in', reason: 'This Claude Code account has no saved sign-in on this machine.' }
      try {
        const { AnthropicOAuthSession } = await import('../auth/anthropicOAuth.js')
        const stored = await new AnthropicOAuthSession({ xerxesHome: accountDir, environment: {} }).stored()
        if (stored && (stored.access.trim() || stored.refresh.trim())) return { state: 'ready', ...accountOf('xerxes', stored.email) }
        const login = await claudeMod!.claudeCodeLogin({ environment: { ...env, CLAUDE_CONFIG_DIR: accountDir }, readKeychain: async () => undefined })
        return { state: 'ready', ...accountOf('xerxes', undefined, login.subscriptionType) }
      } catch (e) { return classifyClaudeError(e, true) }
    }
    // A saved token says little: it may have ended months ago, or Claude Code may run on a key helper Xerxes does not use.
    const ask = deps.authStatus ?? (deps.login ? undefined : askClaudeCode), status = await ask?.(executable, env).catch(() => undefined)
    if (status) return status.loggedIn ? { state: 'ready', ...accountOf('claude_code', status.email, status.plan) } : { state: 'not_signed_in', reason: 'Claude Code is not signed in to a Claude account on this machine, or that sign-in has ended.' }
    try { await (deps.login ? deps.login(env) : claudeMod!.claudeCodeLogin({ environment: env })); return { state: 'ready' } }
    catch (e) { return classifyClaudeError(e, false) }
  }

  return async (provider, target) => {
    const key = provider.trim().toLowerCase(), cacheKey = `${key}:${parseAccountId(target) ?? (target?.isolatedAuth ? 'isolated' : 'global')}`
    const hit = cache.get(cacheKey)
    if (hit && now() - hit.at < cacheMs) return hit.value
    const value = probe(key, target)
    cache.set(cacheKey, { at: now(), value })
    return value
  }
}
