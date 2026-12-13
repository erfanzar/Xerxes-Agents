// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { homedir } from 'node:os'
import { delimiter, join } from 'node:path'
import type { CodexSession, importCodexCliTokens } from '../auth/codexAuth.js'
import { ConfigurationError } from '../core/errors.js'

const OAUTH_ACCOUNT_ID = /^[a-f0-9-]{36}$/

export type SignInReadinessState = 'ready' | 'not_signed_in' | 'not_installed' | 'unknown'
export interface SignInReadiness { readonly state: SignInReadinessState; readonly reason?: string }
export interface SignInReadinessTarget { readonly oauthAccountId?: string; readonly isolatedAuth?: boolean }
export type SignInReadinessProbe = (provider: string, target?: SignInReadinessTarget) => Promise<SignInReadiness>
export interface SignInReadinessDeps {
  readonly environment?: Readonly<Record<string, string | undefined>>
  readonly executable?: (environment: Readonly<Record<string, string | undefined>>) => string | undefined
  readonly login?: (environment: Readonly<Record<string, string | undefined>>) => Promise<unknown>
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
        const hasLive = (tokens: readonly Awaited<ReturnType<CodexSession['stored']>>[]) =>
          tokens.some(t => t && (t.refreshToken?.trim() || !t.isExpired(codexMod.CODEX_REFRESH_SKEW_SECONDS, now() / 1000)))
        if (isolated) {
          if (!accountDir) return { state: 'not_signed_in', reason: 'This Codex account has no saved sign-in on this machine.' }
          const { CredentialStorage } = await import('../auth/storage.js')
          const accountEnv = { CODEX_HOME: join(accountDir, '.codex') }
          const session = new codexMod.CodexSession({ storage: new CredentialStorage(join(accountDir, 'credentials')), environment: accountEnv, homeDirectory: accountDir })
          return hasLive(await Promise.all([session.stored(), codexMod.importCodexCliTokens(accountEnv, accountDir)]))
            ? { state: 'ready' } : { state: 'not_signed_in', reason: 'This Codex account is not signed in on this machine.' }
        }
        sharedCodexSession ??= new codexMod.CodexSession({ environment: env, homeDirectory })
        const cliTokens = deps.codexCliTokens ?? codexMod.importCodexCliTokens
        if (hasLive(await Promise.all([sharedCodexSession.stored(), cliTokens(env, homeDirectory)]))) return { state: 'ready' }
        return codexInstalled(env) ? { state: 'not_signed_in', reason: 'Codex is not signed in on this machine.' } : { state: 'not_installed', reason: 'Codex CLI is not installed on this machine.' }
      } catch { return { state: 'unknown', reason: 'Could not read Codex\'s sign-in on this machine.' } }
    }
    if (provider !== 'claude-code') return { state: 'unknown', reason: 'This machine does not check that provider\'s sign-in.' }
    const claudeMod = deps.executable && deps.login && !isolated ? undefined : await import('../auth/claudeCodeLogin.js')
    if (!(deps.executable ?? claudeMod!.claudeExecutable)(env)) return { state: 'not_installed', reason: 'Claude Code is not installed on this machine.' }
    if (isolated) {
      if (!accountDir) return { state: 'not_signed_in', reason: 'This Claude Code account has no saved sign-in on this machine.' }
      try {
        const { AnthropicOAuthSession } = await import('../auth/anthropicOAuth.js')
        const stored = await new AnthropicOAuthSession({ xerxesHome: accountDir, environment: {} }).stored()
        if (stored && (stored.access.trim() || stored.refresh.trim())) return { state: 'ready' }
        await claudeMod!.claudeCodeLogin({ environment: { ...env, CLAUDE_CONFIG_DIR: accountDir }, readKeychain: async () => undefined })
        return { state: 'ready' }
      } catch (e) { return classifyClaudeError(e, true) }
    }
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
