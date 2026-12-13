// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { CliWriter } from '../runtime/cliStyle.js'
import { AnthropicOAuthSession, isAnthropicOAuthToken } from './anthropicOAuth.js'
import { CodexSession, codexClaims, codexCliHome, importCodexCliTokens } from './codexAuth.js'
import { codexRedirectUri, loginWithChatGpt } from './codexLogin.js'
import { COPILOT_PROVIDER, CopilotSession } from './copilotAuth.js'
import { KimiCodingOAuthSession } from './kimiCodingOAuth.js'
import { envFirst } from './oauthFlows.js'
import { OpenRouterOAuthSession } from './openrouterOAuth.js'
import { RadiusOAuthSession } from './radiusOAuth.js'
import { XaiOAuthSession } from './xaiOAuth.js'

export const AUTH_HELP = `Usage: xerxes auth <command> [provider] [arguments]

Commands:
  login codex        sign in to ChatGPT and authorize Codex for this machine
  login copilot      sign in to GitHub and authorize Copilot for this machine
  login anthropic [--code <paste>]   sign in with a Claude Pro/Max plan
  login kimi         sign in with the Kimi Code subscription (device code)
  login openrouter [--code <paste>]  sign in to OpenRouter (issues an API key)
  login xai          sign in with SuperGrok / X Premium (device code)
  login radius <gateway> [--device]  sign in to a Radius gateway
  status [provider]  report the stored session, its account, and its plan
  logout <provider>  forget the stored session

Provider aliases: codex, chatgpt, openai-codex, copilot, github-copilot,
anthropic, claude, kimi, kimi-code, openrouter, xai, grok, radius

Subscription plans authorize their providers through OAuth, so no per-request
API key is involved and turns are not metered per token. Browser flows print
the authorization URL (and open a browser); pass --code with the pasted
redirect URL or authorization code when the browser runs on another machine.
Device flows print a code to enter at the printed URL.

Select the provider with a model prefix, for example:
  XERXES_MODEL=codex/gpt-5.3-codex xerxes "explain this repo"

Routing is explicit on purpose: a bare '-codex' model name still goes to the
metered OpenAI API, so switching who pays for a turn is always a deliberate
act.`

export class AuthCommandError extends Error {
  constructor(message: string) { super(message); this.name = 'AuthCommandError' }
}

type AuthProviderKind = 'anthropic' | 'codex' | 'copilot' | 'kimi' | 'openrouter' | 'radius' | 'xai'

const ALIAS_MAP: Readonly<Record<string, AuthProviderKind>> = {
  codex: 'codex', chatgpt: 'codex', 'openai-codex': 'codex', openai_codex: 'codex',
  copilot: 'copilot', 'github-copilot': 'copilot', github_copilot: 'copilot', 'gh-copilot': 'copilot',
  anthropic: 'anthropic', claude: 'anthropic', kimi: 'kimi', 'kimi-code': 'kimi', kimi_code: 'kimi', 'kimi-coding': 'kimi',
  openrouter: 'openrouter', xai: 'xai', grok: 'xai', radius: 'radius',
}

export interface AuthCommandOptions {
  readonly session?: CodexSession; readonly copilotSession?: CopilotSession
  readonly anthropicOAuthSession?: AnthropicOAuthSession; readonly kimiOAuthSession?: KimiCodingOAuthSession
  readonly openrouterOAuthSession?: OpenRouterOAuthSession; readonly xaiOAuthSession?: XaiOAuthSession
  readonly radiusOAuthSession?: RadiusOAuthSession; readonly writer?: CliWriter
}

interface AuthArgs { readonly provider: string | undefined; readonly positional: readonly string[]; readonly flags: ReadonlyMap<string, string>; readonly flagsPresent: ReadonlySet<string> }

function parseAuthArguments(rest: readonly string[]): AuthArgs {
  const positional: string[] = [], flags = new Map<string, string>(), flagsPresent = new Set<string>()
  for (let i = 0; i < rest.length; i++) {
    const value = rest[i]
    if (value === undefined) break
    if (value.startsWith('--')) {
      const name = value.slice(2), next = rest[i + 1]
      if (next !== undefined && !next.startsWith('--')) { flags.set(name, next); i += 1 }
      else flagsPresent.add(name)
    } else positional.push(value)
  }
  return { provider: positional[0], positional, flags, flagsPresent }
}

function requireProvider(provider: string | undefined, subcommand: string): AuthProviderKind {
  if (provider === undefined) throw new AuthCommandError(`auth ${subcommand} requires a provider, for example 'xerxes auth ${subcommand} codex'`)
  const kind = ALIAS_MAP[provider.toLowerCase()]
  if (!kind) throw new AuthCommandError(`Unknown auth provider '${provider}'; supported: codex, copilot, anthropic, kimi, openrouter, xai, radius`)
  return kind
}

const showDeviceCode = (w: CliWriter, target: string) => (code: string, uri: string) => {
  w.line(); w.field('code', code); w.field('open', uri); w.line()
  w.hint(`Enter the code at the URL above; this waits for ${target} to confirm.`)
}

function expiryText(expiresAt: number | undefined): string {
  if (expiresAt === undefined) return 'unknown'
  const remaining = expiresAt - Date.now() / 1_000
  if (remaining <= 0) return 'expired (refreshes on next use)'
  const hours = Math.floor(remaining / 3_600)
  return hours >= 24 ? `${Math.floor(hours / 24)}d` : hours >= 1 ? `${hours}h` : '<1h'
}

function reportClaims(w: CliWriter, claims: { accountId: string | undefined; email: string | undefined; planType: string | undefined }): void {
  if (claims.email) w.field('account', claims.email)
  if (claims.planType) w.field('plan', claims.planType)
  if (claims.accountId) w.field('workspace', claims.accountId)
}

export async function runAuthCommand(argumentsAfterCommand: readonly string[], options: AuthCommandOptions = {}): Promise<number> {
  const w = options.writer ?? new CliWriter()
  const [subcommand, ...rest] = argumentsAfterCommand
  if (!subcommand || subcommand === '--help' || subcommand === '-h') { w.line(AUTH_HELP); return 0 }
  const args = parseAuthArguments(rest)
  const sessions = {
    codex: () => options.session ?? new CodexSession(),
    copilot: () => options.copilotSession ?? new CopilotSession(),
    anthropic: () => options.anthropicOAuthSession ?? new AnthropicOAuthSession(),
    kimi: () => options.kimiOAuthSession ?? new KimiCodingOAuthSession(),
    openrouter: () => options.openrouterOAuthSession ?? new OpenRouterOAuthSession(),
    xai: () => options.xaiOAuthSession ?? new XaiOAuthSession(),
    radius: () => options.radiusOAuthSession ?? new RadiusOAuthSession(),
  }

  if (subcommand === 'login') {
    const provider = requireProvider(args.provider, 'login')
    const code = args.flags.get('code')
    const deviceLogin = async <T extends { readonly expires: number }>(heading: string, name: string, target: string, run: (cb: (u: string, v: string) => void) => Promise<T>, extra?: (c: T) => void) => {
      w.heading(heading)
      const cred = await run(showDeviceCode(w, target))
      w.status('ok', '', `Signed in and stored the ${name} session.`); w.field('expires', expiryText(cred.expires)); extra?.(cred)
      return 0
    }
    if (provider === 'codex') {
      w.heading('Sign in to ChatGPT'); w.hint(`A browser window will open. Callback: ${codexRedirectUri()}`); w.line()
      const { token } = await loginWithChatGpt()
      await sessions.codex().store(token)
      w.status('ok', '', `Signed in and stored the ${provider} session.`); reportClaims(w, codexClaims(token.accessToken)); return 0
    }
    if (provider === 'copilot') return deviceLogin('Sign in to GitHub Copilot', COPILOT_PROVIDER, 'GitHub', cb => sessions.copilot().login(cb), c => { if (c.enterpriseUrl) w.field('api', c.enterpriseUrl) })
    if (provider === 'kimi') return deviceLogin('Sign in with Kimi Code', 'kimi-code', 'Kimi', cb => sessions.kimi().login(cb))
    if (provider === 'xai') return deviceLogin('Sign in with SuperGrok / X Premium', 'xai', 'xAI', cb => sessions.xai().login(cb))
    if (provider === 'anthropic') {
      w.heading('Sign in with Claude (Pro/Max)'); w.line()
      const cred = await sessions.anthropic().login({
        ...(code !== undefined ? { manualInput: async () => code } : {}),
        openUrl: url => {
          let port = '53692'; try { port = new URL(url).searchParams.get('redirect_uri')?.split(':').at(-1) ?? '53692' } catch { /* default */ }
          w.field('open', url); w.hint('Complete login in the opened browser. If it runs on another machine,')
          w.hint(`re-run with --code and paste the final redirect URL (callback port ${port}).`)
        },
      })
      w.status('ok', '', 'Signed in and stored the anthropic session.'); w.field('expires', expiryText(cred.expires)); return 0
    }
    if (provider === 'openrouter') {
      w.heading('Sign in to OpenRouter'); w.line()
      await sessions.openrouter().login({
        ...(code !== undefined ? { manualInput: async () => code } : {}),
        openUrl: url => { w.field('open', url); w.hint('Complete sign-in in the opened browser. If it runs on another machine,'); w.hint('re-run with --code and paste the redirect URL or authorization code.') },
      })
      w.status('ok', '', 'Signed in and stored the openrouter session.'); w.hint('OpenRouter issued a permanent API key; it never expires and is refreshed as-is.'); return 0
    }
    const radius = sessions.radius(), gateway = radius.resolveGateway(args.positional[1])
    w.heading('Sign in to a Radius gateway'); w.field('gateway', gateway)
    const cred = args.flagsPresent.has('device')
      ? await radius.login({ gateway, method: 'device', onUserCode: showDeviceCode(w, 'the gateway') })
      : await radius.login({ gateway })
    w.status('ok', '', 'Signed in and stored the radius session.'); w.field('expires', expiryText(cred.expires)); return 0
  }

  if (subcommand === 'status') {
    const provider = args.provider === undefined ? 'codex' : requireProvider(args.provider, 'status')
    const signedOut = (cmd: string, suffix = '.') => { w.status('warn', '', 'Not signed in.'); w.hint(`run '${w.command(cmd)}' to authorize${suffix}`); return 1 }
    if (provider === 'codex') {
      w.heading('ChatGPT session')
      const stored = await sessions.codex().stored()
      if (stored) { w.status('ok', '', `Signed in (${provider}).`); reportClaims(w, codexClaims(stored.accessToken)); w.field('expires', expiryText(stored.expiresAt)); return 0 }
      const imported = await importCodexCliTokens()
      if (imported) { w.status('ok', '', 'Not signed in to Xerxes, but the Codex CLI session on this machine will be used.'); reportClaims(w, codexClaims(imported.accessToken)); w.field('source', codexCliHome()); return 0 }
      return signedOut('xerxes auth login codex', ' a ChatGPT plan.')
    }
    if (provider === 'copilot') {
      w.heading('GitHub Copilot session')
      const stored = await sessions.copilot().stored()
      if (stored) {
        w.status('ok', '', `Signed in (${COPILOT_PROVIDER}).`); w.field('expires', expiryText(stored.expires))
        if (stored.enterpriseUrl) w.field('api', stored.enterpriseUrl)
        if (stored.availableModelIds?.length) w.field('models', String(stored.availableModelIds.length))
        return 0
      }
      if (envFirst(process.env, ['COPILOT_GITHUB_TOKEN', 'GH_TOKEN', 'GITHUB_TOKEN'])) { w.status('ok', '', 'Not signed in to Xerxes, but a GitHub token from the environment will be used.'); return 0 }
      return signedOut('xerxes auth login copilot', ' GitHub Copilot.')
    }
    if (provider === 'anthropic') {
      w.heading('Anthropic subscription session')
      const stored = await sessions.anthropic().stored()
      if (stored) { w.status('ok', '', 'Signed in (anthropic).'); w.field('kind', isAnthropicOAuthToken(stored.access) ? 'Claude subscription OAuth' : 'bearer token'); w.field('expires', expiryText(stored.expires)); return 0 }
      if (envFirst(process.env, ['ANTHROPIC_AUTH_TOKEN', 'ANTHROPIC_OAUTH_TOKEN'])) { w.status('ok', '', 'Not signed in to Xerxes, but ANTHROPIC_AUTH_TOKEN from the environment will be used.'); return 0 }
      return signedOut('xerxes auth login anthropic', ' a Claude plan.')
    }
    if (provider === 'radius') {
      w.heading('Radius session')
      const stored = await sessions.radius().stored()
      if (stored) { w.status('ok', '', 'Signed in (radius).'); w.field('gateway', stored.gateway); w.field('expires', expiryText(stored.expires)); return 0 }
      return signedOut('xerxes auth login radius <gateway>', ' a gateway.')
    }
    const meta = { kimi: ['Kimi Code session', 'xerxes auth login kimi'], openrouter: ['OpenRouter session', 'xerxes auth login openrouter'], xai: ['xAI session', 'xerxes auth login xai'] }[provider]
    w.heading(meta[0]!)
    const stored = await sessions[provider]().stored()
    if (stored) { w.status('ok', '', 'Signed in.'); w.field('expires', expiryText(stored.expires)); return 0 }
    return signedOut(meta[1]!)
  }

  if (subcommand === 'logout') {
    const provider = requireProvider(args.provider, 'logout')
    const meta: Record<AuthProviderKind, readonly [string, string?]> = {
      codex: ['codex', `the Codex CLI session in ${codexCliHome()} is untouched and may still be adopted.`],
      copilot: [COPILOT_PROVIDER, 'COPILOT_GITHUB_TOKEN, GH_TOKEN, and GITHUB_TOKEN in the environment are untouched.'],
      anthropic: ['anthropic'], kimi: ['kimi-code'], openrouter: ['openrouter'], xai: ['xai'], radius: ['radius'],
    }
    const [label, hint] = meta[provider]
    if (await sessions[provider]().logout()) { w.status('ok', '', `Removed the stored ${label} session.`); if (hint) w.hint(hint) }
    else w.status('warn', '', 'No stored session to remove.')
    return 0
  }

  throw new AuthCommandError(`Unknown auth command '${subcommand}'`)
}
