// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { claudeExecutable } from '../auth/claudeCodeLogin.js'
import { errorMessage } from '../core/parse.js'

export const CLAUDE_CODE_INSTALLER = 'https://claude.ai/install.sh'

export type ClaudeCodeMaintenance =
  | { readonly action: 'skipped'; readonly reason: string }
  | { readonly action: 'current' | 'updated' | 'installed'; readonly output: string }
  | { readonly action: 'failed'; readonly error: string }

export type CommandRunner = (argv: readonly string[], environment: Record<string, string>, timeoutMs: number, signal?: AbortSignal) => Promise<{ code: number; output: string }>

export interface ClaudeCodeMaintenanceOptions {
  readonly environment?: Readonly<Record<string, string | undefined>>
  readonly inUse: boolean; readonly platform?: NodeJS.Platform; readonly run?: CommandRunner; readonly signal?: AbortSignal
  readonly executable?: (environment: Readonly<Record<string, string | undefined>>) => string | undefined
}

const defaultRunner: CommandRunner = async (argv, env, timeoutMs, signal) => {
  if (signal?.aborted) return { code: 1, output: 'aborted' }
  const child = Bun.spawn([...argv], { env, stdin: 'ignore', stdout: 'pipe', stderr: 'pipe' })
  child.unref()
  const onAbort = (): void => { try { child.kill() } catch { /* already exited */ } }
  signal?.addEventListener('abort', onAbort, { once: true })
  const timer = setTimeout(() => { try { child.kill() } catch { /* already exited */ } }, timeoutMs)
  timer.unref?.()
  try {
    const [stdout, stderr, code] = await Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text(), child.exited])
    return { code, output: `${stdout}${stderr}`.trim() }
  } finally { clearTimeout(timer); signal?.removeEventListener('abort', onAbort) }
}

const lastLines = (out: string) => out.split('\n').filter(l => l.trim()).slice(-3).join(' · ').slice(0, 400)
const isOff = (v: string | undefined) => /^(0|off|false|no)$/i.test(v?.trim() ?? '')

export async function maintainClaudeCode(options: ClaudeCodeMaintenanceOptions): Promise<ClaudeCodeMaintenance> {
  const environment = options.environment ?? process.env
  if (isOff(environment.XERXES_CLAUDE_CODE_AUTOUPDATE)) return { action: 'skipped', reason: 'turned off by XERXES_CLAUDE_CODE_AUTOUPDATE' }
  if (!options.inUse) return { action: 'skipped', reason: 'no provider profile uses Claude Code' }
  const run = options.run ?? defaultRunner
  const env = Object.fromEntries(Object.entries(environment).filter((e): e is [string, string] => typeof e[1] === 'string'))
  const executable = (options.executable ?? claudeExecutable)(environment)
  try {
    if (executable) {
      const res = await run([executable, 'update'], env, 180_000, options.signal)
      if (res.code !== 0) return { action: 'failed', error: `claude update exited ${res.code}: ${lastLines(res.output)}` }
      return { action: /\bup to date\b/i.test(res.output) ? 'current' : 'updated', output: lastLines(res.output) }
    }
    if ((options.platform ?? process.platform) === 'win32') return { action: 'skipped', reason: 'Claude Code is not installed; install it from https://docs.claude.com/en/docs/claude-code/setup' }
    if (isOff(environment.XERXES_AUTO_INSTALL_CLAUDE_CODE) || isOff(environment.XERXES_AUTO_INSTALL_COMPANIONS)) return { action: 'skipped', reason: 'Claude Code is not installed and automatic install is off (XERXES_AUTO_INSTALL_CLAUDE_CODE)' }
    const res = await run(['bash', '-c', `set -o pipefail; curl -fsSL ${CLAUDE_CODE_INSTALLER} | bash`], env, 300_000, options.signal)
    return res.code === 0 ? { action: 'installed', output: lastLines(res.output) } : { action: 'failed', error: `Claude Code installer exited ${res.code}: ${lastLines(res.output)}` }
  } catch (error) { return { action: 'failed', error: errorMessage(error) } }
}
