// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { errorMessage } from '../../core/parse.js'
import { sshDestination } from '../../daemon/sshTarget.js'
import { probeRemote, quote, runCaptured, sshOptions, type RemoteRunner, type RemoteTarget } from './remote.js'

export interface ProviderCliStatus { readonly claude: boolean; readonly codex: boolean; readonly agy: boolean }
export interface EnsureRemoteProviderClisOptions { readonly includeAgy?: boolean }

export const AGY_REMOTE_INSTALL_URL = 'https://antigravity.google/cli/install.sh'
export const AGY_TERMS_URL = 'https://antigravity.google/terms/'
const PROBE = "console.log('XERXES_PROVIDER_CLIS '+JSON.stringify({claude:typeof Bun.which('claude')==='string',codex:typeof Bun.which('codex')==='string',agy:typeof Bun.which('agy')==='string'}))"
const PACKAGES = { claude: '@anthropic-ai/claude-code', codex: '@openai/codex' } as const

/** Safe POSIX-sh install command for `agy`: downloads to a temp file first, never `curl | bash`. */
export const remoteAgyInstallCommand = (): string => [
  'PATH="$HOME/.bun/bin:$HOME/.local/bin:$HOME/.claude/local:$HOME/.gemini/antigravity/bin:$PATH"; export PATH',
  'tmp="$(mktemp "${TMPDIR:-/tmp}/xerxes-agy-install.XXXXXX")"',
  'trap \'rm -f "$tmp"\' EXIT INT TERM',
  `curl -fsSL ${AGY_REMOTE_INSTALL_URL} -o "$tmp"`,
  'bash "$tmp"',
].join('; ')

export function parseProviderCliProbe(output: string): ProviderCliStatus {
  const line = output.split('\n').find(v => v.startsWith('XERXES_PROVIDER_CLIS '))
  if (!line) throw new Error('Provider CLI probe returned no status')
  const v = JSON.parse(line.slice('XERXES_PROVIDER_CLIS '.length)) as Record<string, unknown>
  return { claude: v.claude === true, codex: v.codex === true, agy: v.agy === true }
}

const runRemoteSh = (machine: RemoteTarget, cmd: string, signal: AbortSignal, run: RemoteRunner) =>
  run('ssh', [...sshOptions, '-T', '--', sshDestination(machine.target), `exec sh -c ${quote(cmd)}`], signal, 300_000)

/** Install missing automatic companions (`claude`, `codex`) on SSH host; `agy` requires explicit `includeAgy === true`. */
export async function ensureRemoteProviderClis(
  machine: RemoteTarget, signal: AbortSignal, run: RemoteRunner = runCaptured, options: EnsureRemoteProviderClisOptions = {},
): Promise<ProviderCliStatus> {
  const required: readonly ('claude' | 'codex' | 'agy')[] = options.includeAgy === true ? ['claude', 'codex', 'agy'] : ['claude', 'codex']
  const initial = parseProviderCliProbe(await probeRemote(machine, PROBE, signal, run))
  if (required.every(n => initial[n])) return initial
  const failures: string[] = []
  for (const name of required) {
    if (initial[name]) continue
    const cmd = name === 'agy' ? remoteAgyInstallCommand() : `PATH="$HOME/.bun/bin:$HOME/.local/bin:$PATH"; export PATH; bun install -g ${PACKAGES[name]}`
    try { await runRemoteSh(machine, cmd, signal, run) } catch (e) { failures.push(`${name}: ${errorMessage(e)}`) }
  }
  const verified = parseProviderCliProbe(await probeRemote(machine, PROBE, signal, run))
  const missing = required.filter(n => !verified[n])
  if (missing.length > 0) throw new Error(`Provider CLI installation did not make ${missing.join(', ')} executable${failures.length ? ` (${failures.join('; ')})` : ''}`)
  return verified
}

/** Explicitly install Google Antigravity CLI (`agy`) on the remote SSH host after user opt-in. */
export async function installRemoteAgyCli(machine: RemoteTarget, signal: AbortSignal, run: RemoteRunner = runCaptured): Promise<ProviderCliStatus> {
  const initial = parseProviderCliProbe(await probeRemote(machine, PROBE, signal, run))
  if (initial.agy) return initial
  await runRemoteSh(machine, remoteAgyInstallCommand(), signal, run)
  const verified = parseProviderCliProbe(await probeRemote(machine, PROBE, signal, run))
  if (!verified.agy) throw new Error(`Antigravity CLI (agy) installation on ${machine.alias} did not make agy executable. Installing Google Antigravity is subject to ${AGY_TERMS_URL}.`)
  return verified
}
