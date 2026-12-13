// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isIP } from 'node:net'
import { resolve } from 'node:path'

import { ConfigurationError } from '../core/errors.js'
import { isRecord } from '../core/parse.js'
import type { DaemonConfig } from '../daemon/config.js'
import type { DaemonWebSocketGatewayOptions } from '../daemon/websocketGateway.js'
import { CliWriter, createCliStyle, detectColorDepth } from '../runtime/cliStyle.js'

export const DEFAULT_WEBSOCKET_PORT = 11_996

export class RuntimeConnectionRequiredError extends Error {}

export const isFlagLikeToken = (word: string): boolean => /^-{1,2}[A-Za-z]/.test(word)
export const readStandardInput = async (): Promise<string> => (await new Response(Bun.stdin.stream()).text()).trim()
export const stringSetting = (value: unknown): string => (typeof value === 'string' ? value.trim() : '')

export function samplingParams(conn: { readonly temperature?: number; readonly topK?: number; readonly topP?: number }) {
  return {
    ...(conn.temperature === undefined ? {} : { temperature: conn.temperature }),
    ...(conn.topK === undefined ? {} : { topK: conn.topK }),
    ...(conn.topP === undefined ? {} : { topP: conn.topP }),
  }
}

export function reportCommandUsageError(error: Error, helpCommand: string): never {
  const writer = new CliWriter({
    style: createCliStyle(detectColorDepth({ isTTY: Boolean(process.stderr.isTTY) })),
    write: line => console.error(line),
  })
  writer.status('fail', 'error', error.message)
  writer.hint(`run '${helpCommand}' for usage.`)
  process.exit(1)
}

export function parsePromptArguments(words: readonly string[], command: string): string {
  const sep = words.indexOf('--')
  const flagged = (sep === -1 ? words : words.slice(0, sep)).find(isFlagLikeToken)
  if (flagged !== undefined) {
    const note = command === 'xerxes' && flagged === words[0] ? ' — write the separator twice, because bun consumes the first one' : ''
    reportCommandUsageError(
      new Error(`Unknown option '${flagged}'. To send dash-led text as a prompt, put it after '--'${note}: ${command} -- ${flagged}`),
      'xerxes --help',
    )
  }
  return (sep === -1 ? [...words] : [...words.slice(0, sep), ...words.slice(sep + 1)]).join(' ').trim()
}

export function optionalOptions<K extends string>(
  parsed: ReadonlyMap<string, string | undefined>,
  fields: Readonly<Record<K, string>>,
): Partial<Record<K, string>> {
  const result: Partial<Record<K, string>> = {}
  for (const [key, flag] of Object.entries(fields) as [K, string][]) {
    const value = parsed.get(flag)
    if (value !== undefined) result[key] = value
  }
  return result
}

export function isLoopbackHost(host: string): boolean {
  const norm = host.trim().toLowerCase()
  if (norm === 'localhost') return true
  const bare = norm.replace(/^\[|\]$/g, '')
  if (isIP(bare) === 4) return bare.startsWith('127.')
  return isIP(bare) === 6 && (bare === '::1' || bare === '0:0:0:0:0:0:0:1' || (bare.startsWith('::ffff:127.') && isIP(bare.slice(7)) === 4))
}

export function websocketPortSetting(value: unknown): number {
  if (value === undefined) return DEFAULT_WEBSOCKET_PORT
  const parsed = typeof value === 'number' ? value : typeof value === 'string' && /^\d+$/.test(value) ? Number.parseInt(value, 10) : Number.NaN
  if (!Number.isInteger(parsed)) throw new ConfigurationError('control.websocket_port', 'must be a finite integer')
  if (parsed < 0 || parsed > 65_535) throw new ConfigurationError('control.websocket_port', 'must be between 0 and 65535')
  return parsed
}

export function websocketOptions(config: DaemonConfig): DaemonWebSocketGatewayOptions {
  const host = stringSetting(config.control.websocket_host) || '127.0.0.1'
  const authToken = stringSetting(config.control.auth_token) || stringSetting(config.control.websocket_auth_token)
  if (!isLoopbackHost(host) && !authToken) {
    throw new ConfigurationError('control.auth_token', 'non-loopback WebSocket listeners require control.auth_token (or control.websocket_auth_token / XERXES_DAEMON_TOKEN)')
  }
  return { host, port: websocketPortSetting(config.control.websocket_port), ...(authToken ? { authToken } : {}) }
}

export function mergeChannelConfig(
  config: DaemonConfig,
  channel: string,
  settingsPatch: Record<string, unknown>,
  controlPatch?: Record<string, unknown>,
): DaemonConfig {
  const existing = config.channels[channel] ?? {}
  return {
    ...config,
    ...(controlPatch ? { control: { ...config.control, ...controlPatch } } : {}),
    channels: { ...config.channels, [channel]: { ...existing, type: channel, enabled: true, settings: { ...(isRecord(existing.settings) ? existing.settings : {}), ...settingsPatch } } },
  }
}

export async function runTui(
  entryDir: string,
  entryFile: string,
  resumeSessionId = '',
  launch: { readonly superagent?: boolean; readonly query?: string } = {},
): Promise<void> {
  if (!process.stdin.isTTY) throw new Error('The interactive TUI requires a terminal')
  const [{ resolveTuiEntry }, { daemonBuildIdForEntry }, { withTerminalWatchdog }] = await Promise.all([
    import('../runtime/distribution.js'),
    import('../daemon/sourceBuild.js'),
    import('../ui/lib/terminalModes.js'),
  ])
  const entry = resolveTuiEntry(entryDir)
  if (!entry) throw new Error('The OpenTUI bundle is missing. Run bun run build:ui or reinstall Xerxes.')
  const projectDirectory = resolve(process.cwd())
  const env: Record<string, string | undefined> = { ...process.env, XERXES_CWD: projectDirectory, XERXES_PROJECT_DIR: projectDirectory }
  const buildId = await daemonBuildIdForEntry(entryDir, entryFile)
  if (buildId) { env.XERXES_DAEMON_BUILD_ID = buildId; env.XERXES_EXPECTED_DAEMON_BUILD_ID = buildId }
  if (resumeSessionId) env.XERXES_TUI_RESUME = resumeSessionId
  if (launch.superagent) {
    env.XERXES_TUI_SUPERAGENT = '1'
    if (launch.query) env.XERXES_TUI_SUPERAGENT_QUERY = launch.query
    else delete env.XERXES_TUI_SUPERAGENT_QUERY
  } else {
    delete env.XERXES_TUI_SUPERAGENT
    delete env.XERXES_TUI_SUPERAGENT_QUERY
  }
  if (!env.XERXES_TUI_BUN_DAEMON?.trim() && !env.XERXES_BUN_DAEMON?.trim()) env.XERXES_TUI_BUN_DAEMON = entryFile
  const exitCode = await withTerminalWatchdog(() =>
    Bun.spawn([process.execPath, entry], { cwd: projectDirectory, env, stderr: 'inherit', stdin: 'inherit', stdout: 'inherit' }).exited,
  )
  if (exitCode !== 0) {
    console.error(`Xerxes TUI exited unexpectedly (code ${exitCode}); terminal state was restored.`)
    process.exitCode = exitCode
  }
}
