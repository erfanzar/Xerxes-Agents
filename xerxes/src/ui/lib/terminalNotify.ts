// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
export type TerminalNotifyProtocol = 'osc777' | 'osc99' | 'osc9' | 'osascript'

export interface TerminalNotifyOptions {
  readonly title: string
  readonly body: string
  readonly bell?: boolean
  readonly env?: Readonly<Record<string, string | undefined>>
  readonly platform?: NodeJS.Platform
  readonly write?: (chunk: string) => unknown
  readonly runOsascript?: (script: string) => void
  readonly isTTY?: boolean
}

export interface TerminalNotifyResult {
  readonly sent: boolean
  readonly protocol: TerminalNotifyProtocol
  readonly wrapped?: 'tmux' | 'screen'
  readonly sequence?: string
}

const MAX_TITLE_CHARS = 64, MAX_BODY_CHARS = 160

function sanitizeSegment(raw: string, maxLen: number, stripSemicolon = false): string {
  let clean = raw
    .replaceAll(/\x1b\[[0-9;?]*[ -/]*[@-~]/g, ' ')
    .replaceAll(/\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)/g, ' ')
    .replaceAll(/[\x00-\x1f\x7f]/g, ' ')
    .replaceAll(/\s+/g, ' ')
    .trim()
  if (stripSemicolon) clean = clean.replaceAll(';', ':')
  return clean.length > maxLen ? `${clean.slice(0, maxLen - 1)}…` : clean
}

export function detectTerminalNotifyProtocol(
  env: Readonly<Record<string, string | undefined>> = process.env,
  platform: NodeJS.Platform = process.platform,
): TerminalNotifyProtocol {
  const override = (env.XERXES_NOTIFY_PROTOCOL ?? '').trim().toLowerCase()
  if (override === 'osc777' || override === 'osc99' || override === 'osc9' || override === 'osascript') return override
  const tp = (env.TERM_PROGRAM ?? '').trim().toLowerCase(), term = (env.TERM ?? '').trim().toLowerCase()
  if (env.KITTY_WINDOW_ID || term.includes('kitty')) return 'osc99'
  if (tp === 'iterm.app' || tp === 'warpterminal' || tp === 'hyper' || Boolean(env.WT_SESSION)) return 'osc9'
  if (tp === 'rex' || tp === 'ghostty' || Boolean(env.GHOSTTY_RESOURCES_DIR) || tp === 'wezterm' || Boolean(env.WEZTERM_EXECUTABLE) || /ghostty|wezterm|rxvt|foot/.test(term)) return 'osc777'
  return tp === 'apple_terminal' && platform === 'darwin' ? 'osascript' : 'osc777'
}

export function wrapMultiplexerPassthrough(
  sequence: string,
  env: Readonly<Record<string, string | undefined>> = process.env,
): { readonly sequence: string; readonly wrapped?: 'tmux' | 'screen' } {
  if (env.TMUX) return { sequence: `\x1bPtmux;${sequence.replaceAll('\x1b', '\x1b\x1b')}\x1b\\`, wrapped: 'tmux' }
  if (env.STY) return { sequence: `\x1bP${sequence}\x1b\\`, wrapped: 'screen' }
  return { sequence }
}

export function formatTerminalNotificationSequence(
  protocol: Exclude<TerminalNotifyProtocol, 'osascript'>,
  rawTitle: string,
  rawBody: string,
  env: Readonly<Record<string, string | undefined>> = process.env,
): { readonly sequence: string; readonly wrapped?: 'tmux' | 'screen' } {
  const title = sanitizeSegment(rawTitle, MAX_TITLE_CHARS, protocol === 'osc777') || 'Xerxes'
  const body = sanitizeSegment(rawBody, MAX_BODY_CHARS, false) || title
  const raw = protocol === 'osc99'
    ? `\x1b]99;i=1:d=0:p=title;${title}\x1b\\\x1b]99;i=1:d=1:p=body;${body}\x1b\\`
    : protocol === 'osc9'
      ? `\x1b]9;${sanitizeSegment(body.toLowerCase().startsWith(title.toLowerCase()) ? body : `${title} — ${body}`, MAX_BODY_CHARS)}\x07`
      : `\x1b]777;notify;${title};${body}\x07`
  return wrapMultiplexerPassthrough(raw, env)
}

const escAppleScript = (v: string) => v.replaceAll('\\', '\\\\').replaceAll('"', '\\"')

function defaultRunOsascript(script: string): void {
  try {
    const bunGlobal = (globalThis as { Bun?: { spawn?: (cmd: string[], opts: Record<string, unknown>) => { unref?: () => void } } }).Bun
    bunGlobal?.spawn?.(['osascript', '-e', script], { stdin: 'ignore', stdout: 'ignore', stderr: 'ignore' }).unref?.()
  } catch { /* non-fatal */ }
}

export const envDisablesTerminalNotifications = (env: Readonly<Record<string, string | undefined>> = process.env): boolean =>
  /^(?:0|false|off|no)$/.test((env.XERXES_NOTIFICATIONS ?? '').trim().toLowerCase())

export function sendTerminalNotification(options: TerminalNotifyOptions): TerminalNotifyResult {
  const env = options.env ?? process.env, protocol = detectTerminalNotifyProtocol(env, options.platform ?? process.platform)
  if (!(options.isTTY ?? Boolean(process.stdout?.isTTY))) return { sent: false, protocol }
  const write = options.write ?? ((chunk: string) => process.stdout.write(chunk))
  if (protocol === 'osascript') {
    const title = escAppleScript(sanitizeSegment(options.title, MAX_TITLE_CHARS) || 'Xerxes')
    const body = escAppleScript(sanitizeSegment(options.body, MAX_BODY_CHARS) || title)
    ;(options.runOsascript ?? defaultRunOsascript)(`display notification "${body}" with title "${title}"`)
    if (options.bell) write('\x07')
    return { sent: true, protocol }
  }
  const formatted = formatTerminalNotificationSequence(protocol, options.title, options.body, env)
  write(formatted.sequence)
  if (options.bell) write('\x07')
  return { sent: true, protocol, ...(formatted.wrapped ? { wrapped: formatted.wrapped } : {}), sequence: formatted.sequence }
}
