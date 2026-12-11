// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Native terminal notifications for the OpenTUI CLI (OSC 777 / OSC 99 / OSC 9,
 * tmux/screen DCS passthrough, BEL, and Apple Terminal osascript fallback).
 *
 * Emits standard terminal desktop-notification escape sequences so Rex.app,
 * Ghostty, iTerm2, Kitty, WezTerm, Warp, Windows Terminal, and Apple Terminal
 * deliver real OS top-right notification banners on task completion, approvals,
 * plan review, questions, and failures.
 */

export type TerminalNotifyProtocol = 'osc777' | 'osc99' | 'osc9' | 'osascript'

export interface TerminalNotifyOptions {
  readonly title: string
  readonly body: string
  /** Also emit ASCII BEL (`\x07`) as a separate write (compatibility + dock bounce). */
  readonly bell?: boolean
  /** Override environment variables for deterministic testing. */
  readonly env?: Readonly<Record<string, string | undefined>>
  /** Override platform for deterministic testing. */
  readonly platform?: NodeJS.Platform
  /** Override stdout writer for deterministic testing. */
  readonly write?: (chunk: string) => unknown
  /** Override macOS osascript launcher for deterministic testing. */
  readonly runOsascript?: (script: string) => void
  /** Whether stdout is a TTY (when false, nothing is emitted unless forced). */
  readonly isTTY?: boolean
}

export interface TerminalNotifyResult {
  readonly sent: boolean
  readonly protocol: TerminalNotifyProtocol
  readonly wrapped?: 'tmux' | 'screen'
  readonly sequence?: string
}

const MAX_TITLE_CHARS = 64
const MAX_BODY_CHARS = 160

function sanitizeSegment(raw: string, maxLen: number, stripSemicolon = false): string {
  let clean = raw
    .replaceAll(/\x1b\[[0-9;?]*[ -/]*[@-~]/g, ' ')
    .replaceAll(/\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)/g, ' ')
    .replaceAll(/[\x00-\x1f\x7f]/g, ' ')
    .replaceAll(/\s+/g, ' ')
    .trim()
  if (stripSemicolon) clean = clean.replaceAll(';', ':')
  if (clean.length > maxLen) clean = `${clean.slice(0, maxLen - 1)}…`
  return clean
}

/** Detect the best notification protocol for the current terminal emulator. */
export function detectTerminalNotifyProtocol(
  env: Readonly<Record<string, string | undefined>> = process.env,
  platform: NodeJS.Platform = process.platform,
): TerminalNotifyProtocol {
  const override = (env.XERXES_NOTIFY_PROTOCOL ?? '').trim().toLowerCase()
  if (override === 'osc777' || override === 'osc99' || override === 'osc9' || override === 'osascript') {
    return override
  }
  const termProgram = (env.TERM_PROGRAM ?? '').trim().toLowerCase()
  const term = (env.TERM ?? '').trim().toLowerCase()

  if (env.KITTY_WINDOW_ID || term.includes('kitty')) return 'osc99'
  if (
    termProgram === 'iterm.app'
    || termProgram === 'warpterminal'
    || termProgram === 'hyper'
    || Boolean(env.WT_SESSION)
  ) {
    return 'osc9'
  }
  if (
    termProgram === 'rex'
    || termProgram === 'ghostty'
    || Boolean(env.GHOSTTY_RESOURCES_DIR)
    || termProgram === 'wezterm'
    || Boolean(env.WEZTERM_EXECUTABLE)
    || /ghostty|wezterm|rxvt|foot/.test(term)
  ) {
    return 'osc777'
  }
  if (termProgram === 'apple_terminal' && platform === 'darwin') {
    return 'osascript'
  }
  // OSC 777 carries both title and body, is handled natively by libghostty/Rex,
  // WezTerm, VTE, Foot, and rxvt (including over SSH when TERM_PROGRAM is unset),
  // and is safely ignored by terminals that do not implement it.
  return 'osc777'
}

/** Wrap an escape sequence in tmux or GNU screen DCS passthrough when active. */
export function wrapMultiplexerPassthrough(
  sequence: string,
  env: Readonly<Record<string, string | undefined>> = process.env,
): { readonly sequence: string; readonly wrapped?: 'tmux' | 'screen' } {
  if (env.TMUX) {
    const doubled = sequence.replaceAll('\x1b', '\x1b\x1b')
    return { sequence: `\x1bPtmux;${doubled}\x1b\\`, wrapped: 'tmux' }
  }
  if (env.STY) {
    return { sequence: `\x1bP${sequence}\x1b\\`, wrapped: 'screen' }
  }
  return { sequence }
}

/** Build the raw terminal escape sequence for a desktop notification. */
export function formatTerminalNotificationSequence(
  protocol: Exclude<TerminalNotifyProtocol, 'osascript'>,
  rawTitle: string,
  rawBody: string,
  env: Readonly<Record<string, string | undefined>> = process.env,
): { readonly sequence: string; readonly wrapped?: 'tmux' | 'screen' } {
  const title = sanitizeSegment(rawTitle, MAX_TITLE_CHARS, protocol === 'osc777') || 'Xerxes'
  const body = sanitizeSegment(rawBody, MAX_BODY_CHARS, false) || title

  let raw: string
  if (protocol === 'osc99') {
    // Kitty desktop notification protocol (title chunk + final body chunk).
    raw = `\x1b]99;i=1:d=0:p=title;${title}\x1b\\\x1b]99;i=1:d=1:p=body;${body}\x1b\\`
  } else if (protocol === 'osc9') {
    const combined = body.toLowerCase().startsWith(title.toLowerCase()) ? body : `${title} — ${body}`
    raw = `\x1b]9;${sanitizeSegment(combined, MAX_BODY_CHARS)}\x07`
  } else {
    raw = `\x1b]777;notify;${title};${body}\x07`
  }
  return wrapMultiplexerPassthrough(raw, env)
}

function escapeAppleScriptString(value: string): string {
  return value.replaceAll('\\', '\\\\').replaceAll('"', '\\"')
}

function buildOsascriptNotification(rawTitle: string, rawBody: string): string {
  const title = escapeAppleScriptString(sanitizeSegment(rawTitle, MAX_TITLE_CHARS) || 'Xerxes')
  const body = escapeAppleScriptString(sanitizeSegment(rawBody, MAX_BODY_CHARS) || title)
  return `display notification "${body}" with title "${title}"`
}

function defaultRunOsascript(script: string): void {
  try {
    const bunGlobal = (globalThis as { Bun?: { spawn?: (cmd: string[], opts: Record<string, unknown>) => { unref?: () => void } } }).Bun
    if (typeof bunGlobal?.spawn === 'function') {
      const proc = bunGlobal.spawn(['osascript', '-e', script], {
        stdin: 'ignore',
        stdout: 'ignore',
        stderr: 'ignore',
      })
      proc.unref?.()
    }
  } catch {
    // Non-fatal: terminal bell still alerts the user.
  }
}

/** Check whether CLI notifications are disabled by environment variable. */
export function envDisablesTerminalNotifications(
  env: Readonly<Record<string, string | undefined>> = process.env,
): boolean {
  const raw = (env.XERXES_NOTIFICATIONS ?? '').trim().toLowerCase()
  return raw === '0' || raw === 'false' || raw === 'off' || raw === 'no'
}

/**
 * Emit a desktop notification from the CLI directly to the real stdout
 * (bypassing OpenTUI's guarded cell proxy) and optionally ring ASCII BEL.
 */
export function sendTerminalNotification(options: TerminalNotifyOptions): TerminalNotifyResult {
  const env = options.env ?? process.env
  const platform = options.platform ?? process.platform
  const protocol = detectTerminalNotifyProtocol(env, platform)
  const isTTY = options.isTTY ?? Boolean(process.stdout?.isTTY)
  if (!isTTY) {
    return { sent: false, protocol }
  }

  const write = options.write ?? ((chunk: string) => process.stdout.write(chunk))

  if (protocol === 'osascript') {
    const script = buildOsascriptNotification(options.title, options.body)
    ;(options.runOsascript ?? defaultRunOsascript)(script)
    if (options.bell) write('\x07')
    return { sent: true, protocol }
  }

  const formatted = formatTerminalNotificationSequence(protocol, options.title, options.body, env)
  write(formatted.sequence)
  if (options.bell) {
    write('\x07')
  }
  return {
    sent: true,
    protocol,
    ...(formatted.wrapped ? { wrapped: formatted.wrapped } : {}),
    sequence: formatted.sequence,
  }
}
