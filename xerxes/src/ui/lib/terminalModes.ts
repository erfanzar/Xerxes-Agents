// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { writeSync } from 'node:fs'

export const TERMINAL_MODE_RESET =
  "\x1b[0'z\x1b[0'{\x1b[?2026l\x1b[?2029l\x1b[?1016l\x1b[?1015l\x1b[?1006l\x1b[?1005l\x1b[?1003l\x1b[?1002l\x1b[?1001l\x1b[?1000l\x1b[?9l\x1b[?1004l\x1b[?2004l\x1b[?1049l\x1b[<u\x1b[>4m\x1b[0m\x1b[?25h"

type ResettableStream = Pick<NodeJS.WriteStream, 'isTTY' | 'write'> & { fd?: number }
export interface SttyResult { exitCode: number; stdout: string }
export type SttyRunner = (arguments_: readonly string[]) => SttyResult
export interface TerminalWatchdogOptions { stdinIsTTY?: boolean; platform?: NodeJS.Platform; runStty?: SttyRunner; resetModes?: () => boolean }
export interface TerminalRestoreResult { exactStateRestored: boolean; fallbackStateRestored: boolean; modesReset: boolean }
export interface TerminalWatchdog { readonly snapshot: string | null; restore: () => TerminalRestoreResult }

export function resetTerminalModes(stream: ResettableStream = process.stdout): boolean {
  if (!stream.isTTY) return false
  const fd = typeof stream.fd === 'number' ? stream.fd : stream === process.stdout ? 1 : undefined
  if (fd !== undefined) {
    try { writeSync(fd, TERMINAL_MODE_RESET); return true } catch { /* fall through */ }
  }
  try { stream.write(TERMINAL_MODE_RESET); return true } catch { return false }
}

const defaultSttyRunner: SttyRunner = args => {
  const res = Bun.spawnSync(['stty', ...args], { stdin: 'inherit', stdout: 'pipe', stderr: 'ignore' })
  return { exitCode: res.exitCode, stdout: new TextDecoder().decode(res.stdout) }
}

const validSttySnapshot = (value: string): string | null => {
  const s = value.trim()
  return s && s.length <= 4096 && !/[\0\r\n]/.test(s) ? s : null
}

export function createTerminalWatchdog(options: TerminalWatchdogOptions = {}): TerminalWatchdog {
  const runStty = options.runStty ?? defaultSttyRunner
  const resetModes = options.resetModes ?? (() => resetTerminalModes())
  const canUseStty = (options.stdinIsTTY ?? Boolean(process.stdin.isTTY)) && (options.platform ?? process.platform) !== 'win32'
  let snapshot: string | null = null
  if (canUseStty) {
    try { const cap = runStty(['-g']); if (cap.exitCode === 0) snapshot = validSttySnapshot(cap.stdout) } catch { /* ignore */ }
  }
  let restored: TerminalRestoreResult | null = null
  return {
    snapshot,
    restore: () => {
      if (restored) return restored
      let exactStateRestored = false, fallbackStateRestored = false, modesReset = false
      try {
        if (canUseStty && snapshot) { try { exactStateRestored = runStty([snapshot]).exitCode === 0 } catch { /* ignore */ } }
        if (canUseStty && !exactStateRestored) { try { fallbackStateRestored = runStty(['sane']).exitCode === 0 } catch { /* ignore */ } }
      } finally {
        try { modesReset = resetModes() } catch { /* ignore */ }
      }
      return (restored = { exactStateRestored, fallbackStateRestored, modesReset })
    },
  }
}

export async function withTerminalWatchdog<T>(run: () => Promise<T>, options: TerminalWatchdogOptions = {}): Promise<T> {
  const watchdog = createTerminalWatchdog(options)
  try { return await run() } finally { watchdog.restore() }
}
