// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { execFileSync } from 'node:child_process'

import { isWindows } from './hostPlatform.js'

export const isMissingProcessError = (error: unknown): boolean =>
  error instanceof Error && 'code' in error && error.code === 'ESRCH'

export function processIsAlive(pid: number): boolean {
  try { process.kill(pid, 0); return true } catch (error) { return !isMissingProcessError(error) }
}

export function processCommandProbe(pid: number, platform: NodeJS.Platform = process.platform): readonly [string, string[]] {
  if (isWindows(platform)) {
    const target = Number.isFinite(pid) ? Math.trunc(pid) : -1
    return ['powershell.exe', ['-NoProfile', '-NonInteractive', '-Command', `(Get-CimInstance Win32_Process -Filter "ProcessId=${target}").CommandLine`]]
  }
  return ['ps', ['-p', String(pid), '-o', 'command=']]
}

export function processCommand(pid: number, platform: NodeJS.Platform = process.platform): string {
  const [command, args] = processCommandProbe(pid, platform)
  try {
    return execFileSync(command, args, {
      encoding: 'utf8', timeout: 1_000, maxBuffer: 64_000, stdio: ['ignore', 'pipe', 'ignore'],
      ...(isWindows(platform) ? { windowsHide: true } : {}),
    }).trim()
  } catch { return '' }
}

export function processStartIdentity(pid: number, platform: NodeJS.Platform = process.platform): string {
  if (!Number.isSafeInteger(pid) || pid <= 0) return ''
  const windows = isWindows(platform)
  try {
    const value = execFileSync(windows ? 'powershell.exe' : 'ps', windows
      ? ['-NoProfile', '-NonInteractive', '-Command', `(Get-CimInstance Win32_Process -Filter "ProcessId=${pid}").CreationDate.ToUniversalTime().ToString("o")`]
      : ['-p', String(pid), '-o', 'lstart='], {
      encoding: 'utf8', timeout: 1_000, maxBuffer: 4_096, stdio: ['ignore', 'pipe', 'ignore'],
      env: { ...process.env, LC_ALL: 'C', TZ: 'UTC0' }, ...(windows ? { windowsHide: true } : {}),
    }).trim()
    return value ? `${platform}:${value}` : ''
  } catch { return '' }
}
