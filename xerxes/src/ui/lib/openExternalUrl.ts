// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { spawn, type SpawnOptions } from 'node:child_process'
import { platform } from 'node:os'

export type OpenDependencies = { spawn?: typeof spawn; platform?: () => string }
const XDG_PLATFORMS = new Set(['linux', 'freebsd', 'openbsd', 'netbsd', 'dragonfly'])

export function parseSafeUrl(value: string): null | URL {
  if (!value || typeof value !== 'string') return null
  try {
    const parsed = new URL(value)
    return (parsed.protocol === 'http:' || parsed.protocol === 'https:') && parsed.hostname.trim() ? parsed : null
  } catch { return null }
}

export function openCommand(platformId: string): { command: string; args: readonly string[] } | null {
  if (platformId === 'darwin') return { command: 'open', args: [] }
  if (platformId === 'win32') return { command: 'explorer.exe', args: [] }
  return XDG_PLATFORMS.has(platformId) ? { command: 'xdg-open', args: [] } : null
}

export function openExternalUrl(rawUrl: string, dependencies: OpenDependencies = {}): boolean {
  const url = parseSafeUrl(rawUrl)
  const command = url ? openCommand(dependencies.platform?.() ?? platform()) : null
  if (!url || !command) return false
  try {
    const child = (dependencies.spawn ?? spawn)(command.command, [...command.args, url.toString()], { detached: true, stdio: 'ignore' } satisfies SpawnOptions)
    child.once('error', () => {})
    child.unref()
    return true
  } catch { return false }
}
