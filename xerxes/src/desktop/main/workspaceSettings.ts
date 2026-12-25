// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { existsSync, mkdirSync, realpathSync } from 'node:fs'
import { homedir } from 'node:os'
import { isAbsolute, join } from 'node:path'

import { readCachedSync, writeAtomicSync } from './jsonStore.js'

interface ParsedWorkspaces {
  readonly workspace: string | null
  readonly directories: readonly string[]
}

const TAG = 'workspaces'
const isValidDir = (value: unknown): value is string =>
  typeof value === 'string' && isAbsolute(value) && !/[\x00-\x1f]/.test(value)

function parseWorkspaces(raw: string): ParsedWorkspaces {
  const value: unknown = JSON.parse(raw)
  if (!value || typeof value !== 'object') throw new Error('Invalid workspace settings')
  const record = value as { directories?: unknown; workspace?: unknown }
  const workspace = typeof record.workspace === 'string' && record.workspace ? record.workspace : null
  const rawPaths: unknown[] = [...(Array.isArray(record.directories) ? record.directories : []), record.workspace]
  return { workspace, directories: [...new Set(rawPaths.filter(isValidDir))] }
}

function readRecord(file: string): { readonly missing: boolean; readonly data: ParsedWorkspaces | null } {
  const res = readCachedSync(file, parseWorkspaces, TAG)
  if (res.ok) return { missing: false, data: res.value }
  return res.missing ? { missing: true, data: { workspace: null, directories: [] } } : { missing: false, data: null }
}

const trimSlash = (dir: string): string => dir.replace(/\/+$/, '') || '/'

function canonicalKey(dir: string): string {
  const clean = trimSlash(dir)
  try { return trimSlash(realpathSync(clean)) } catch { return clean }
}

function writeRecord(file: string, workspace: string | null, directories: readonly string[]): void {
  const payload = workspace ? { workspace, directories } : { directories }
  writeAtomicSync(file, `${JSON.stringify(payload)}\n`, {
    dirMode: 0o700, fileMode: 0o600, tag: TAG, cacheValue: { workspace, directories } satisfies ParsedWorkspaces,
  })
}

export function loadDesktopWorkspace(file: string): string | null {
  return readRecord(file).data?.workspace ?? null
}

/** The folder a first launch opens by itself. In the home folder: macOS asks before an app reads Documents or Desktop. */
export function defaultWorkspaceDirectory(env: Readonly<Record<string, string | undefined>> = process.env, home: string = homedir()): string {
  const configured = env.XERXES_DEFAULT_WORKSPACE?.trim()
  return configured && isValidDir(configured) ? configured : join(home, 'Xerxes')
}

/**
 * The saved folder, or the default one, created and saved, so nobody has to pick a folder before their first message.
 * Null when the saved list cannot be read or the folder cannot be created: the window then asks for one.
 */
export function openDesktopWorkspace(file: string, fallback: string = defaultWorkspaceDirectory()): string | null {
  const { data } = readRecord(file)
  if (!data) return null
  if (data.workspace) return data.workspace
  try {
    mkdirSync(fallback, { recursive: true })
    saveDesktopWorkspace(file, fallback)
  } catch (error) {
    console.error(`Could not open the default folder ${fallback}:`, error)
    return null
  }
  return loadDesktopWorkspace(file)
}

/** Recent-workspace list, or empty when the file cannot be read (startup-safe). */
export function loadDesktopWorkspaces(file: string): string[] {
  return [...(readRecord(file).data?.directories ?? [])]
}

export function localDesktopWorkspaces(file: string, exists: (path: string) => boolean = existsSync): string[] {
  return loadDesktopWorkspaces(file).filter(path => exists(path))
}

export function saveDesktopWorkspace(file: string, directory: string): void {
  if (!isAbsolute(directory) || /[\0\r\n]/.test(directory)) throw new Error('Choose an absolute workspace folder')
  const { data } = readRecord(file)
  if (!data) throw new Error('Could not read the saved workspace list; leaving it untouched')
  try { directory = realpathSync(directory) } catch { /* folder may not exist yet */ }
  // Last entry is most recently opened, including folders revisited from the switcher.
  writeRecord(file, directory, [...data.directories.filter(d => trimSlash(d) !== trimSlash(directory)), directory])
}

/** Remove a remembered local workspace folder from the sidebar list (never touches disk). */
export function removeDesktopWorkspace(file: string, directory: string, exists: (path: string) => boolean = existsSync): string[] {
  if (!isValidDir(directory)) throw new Error('Choose an absolute workspace folder')
  const { missing, data } = readRecord(file)
  if (!data) throw new Error('Could not read the saved workspace list; leaving it untouched')
  const rawTarget = trimSlash(directory)
  const resolvedTarget = canonicalKey(directory)
  const matches = (candidate: string): boolean => trimSlash(candidate) === rawTarget || canonicalKey(candidate) === resolvedTarget
  const remaining = data.directories.filter(path => !matches(path))
  const currentWorkspace = data.workspace && !matches(data.workspace) ? data.workspace : (remaining[0] ?? null)
  if (!missing || remaining.length > 0) writeRecord(file, currentWorkspace, remaining)
  return remaining.filter(path => exists(path))
}

/** Re-add a local workspace folder without changing the default launch workspace (Undo). */
export function rememberDesktopWorkspace(file: string, directory: string, exists: (path: string) => boolean = existsSync): string[] {
  if (!isValidDir(directory)) throw new Error('Choose an absolute workspace folder')
  const { data } = readRecord(file)
  if (!data) throw new Error('Could not read the saved workspace list; leaving it untouched')
  const target = exists(directory) ? canonicalKey(directory) : trimSlash(directory)
  const directories = [...new Set([...data.directories, target])]
  const workspace = data.workspace && isAbsolute(data.workspace) ? data.workspace : target
  writeRecord(file, workspace, directories)
  return directories.filter(path => exists(path))
}
