// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { readdir, rm, stat } from 'node:fs/promises'
import { join } from 'node:path'
import { recallMemoryDirectory } from './paths.js'

export interface WipeCounts { bytes: number; files: number }
export interface WipeResult { ok: true; removed: WipeCounts }

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  let value = bytes, unit = 'B'
  for (const next of ['KiB', 'MiB', 'GiB']) { if (value < 1024) break; value /= 1024; unit = next }
  return `${value.toFixed(value >= 10 ? 0 : 1)} ${unit}`
}

async function measure(path: string): Promise<WipeCounts> {
  const entry = await stat(path).catch(() => undefined)
  if (!entry) return { bytes: 0, files: 0 }
  if (entry.isFile()) return { bytes: entry.size, files: 1 }
  if (!entry.isDirectory()) return { bytes: 0, files: 0 }
  let bytes = 0, files = 0
  for (const name of await readdir(path)) { const c = await measure(join(path, name)); bytes += c.bytes; files += c.files }
  return { bytes, files }
}

async function wipeAll(paths: readonly string[]): Promise<WipeResult> {
  const counts = await Promise.all(paths.map(async p => { const m = await measure(p); await rm(p, { force: true, recursive: true }); return m }))
  return { ok: true, removed: counts.reduce<WipeCounts>((a, c) => ({ bytes: a.bytes + c.bytes, files: a.files + c.files }), { bytes: 0, files: 0 }) }
}

export const memoryWipePaths = (home: string, projectRoot: string | undefined): string[] => [
  ...new Set([
    join(home, 'memory'), join(home, 'agent_memory'), join(home, 'projects'),
    recallMemoryDirectory(home), join(home, '.xerxes_memory'),
    ...(projectRoot ? [join(projectRoot, '.xerxes_memory')] : []),
  ]),
]
export const wipeMemoryStores = (home: string, projectRoot: string | undefined): Promise<WipeResult> => wipeAll(memoryWipePaths(home, projectRoot))
export const historyWipePaths = (sessionsDirectory: string, snapshotsDirectory: string): string[] => [sessionsDirectory, snapshotsDirectory]
export const wipeHistoryStores = (sessionsDirectory: string, snapshotsDirectory: string): Promise<WipeResult> => wipeAll(historyWipePaths(sessionsDirectory, snapshotsDirectory))
