// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { stat } from 'node:fs/promises'
import { isAbsolute, join, normalize } from 'node:path'
import type { RunOutput } from '../runtime/runSafety.js'

export const TASK_OUTPUTS_KEY = 'task_outputs'
export const MAX_TASK_OUTPUTS = 500
export interface TaskOutputEntry { readonly path: string; readonly turn: number }
export interface TaskOutputFile extends TaskOutputEntry { readonly size: number; readonly modifiedAt: number }

const safeRelative = (path: unknown): path is string =>
  typeof path === 'string' && path.length > 0 && path.length <= 4096 && !isAbsolute(path)
  && !/[\x00-\x1f\x7f]/.test(path) && !normalize(path).split(/[\\/]/).includes('..')
const housekeeping = (path: string): boolean => path.split(/[\\/]/).some(s => s.startsWith('.') || s === '__pycache__')

export function taskOutputsOf(metadata: Readonly<Record<string, unknown>>): TaskOutputEntry[] {
  const raw = metadata[TASK_OUTPUTS_KEY]
  if (!Array.isArray(raw)) return []
  return raw.flatMap(item => {
    if (!item || typeof item !== 'object') return []
    const { path, turn } = item as Record<string, unknown>
    return safeRelative(path) && typeof turn === 'number' && Number.isInteger(turn) && turn >= 0 ? [{ path, turn }] : []
  })
}

export function withTurnOutputs(previous: readonly TaskOutputEntry[], written: readonly RunOutput[], turn: number): TaskOutputEntry[] {
  const known = new Map(previous.map(e => [e.path, e]))
  for (const f of written) if (safeRelative(f.path) && !housekeeping(f.path) && !known.has(f.path)) known.set(f.path, { path: f.path, turn })
  return [...known.values()].slice(-MAX_TASK_OUTPUTS)
}

export async function taskOutputFiles(cwd: string, entries: readonly TaskOutputEntry[]): Promise<TaskOutputFile[]> {
  const files = await Promise.all(entries.map(async entry => {
    try {
      const info = await stat(join(cwd, entry.path))
      return info.isFile() ? { ...entry, size: info.size, modifiedAt: Math.round(info.mtimeMs) } : undefined
    } catch (error) {
      const code = (error as NodeJS.ErrnoException).code
      if (code === 'ENOENT' || code === 'ENOTDIR') return undefined
      throw error
    }
  }))
  return files.filter((f): f is TaskOutputFile => f !== undefined).sort((a, b) => b.modifiedAt - a.modifiedAt || a.path.localeCompare(b.path))
}

export const taskOutputsPayload = (cwd: string, files: readonly TaskOutputFile[]): Record<string, unknown> => ({
  ok: true, cwd, outputs: files.map(f => ({ path: f.path, turn: f.turn, size: f.size, modified_at: f.modifiedAt })),
})
