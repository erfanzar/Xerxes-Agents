// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { open } from 'node:fs/promises'
import type { FileHandle } from 'node:fs/promises'

import { isMissingFileError } from './atomicFs.js'

const TORN_TAIL_SCAN_BYTES = 1024 * 1024

export interface JsonlEventLogResult<T> {
  readonly events: readonly T[]
  readonly truncatedTailBytes: number
}

export interface JsonlEventLogOptions<T> {
  readonly label: string
  readonly isValid: (value: unknown) => value is T
}

export function parseJsonlEventLog<T>(text: string, options: JsonlEventLogOptions<T>): JsonlEventLogResult<T> {
  const lines = text.split('\n'), events: T[] = []
  let truncatedTailBytes = 0
  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i]!
    if (!line.trim()) continue
    const isFinal = i === lines.length - 1
    let raw: unknown
    try { raw = JSON.parse(line) as unknown } catch {
      if (isFinal) { truncatedTailBytes = Buffer.byteLength(line, 'utf8'); break }
      throw new Error(`malformed ${options.label}`)
    }
    if (!options.isValid(raw)) {
      if (isFinal) { truncatedTailBytes = Buffer.byteLength(line, 'utf8'); break }
      throw new Error(`invalid ${options.label} record`)
    }
    events.push(raw)
  }
  return { events, truncatedTailBytes }
}

export async function truncateTornTail(path: string): Promise<number> {
  let handle: FileHandle
  try { handle = await open(path, 'r+') } catch (error) {
    if (isMissingFileError(error)) return 0
    throw error
  }
  try {
    const { size } = await handle.stat()
    if (size === 0) return 0
    const tail = Buffer.alloc(1)
    await handle.read(tail, 0, 1, size - 1)
    if (tail[0] === 0x0a) return 0
    const window = Math.min(size, TORN_TAIL_SCAN_BYTES)
    const buffer = Buffer.alloc(window)
    await handle.read(buffer, 0, window, size - window)
    const lastNewline = buffer.lastIndexOf(0x0a)
    const keep = lastNewline === -1 ? (window === size ? 0 : size) : size - window + lastNewline + 1
    if (keep === size) return 0
    await handle.truncate(keep)
    return size - keep
  } finally { await handle.close() }
}
