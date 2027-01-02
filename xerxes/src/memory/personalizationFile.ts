// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { constants, type Stats } from 'node:fs'
import { lstat, mkdir, open } from 'node:fs/promises'
import { join } from 'node:path'
import { isImportSource, PROFILE_BYTES_LIMIT, PROFILE_CATEGORIES, PROFILE_NOTES_LIMIT, PROFILE_TEXT_LIMIT, type ProfileDraft, type ProfileNote } from '../client/personalization.js'
import { profileTextProblem } from '../client/personalizationRecall.js'
import { withFileLock } from '../session/daemonTranscript.js'
import { atomicWriteFile, isMissing, isPlainRecord, withKeyLock } from './shared.js'

export class PersonalizationError extends Error {
  constructor(readonly code: 'stale' | 'duplicate' | 'conflict' | 'invalid' | 'unavailable' | 'limit', message: string) {
    super(message)
  }
}

export function invalid(message = 'Invalid personal memory update.'): never { throw new PersonalizationError('invalid', message) }
export function fields(value: unknown, keys: string): asserts value is Record<string, unknown> {
  if (!isPlainRecord(value) || Object.keys(value).some(k => !keys.split(' ').includes(k))) invalid()
}
export function draft(value: unknown): ProfileDraft {
  fields(value, 'category scope text')
  const { text, scope } = value, category = PROFILE_CATEGORIES.find(c => c === value.category)
  if (!category || (scope !== 'global' && scope !== 'project') || typeof text !== 'string' || !text.trim() || text.length > PROFILE_TEXT_LIMIT) {
    invalid(`Choose a category and scope and enter a note of 1–${PROFILE_TEXT_LIMIT} characters.`)
  }
  const problem = profileTextProblem(text)
  if (problem) invalid(problem)
  return { text: text.trim(), category, scope }
}

// Version 1 stays readable by older apps while every note and the totals fit their smaller limits.
// Past those, an older app reports the profile as unavailable and leaves the file alone.
export const MAX_NOTES = PROFILE_NOTES_LIMIT, MAX_PENDING = 256, MAX_BLOCKED = 16384, MAX_OFF = 8192
const MAX_BYTES = PROFILE_BYTES_LIMIT
const digest = /^[a-f0-9]{64}$/
const uuid = /^[a-f0-9]{8}-[a-f0-9]{4}-4[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}$/
export interface Row { readonly project: string | null; readonly note: ProfileNote }
export interface ProfileFile {
  readonly version: 1
  revision: number
  enabled: boolean
  learning: boolean
  off: string[]
  notes: Row[]
  /** Always empty: notes save without review. Older apps still require the field. */
  readonly pending: readonly []
  blocked: string[]
}

function hashes(value: unknown, max: number): string[] {
  if (!Array.isArray(value) || value.length > max || value.some(v => typeof v !== 'string' || !digest.test(v)) || new Set(value).size !== value.length) invalid()
  return value
}

function rows(value: unknown, ids: Set<string>, pending: boolean): Row[] {
  if (!Array.isArray(value) || value.length > (pending ? MAX_PENDING : MAX_NOTES)) invalid()
  return value.map((row: unknown) => {
    fields(row, 'project note')
    const { note, project } = row
    fields(note, 'id createdAt updatedAt source text category scope')
    const { id, createdAt, updatedAt, source, text, category, scope } = note
    const parsed = draft({ text, category, scope })
    if (text !== parsed.text || (scope === 'global' ? project !== null : typeof project !== 'string' || !digest.test(project))
      || typeof id !== 'string' || !uuid.test(id) || ids.has(id)
      || typeof createdAt !== 'number' || typeof updatedAt !== 'number' || !Number.isSafeInteger(createdAt) || !Number.isSafeInteger(updatedAt)
      || createdAt < 0 || updatedAt < createdAt || updatedAt >= 8.64e15 || (pending && source !== 'chat')
      || (source !== 'manual' && source !== 'chat' && !isImportSource(source))) invalid()
    ids.add(id)
    return { project: project as string | null, note: { ...parsed, id, createdAt, updatedAt, source } }
  })
}

function decode(text: string): ProfileFile {
  const file: unknown = JSON.parse(text), ids = new Set<string>()
  fields(file, 'version revision enabled learning off notes pending blocked')
  const { revision, enabled, learning } = file
  if (file.version !== 1 || typeof revision !== 'number' || !Number.isSafeInteger(revision) || revision < 1
    || typeof enabled !== 'boolean' || typeof learning !== 'boolean') invalid()
  const notes = rows(file.notes, ids, false)
  rows(file.pending, ids, true)
  // Recall used to start off, so learning without recall means it was never turned on. This app never writes that pair.
  return { version: 1, revision, enabled: enabled || learning, learning, off: hashes(file.off, MAX_OFF), notes,
    pending: [], blocked: hashes(file.blocked, MAX_BLOCKED) }
}

export class PrivateReadError extends Error {
  constructor(readonly kind: 'unsafe' | 'large' | 'binary' | 'unreadable') { super(kind) }
}

function privateEntry(stat: Stats, mask: number): void {
  if (process.platform !== 'win32' && (stat.uid !== process.getuid?.() || (stat.mode & mask) !== 0)) throw new PrivateReadError('unsafe')
}

export async function directory(path: string, create: boolean, mask: number): Promise<boolean> {
  if (create) await mkdir(path, { mode: 0o700, recursive: true })
  let stat: Stats
  try { stat = await lstat(path) } catch (error) { if (!create && isMissing(error)) return false; throw error }
  if (!stat.isDirectory() || stat.isSymbolicLink()) throw new PrivateReadError('unsafe')
  privateEntry(stat, mask)
  return true
}

/** Reject aliases, non-regular files (including FIFOs), oversized and changing inputs. */
export async function readPrivateText(path: string, max: number, mask: number, checkParents?: () => Promise<boolean>): Promise<string | undefined> {
  let info: Stats
  try { info = await lstat(path) } catch (error) { if (isMissing(error)) return; throw error }
  if (!info.isFile() || info.isSymbolicLink() || info.nlink !== 1) throw new PrivateReadError('unsafe')
  if (info.size > max) throw new PrivateReadError('large')
  privateEntry(info, mask)
  const handle = await open(path, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK)
  try {
    const stat = await handle.stat()
    if (!stat.isFile() || stat.nlink !== 1 || stat.ino !== info.ino || stat.dev !== info.dev || stat.size !== info.size) throw new Error('File changed')
    privateEntry(stat, mask)
    if (checkParents) {
      if (!await checkParents()) throw new PrivateReadError('unsafe')
      const current = await lstat(path)
      if (!current.isFile() || stat.dev !== current.dev || stat.ino !== current.ino) throw new PrivateReadError('unsafe')
    }
    const bytes = Buffer.alloc(stat.size + 1)
    const { bytesRead } = await handle.read(bytes, 0, bytes.length, 0)
    if (bytesRead !== stat.size) throw new Error('Incomplete file')
    try { return new TextDecoder('utf-8', { fatal: true }).decode(bytes.subarray(0, bytesRead)) }
    catch { throw new PrivateReadError('binary') }
  } finally { await handle.close() }
}

const locks = new Map<string, Promise<void>>()

/** One owner-only document gives multi-scope edits/imports a single atomic commit point.
 * Do not use AgentMemory here: its files are discoverable by other runtimes and tools. */
export async function accessProfile<T>(home: string, write: boolean, operation: (file: ProfileFile) => T): Promise<T> {
  const dir = join(home, 'personalization'), path = join(dir, 'profile.json')
  try {
    return await withKeyLock(locks, path, async () => {
      const exists = await directory(home, write, 0o022) && await directory(dir, write, 0o077)
      const run = async () => {
        const text = exists ? await readPrivateText(path, MAX_BYTES, 0o077) : undefined
        let file: ProfileFile
        try {
          file = text === undefined ? { version: 1, revision: 0, enabled: true, learning: true, off: [], notes: [], pending: [], blocked: [] } : decode(text)
        } catch { throw new PersonalizationError('unavailable', 'Personal memory is damaged or from an unsupported version. The original was not changed.') }
        const before = file.revision, result = operation(file)
        if (write && file.revision !== before) {
          const data = `${JSON.stringify(file)}\n`
          if (!Number.isSafeInteger(file.revision) || Buffer.byteLength(data) > MAX_BYTES) throw new PersonalizationError('limit', 'Personal memory is full.')
          await atomicWriteFile(path, data, { mode: 0o600, ensureDir: false, sync: true })
        }
        return result
      }
      if (!write) return run()
      const lock = `${path}.lock`
      // withFileLock inspects an existing lock before stale recovery. Never follow a planted link.
      await readPrivateText(lock, 1024, 0o022)
      return withFileLock(lock, run, { waitMs: 2000, staleMs: 30_000 })
    })
  } catch (error) {
    if (error instanceof PersonalizationError) throw error
    throw new PersonalizationError('unavailable', 'Cannot safely access personal memory. Check file permissions and retry.')
  }
}
