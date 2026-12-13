// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash } from 'node:crypto'
import { constants, watch, type FSWatcher } from 'node:fs'
import { lstat, open, realpath, stat } from 'node:fs/promises'
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from 'node:path'
import { isMissingFileError } from '../core/atomicFs.js'

const MAX_PATH_CHARS = 4_096, DEBOUNCE_MS = 50, CONTENT_SAMPLE_BYTES = 64 * 1024
export interface FileMonitorChange { readonly text: string; readonly identity: string }
export interface FileMonitorSource {
  open(workspace: string, path: string, onChange: (event: FileMonitorChange) => void, onError: (error: unknown) => void, signal?: AbortSignal): Promise<{ readonly path: string; readonly workspace: string; readonly close: () => void }>
}
interface FileState { readonly signature: string; readonly size: number; readonly mtimeMs: number }

const nativeFileMonitorSource: FileMonitorSource = {
  async open(workspace, path, onChange, onError, signal) {
    if (signal?.aborted) throw signal.reason ?? new Error('File monitor was aborted before opening')
    boundedPath(workspace, 'workspace')
    const root = await realpath(workspace)
    if (!(await stat(root)).isDirectory()) throw new Error(`Workspace is not a directory: ${workspace}`)
    const targetPath = await canonicalTarget(root, path), parent = dirname(targetPath), name = basename(targetPath)
    const pInfo = await stat(parent), parentId = `${pInfo.dev}:${pInfo.ino}`
    let state: FileState | undefined = await readValidatedState(root, targetPath)
    if (state === undefined) throw new Error(`Monitored file is not a regular file: ${path}`)
    const watchers: FSWatcher[] = []
    let poll: ReturnType<typeof setInterval> | undefined, timer: ReturnType<typeof setTimeout> | undefined
    let closed = false, pending = false, processing = false

    const close = (): void => {
      if (closed) return
      closed = true; pending = false
      if (timer !== undefined) { clearTimeout(timer); timer = undefined }
      if (poll !== undefined) { clearInterval(poll); poll = undefined }
      for (const w of watchers) w.close(); watchers.length = 0; signal?.removeEventListener('abort', close)
    }
    const fail = (err: unknown): void => { if (!closed) { try { onError(err) } catch {} finally { close() } } }
    const arm = (): void => { if (!closed && timer === undefined) { timer = setTimeout(() => { timer = undefined; void emit().catch(fail) }, DEBOUNCE_MS); timer.unref?.() } }
    const emit = async (): Promise<void> => {
      if (closed || !pending || processing) return
      pending = false; processing = true
      try {
        const cur = await stat(parent)
        if (`${cur.dev}:${cur.ino}` !== parentId) throw new Error('Monitored parent directory was replaced; closing file monitor')
        const next = await readValidatedState(root, targetPath)
        if (closed) return
        const prev = state
        if (!next) { if (prev) { state = undefined; onChange(eventFor('deleted', root, targetPath, prev)) }; return }
        const kind = !prev ? 'recreated' : prev.signature === next.signature ? undefined : 'changed'
        state = next
        if (kind) onChange(eventFor(kind, root, targetPath, next))
      } finally { processing = false; if (!closed && pending) arm() }
    }
    const schedule = (): void => { if (!closed) { pending = true; arm() } }

    try {
      if (process.platform === 'linux') { poll = setInterval(schedule, 250); poll.unref?.() }
      else {
        const add = (dir: string, exp: string): void => { const w = watch(dir, { persistent: false }, (_e, fn) => { if (!closed && (fn === null || fn.toString() === exp)) schedule() }); w.on('error', fail); watchers.push(w) }
        add(parent, name)
        if (dirname(parent) !== parent) add(dirname(parent), basename(parent))
      }
      signal?.addEventListener('abort', close, { once: true })
      if (signal?.aborted) { close(); throw signal.reason ?? new Error('File monitor was aborted while opening') }
      schedule()
    } catch (error) { close(); throw error }
    return Object.freeze({ path: targetPath, workspace: root, close })
  },
}

export { nativeFileMonitorSource }

async function canonicalTarget(root: string, value: string): Promise<string> {
  boundedPath(value, 'path')
  const requested = isAbsolute(value) ? resolve(value) : resolve(root, value), parent = await realpath(dirname(requested))
  assertInside(root, parent, 'Monitored path must stay inside the workspace')
  const lexical = join(parent, basename(requested)), info = await lstat(lexical)
  if (!info.isFile() && !info.isSymbolicLink()) throw new Error(`Monitored path is not a regular file: ${value}`)
  const canonical = await realpath(lexical)
  assertInside(root, canonical, 'Monitored path resolves outside the workspace')
  if (!(await stat(canonical)).isFile()) throw new Error(`Monitored path is not a regular file: ${value}`)
  return canonical
}

async function readValidatedState(workspace: string, lexical: string): Promise<FileState | undefined> {
  try {
    const canonical = await realpath(lexical)
    assertInside(workspace, canonical, 'Monitored path resolves outside the workspace')
    const file = await open(canonical, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK)
    try {
      assertInside(workspace, await realpath(canonical), 'Monitored path resolves outside the workspace')
      const info = await file.stat()
      if (!info.isFile()) return undefined
      const hash = createHash('sha256'), buf = Buffer.allocUnsafe(CONTENT_SAMPLE_BYTES)
      const sample = async (pos: number, len: number): Promise<void> => {
        for (let off = 0; off < len;) { const { bytesRead } = await file.read(buf, 0, Math.min(buf.length, len - off), pos + off); if (!bytesRead) break; hash.update(buf.subarray(0, bytesRead)); off += bytesRead }
      }
      if (info.size <= 2 * CONTENT_SAMPLE_BYTES) await sample(0, info.size)
      else { await sample(0, CONTENT_SAMPLE_BYTES); await sample(info.size - CONTENT_SAMPLE_BYTES, CONTENT_SAMPLE_BYTES) }
      const mtimeMs = typeof info.mtimeMs === 'number' ? info.mtimeMs : 0
      return { signature: `${info.dev}:${info.ino}:${info.size}:${mtimeMs}:${hash.digest('hex')}`, size: info.size, mtimeMs }
    } finally { await file.close() }
  } catch (error) { if (isMissingFileError(error)) return undefined; throw error }
}

function eventFor(kind: 'changed' | 'deleted' | 'recreated', workspace: string, path: string, state: FileState): FileMonitorChange {
  const rel = relative(workspace, path) || basename(path)
  return { text: JSON.stringify({ event: kind, path: rel, size: kind === 'deleted' ? null : state.size, mtime_ms: kind === 'deleted' ? null : state.mtimeMs }), identity: `${workspace}\u0000${rel}\u0000${kind}\u0000${state.signature}` }
}
function boundedPath(v: string, field: string): void {
  if (typeof v !== 'string' || !v || v.length > MAX_PATH_CHARS || /[\0\r\n]/.test(v)) throw new Error(`${field} must be a bounded path without control characters`)
  if (!isAbsolute(v) && v.split(/[\\/]+/).includes('..')) throw new Error(`${field} must not contain parent traversal`)
}
function assertInside(root: string, candidate: string, msg: string): void {
  const rest = relative(root, candidate); if (isAbsolute(rest) || rest === '..' || rest.startsWith(`..${sep}`)) throw new Error(msg)
}
