// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { realpath } from 'node:fs/promises'
import { basename, dirname, isAbsolute, posix, relative, resolve, sep } from 'node:path'

import { ValidationError } from '../core/errors.js'
import { isRecord } from '../core/parse.js'

export type FileSyncDirection = 'pull' | 'push'
export type FileSyncLocation = 'local' | 'remote'

export interface FileSyncSpec {
  readonly localPath: string
  readonly remotePath: string
  readonly metadata?: Readonly<Record<string, unknown>>
}

export interface FileSyncStat { readonly size: number }
export interface FileSyncStatRequest { readonly direction: FileSyncDirection; readonly location: FileSyncLocation; readonly path: string }
export interface FileSyncCopyRequest {
  readonly destination: string
  readonly destinationLocation: FileSyncLocation
  readonly direction: FileSyncDirection
  readonly source: string
  readonly sourceLocation: FileSyncLocation
}

export interface FileSyncPorts {
  readonly copy: (request: FileSyncCopyRequest) => Promise<void> | void
  readonly resolveRemotePath?: (path: string) => Promise<string> | string
  readonly stat: (request: FileSyncStatRequest) => Promise<FileSyncStat | undefined> | FileSyncStat | undefined
}

export interface FileSyncOptions {
  readonly localRoot: string
  readonly remoteRoot: string
  readonly maxBytes?: number
}

export type FileSyncSkipReason = 'max_bytes_exceeded' | 'missing'

interface ResultBase {
  readonly direction: FileSyncDirection
  readonly localPath: string
  readonly metadata: Readonly<Record<string, unknown>>
  readonly remotePath: string
}

export interface FileSyncCopiedResult extends ResultBase { readonly bytes: number; readonly status: 'copied' }
export interface FileSyncSkippedResult extends ResultBase { readonly bytes: number; readonly reason: FileSyncSkipReason; readonly status: 'skipped' }
export interface FileSyncFailedResult extends ResultBase { readonly error: string; readonly status: 'failed' }
export type FileSyncResult = FileSyncCopiedResult | FileSyncFailedResult | FileSyncSkippedResult

export class FileSyncPathError extends ValidationError {
  constructor(field: string, value: string, root: string, reason: string) { super(field, reason, value, { root }) }
}

export const syncPush = (specs: readonly FileSyncSpec[], ports: FileSyncPorts, options: FileSyncOptions): Promise<FileSyncResult[]> =>
  sync('push', specs, ports, options)

export const syncPull = (specs: readonly FileSyncSpec[], ports: FileSyncPorts, options: FileSyncOptions): Promise<FileSyncResult[]> =>
  sync('pull', specs, ports, options)

interface PreparedSpec { readonly localPath: string; readonly metadata: Readonly<Record<string, unknown>>; readonly remotePath: string }
interface NormalizedOptions { readonly localRoot: string; readonly maxBytes: number | undefined; readonly remoteRoot: string }

const EMPTY_METADATA: Readonly<Record<string, unknown>> = Object.freeze({})

async function sync(direction: FileSyncDirection, specs: readonly FileSyncSpec[], ports: FileSyncPorts, options: FileSyncOptions): Promise<FileSyncResult[]> {
  if (!Array.isArray(specs)) throw new ValidationError('fileSyncSpecs', 'must be an array of file specifications', specs)
  if (!ports || typeof ports !== 'object' || typeof ports.copy !== 'function' || typeof ports.stat !== 'function') {
    throw new ValidationError('fileSyncPorts', 'must provide asynchronous or synchronous copy and stat functions', ports)
  }
  const normalized = await normalizeOptions(options)
  const results: FileSyncResult[] = []
  for (const spec of specs) results.push(await syncOne(direction, spec, ports, normalized))
  return results
}

async function syncOne(direction: FileSyncDirection, spec: FileSyncSpec, ports: FileSyncPorts, options: NormalizedOptions): Promise<FileSyncResult> {
  let prepared: PreparedSpec
  try { prepared = await prepareSpec(spec, ports, options) } catch (error) {
    return {
      direction, status: 'failed', metadata: EMPTY_METADATA, error: `path validation failed: ${syncError(error)}`,
      localPath: typeof spec?.localPath === 'string' ? spec.localPath : '<invalid local path>',
      remotePath: typeof spec?.remotePath === 'string' ? spec.remotePath : '<invalid remote path>',
    }
  }
  const base: ResultBase = { direction, localPath: prepared.localPath, remotePath: prepared.remotePath, metadata: prepared.metadata }
  const isPush = direction === 'push'
  let st: FileSyncStat | undefined
  try {
    st = await ports.stat({ direction, location: isPush ? 'local' : 'remote', path: isPush ? prepared.localPath : prepared.remotePath })
  } catch (error) { return { ...base, status: 'failed', error: `stat failed: ${syncError(error)}` } }
  if (st === undefined) return { ...base, status: 'skipped', bytes: 0, reason: 'missing' }
  if (st === null || typeof st !== 'object' || !Number.isSafeInteger(st.size) || st.size < 0) {
    return { ...base, status: 'failed', error: `invalid stat result: ${new ValidationError('fileSyncStat', 'size must be a non-negative safe integer', st).message}` }
  }
  if (options.maxBytes !== undefined && st.size > options.maxBytes) {
    return { ...base, status: 'skipped', bytes: st.size, reason: 'max_bytes_exceeded' }
  }
  try {
    await ports.copy(isPush
      ? { direction, source: prepared.localPath, sourceLocation: 'local', destination: prepared.remotePath, destinationLocation: 'remote' }
      : { direction, source: prepared.remotePath, sourceLocation: 'remote', destination: prepared.localPath, destinationLocation: 'local' })
  } catch (error) { return { ...base, status: 'failed', error: `copy failed: ${syncError(error)}` } }
  return { ...base, status: 'copied', bytes: st.size }
}

async function prepareSpec(spec: FileSyncSpec, ports: FileSyncPorts, options: NormalizedOptions): Promise<PreparedSpec> {
  if (!isRecord(spec)) throw new ValidationError('fileSyncSpec', 'must be an object containing localPath and remotePath', spec)
  const localResolved = resolveUnder(options.localRoot, spec.localPath, 'localPath', false)
  const remotePath = resolveUnder(options.remoteRoot, spec.remotePath, 'remotePath', true)
  const localPath = await containedLocalPath(options.localRoot, localResolved)
  await assertRemotePathContained(options.remoteRoot, remotePath, ports)
  if (spec.metadata !== undefined && !isRecord(spec.metadata)) {
    throw new ValidationError('fileSyncMetadata', 'must be a record when provided', spec.metadata)
  }
  return { localPath, remotePath, metadata: spec.metadata === undefined ? EMPTY_METADATA : Object.freeze({ ...spec.metadata }) }
}

async function normalizeOptions(options: FileSyncOptions): Promise<NormalizedOptions> {
  if (options === null || typeof options !== 'object') {
    throw new ValidationError('fileSyncOptions', 'must explicitly define localRoot and remoteRoot', options)
  }
  validatePathValue(options.localRoot, 'localRoot')
  if (!isAbsolute(options.localRoot)) throw new FileSyncPathError('localRoot', options.localRoot, options.localRoot, 'localRoot must be an absolute host path')
  const resolvedLocal = resolve(options.localRoot)
  let localRoot = resolvedLocal
  try { localRoot = await realpath(resolvedLocal) } catch { /* non-existent root allowed until sync */ }
  validatePathValue(options.remoteRoot, 'remoteRoot')
  if (!posix.isAbsolute(options.remoteRoot)) throw new FileSyncPathError('remoteRoot', options.remoteRoot, options.remoteRoot, 'remoteRoot must be an absolute POSIX sandbox path')
  if (options.maxBytes !== undefined && (!Number.isSafeInteger(options.maxBytes) || options.maxBytes < 0)) {
    throw new ValidationError('maxBytes', 'must be a non-negative safe integer when provided', options.maxBytes)
  }
  return { localRoot, maxBytes: options.maxBytes, remoteRoot: posix.resolve(options.remoteRoot) }
}

function resolveUnder(root: string, candidate: string, field: string, usePosix: boolean): string {
  validatePathValue(candidate, field)
  const isAbs = usePosix ? posix.isAbsolute : isAbsolute
  const res = usePosix ? posix.resolve : resolve
  const rel = usePosix ? posix.relative : relative
  const resolvedPath = isAbs(candidate) ? res(candidate) : res(root, candidate)
  assertContained(root, resolvedPath, field, candidate, rel)
  return resolvedPath
}

async function containedLocalPath(root: string, candidate: string): Promise<string> {
  try { await realpath(root) } catch (error) { if (isEnoent(error)) return candidate; throw error }
  try {
    const canonical = await realpath(candidate)
    assertContained(root, canonical, 'localPath', candidate, relative)
    return canonical
  } catch (error) { if (!isEnoent(error)) throw error }
  let ancestor = dirname(candidate)
  const missing = [basename(candidate)]
  while (true) {
    try {
      const canonical = await realpath(ancestor)
      assertContained(root, canonical, 'localPath', candidate, relative)
      return resolve(canonical, ...missing.reverse())
    } catch (error) {
      if (!isEnoent(error)) throw error
      const parent = dirname(ancestor)
      if (parent === ancestor) return candidate
      missing.push(basename(ancestor))
      ancestor = parent
    }
  }
}

async function assertRemotePathContained(root: string, candidate: string, ports: FileSyncPorts): Promise<void> {
  if (ports.resolveRemotePath === undefined) {
    throw new FileSyncPathError('remotePath', candidate, root, 'remote containment requires a resolveRemotePath port that resolves sandbox symlinks')
  }
  const [canonicalRoot, canonicalPath] = await Promise.all([ports.resolveRemotePath(root), ports.resolveRemotePath(candidate)])
  validatePathValue(canonicalRoot, 'remoteRoot')
  validatePathValue(canonicalPath, 'remotePath')
  if (!posix.isAbsolute(canonicalRoot) || !posix.isAbsolute(canonicalPath)) {
    throw new FileSyncPathError('remotePath', candidate, root, 'resolveRemotePath must return absolute POSIX paths')
  }
  assertContained(posix.resolve(canonicalRoot), posix.resolve(canonicalPath), 'remotePath', candidate, posix.relative)
}

const isEnoent = (error: unknown): boolean =>
  error !== null && typeof error === 'object' && 'code' in error && error.code === 'ENOENT'

function assertContained(root: string, candidate: string, field: string, value: string, relFn: (from: string, to: string) => string): void {
  const rel = relFn(root, candidate)
  if (rel === '..' || rel.startsWith(`..${sep}`) || rel.startsWith('../') || isAbsolute(rel) || posix.isAbsolute(rel)) {
    throw new FileSyncPathError(field, value, root, `${field} must remain inside its configured root`)
  }
}

function validatePathValue(value: string, field: string): void {
  if (typeof value !== 'string' || value.trim() === '' || value.includes('\0')) {
    throw new ValidationError(field, 'must be a non-empty path without NUL bytes', value)
  }
}

const syncError = (error: unknown): string => (error instanceof Error && error.message !== '' ? error.message : 'unknown error')
