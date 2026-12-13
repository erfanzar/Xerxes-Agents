// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { lstat, mkdir, readFile, realpath, rename, rm, writeFile } from 'node:fs/promises'
import { homedir } from 'node:os'
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from 'node:path'

import { errMsg } from './webhookRelay.js'

export class WorkspaceFilesystemError extends Error {
  readonly path: string
  constructor(path: string, reason: string) {
    super(`workspace path ${JSON.stringify(path)} is unsafe: ${reason}`); this.name = 'WorkspaceFilesystemError'; this.path = path
  }
}

export interface WorkspaceFile { readonly path: string; readonly size: number }
export type WorkspaceChild =
  | { readonly kind: 'directory'; readonly path: string }
  | { readonly kind: 'file'; readonly file: WorkspaceFile }
  | { readonly kind: 'missing' }
  | { readonly kind: 'other'; readonly path: string }

export function normalizeWorkspacePath(path: string): string {
  if (typeof path !== 'string') throw new TypeError('workspace path must be a string')
  const trimmed = path.trim()
  if (!trimmed) throw new WorkspaceFilesystemError(path, 'must not be empty')
  if (trimmed.includes('\0')) throw new WorkspaceFilesystemError(path, 'must not contain a null byte')
  const expanded = trimmed === '~' ? homedir() : trimmed.startsWith('~/') || trimmed.startsWith('~\\') ? join(homedir(), trimmed.slice(2)) : trimmed
  return resolve(expanded)
}

export async function ensureWorkspaceDirectory(path: string, label: string): Promise<string> {
  const normalized = normalizeWorkspacePath(path)
  try { await lstat(normalized) } catch (error) {
    if (!hasCode(error, 'ENOENT')) throw fsErr(normalized, `cannot inspect ${label}`, error)
    try { await mkdir(normalized, { recursive: true }) } catch (e) { throw fsErr(normalized, `cannot create ${label}`, e) }
  }
  return requireWorkspaceDirectory(normalized, label, { allowRootSymlink: true })
}

export async function existingWorkspaceDirectory(path: string, label: string): Promise<string | undefined> {
  const normalized = normalizeWorkspacePath(path)
  try { await lstat(normalized) } catch (error) {
    if (hasCode(error, 'ENOENT')) return undefined
    throw fsErr(normalized, `cannot inspect ${label}`, error)
  }
  return requireWorkspaceDirectory(normalized, label, { allowRootSymlink: true })
}

export async function requireWorkspaceDirectory(path: string, label: string, options: { readonly allowRootSymlink?: boolean } = {}): Promise<string> {
  const normalized = normalizeWorkspacePath(path)
  let meta
  try { meta = await lstat(normalized) } catch (error) {
    if (hasCode(error, 'ENOENT')) throw new WorkspaceFilesystemError(normalized, `${label} does not exist`)
    throw fsErr(normalized, `cannot inspect ${label}`, error)
  }
  if (meta.isSymbolicLink() && !options.allowRootSymlink) throw new WorkspaceFilesystemError(normalized, `${label} must not be a symbolic link`)
  let canonical: string
  try { canonical = await realpath(normalized) } catch (error) { throw fsErr(normalized, `cannot resolve ${label}`, error) }
  try { meta = await lstat(canonical) } catch (error) { throw fsErr(canonical, `cannot inspect resolved ${label}`, error) }
  if (!meta.isDirectory()) throw new WorkspaceFilesystemError(normalized, `${label} must be a directory`)
  return canonical
}

export async function ensureWorkspaceChildDirectory(root: string, name: string, label: string): Promise<string> {
  const child = await inspectWorkspaceChild(root, name, label)
  if (child.kind === 'directory') return child.path
  const target = childPath(root, name, label)
  if (child.kind !== 'missing') throw new WorkspaceFilesystemError(target, `${label} must be a directory`)
  try { await mkdir(target) } catch (error) { if (!hasCode(error, 'EEXIST')) throw fsErr(target, `cannot create ${label}`, error) }
  const created = await inspectWorkspaceChild(root, name, label)
  if (created.kind !== 'directory') throw new WorkspaceFilesystemError(target, `${label} was not created as a directory`)
  return created.path
}

export async function inspectWorkspaceChild(root: string, name: string, label: string): Promise<WorkspaceChild> {
  const candidate = childPath(root, name, label)
  let meta
  try { meta = await lstat(candidate) } catch (error) {
    if (hasCode(error, 'ENOENT')) return { kind: 'missing' }
    throw fsErr(candidate, `cannot inspect ${label}`, error)
  }
  if (meta.isSymbolicLink()) throw new WorkspaceFilesystemError(candidate, `${label} must not be a symbolic link`)
  let canonical: string
  try { canonical = await realpath(candidate) } catch (error) { throw fsErr(candidate, `cannot resolve ${label}`, error) }
  assertWithin(root, canonical, label)
  return meta.isFile()
    ? { kind: 'file', file: { path: canonical, size: meta.size } }
    : meta.isDirectory() ? { kind: 'directory', path: canonical } : { kind: 'other', path: canonical }
}

export async function readWorkspaceFile(file: WorkspaceFile, label: string): Promise<string> {
  try { return await readFile(file.path, 'utf8') } catch (error) { throw fsErr(file.path, `cannot read ${label}`, error) }
}

export async function writeWorkspaceFileIfMissing(root: string, name: string, content: string, label: string): Promise<boolean> {
  const existing = await inspectWorkspaceChild(root, name, label), target = childPath(root, name, label)
  if (existing.kind === 'directory' || existing.kind === 'other') throw new WorkspaceFilesystemError(target, `${label} must be a regular file`)
  if (existing.kind === 'file') return false
  try { await writeFile(target, content, { encoding: 'utf8', flag: 'wx' }); return true } catch (error) {
    if (hasCode(error, 'EEXIST')) return false
    throw fsErr(target, `cannot seed ${label}`, error)
  }
}

export async function writeWorkspaceFile(root: string, name: string, content: string, label: string): Promise<string> {
  const existing = await inspectWorkspaceChild(root, name, label), target = childPath(root, name, label)
  if (existing.kind === 'directory' || existing.kind === 'other') throw new WorkspaceFilesystemError(target, `${label} must be a regular file`)
  const tmp = join(dirname(target), `.${basename(target)}.${crypto.randomUUID()}.tmp`)
  try { await Bun.write(tmp, content); await rename(tmp, target) } catch (error) { throw fsErr(target, `cannot write ${label}`, error) } finally {
    await rm(tmp, { force: true }).catch(() => undefined)
  }
  return target
}

export async function moveWorkspaceFile(root: string, sourceName: string, targetName: string, label: string): Promise<string> {
  const src = await inspectWorkspaceChild(root, sourceName, label)
  if (src.kind !== 'file') throw new WorkspaceFilesystemError(childPath(root, sourceName, label), `${label} must be a regular file`)
  const archiveLabel = `${label} archive`, dst = await inspectWorkspaceChild(root, targetName, archiveLabel), target = childPath(root, targetName, archiveLabel)
  if (dst.kind !== 'missing') throw new WorkspaceFilesystemError(target, `${archiveLabel} already exists`)
  try { await rename(src.file.path, target) } catch (error) { throw fsErr(src.file.path, `cannot archive ${label}`, error) }
  return target
}

export function requireWorkspaceFileSize(file: WorkspaceFile, maximum: number, label: string): void {
  if (file.size > maximum) throw new WorkspaceFilesystemError(file.path, `${label} exceeds the ${maximum}-byte limit`)
}

function childPath(root: string, name: string, label: string): string {
  if (!name || name.includes('\0') || basename(name) !== name || name === '.' || name === '..') {
    throw new WorkspaceFilesystemError(name, `${label} must use a single file or directory name`)
  }
  const candidate = resolve(root, name)
  assertWithin(root, candidate, label)
  return candidate
}

function assertWithin(root: string, candidate: string, label: string): void {
  const rel = relative(root, candidate)
  if (rel !== '' && (rel.startsWith(`..${sep}`) || rel === '..' || isAbsolute(rel))) {
    throw new WorkspaceFilesystemError(candidate, `${label} resolves outside workspace root ${root}`)
  }
}

const fsErr = (path: string, action: string, error: unknown): WorkspaceFilesystemError => new WorkspaceFilesystemError(path, `${action}: ${errMsg(error)}`)
const hasCode = (error: unknown, code: string): boolean => typeof error === 'object' && error !== null && 'code' in error && error.code === code
