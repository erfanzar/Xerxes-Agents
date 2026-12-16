// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { appendFile, lstat, mkdir, readdir, stat } from 'node:fs/promises'
import { dirname, join, relative, sep } from 'node:path'

import { MarkdownAgentWorkspace } from '../channels/workspace.js'
import { isMissingFileError } from '../core/atomicFs.js'
import { ValidationError } from '../core/errors.js'
import { createUnifiedDiff } from './codingTools.js'
import { WorkspacePathResolver } from './pathSafety.js'

export interface WorkspaceFileMetadata { readonly bytes: number; readonly modified: number; readonly path: string }
export interface WorkspaceReadOptions { readonly maxBytes?: number }
export interface WorkspaceWriteOptions { readonly createDirs?: boolean }
export interface WorkspaceAppendOptions extends WorkspaceWriteOptions { readonly ensureNewline?: boolean }
export interface WorkspaceWriteResult { readonly bytes: number; readonly created: boolean; readonly path: string }
export interface WorkspaceAppendResult { readonly appendedBytes: number; readonly created: boolean; readonly path: string }

const ENCODER = new TextEncoder()
const DECODER = new TextDecoder()

export async function workspaceList(workspace: MarkdownAgentWorkspace = new MarkdownAgentWorkspace()): Promise<readonly WorkspaceFileMetadata[]> {
  const { root, paths } = await resolveWorkspace(workspace)
  const files: WorkspaceFileMetadata[] = []
  await collectFiles(root, root, files, paths)
  return files.sort((a, b) => a.path.localeCompare(b.path))
}

export async function workspaceRead(path: string, workspace: MarkdownAgentWorkspace = new MarkdownAgentWorkspace(), options: WorkspaceReadOptions = {}): Promise<string> {
  const { maxBytes } = options
  if (maxBytes !== undefined && (!Number.isInteger(maxBytes) || maxBytes < 0)) throw new ValidationError('maxBytes', 'must be a non-negative integer', maxBytes)
  const { target, existing } = await resolveTarget(path, workspace)
  if (existing === undefined) throw new WorkspaceFileNotFoundError(path)
  const content = await Bun.file(target).text()
  const totalBytes = ENCODER.encode(content).length
  if (maxBytes === undefined || totalBytes <= maxBytes) return content
  const visible = truncateUtf8(content, maxBytes)
  return `${visible}\n[... truncated; ${totalBytes - ENCODER.encode(visible).length} bytes elided]`
}

export async function workspaceWrite(path: string, content: string, workspace: MarkdownAgentWorkspace = new MarkdownAgentWorkspace(), options: WorkspaceWriteOptions = {}): Promise<WorkspaceWriteResult> {
  const { paths, target, existing } = await resolveTarget(path, workspace)
  await ensureParent(target, options.createDirs ?? true)
  await Bun.write(target, content)
  return { path: (await paths.relative(target)).replaceAll('\\', '/'), bytes: ENCODER.encode(content).length, created: existing === undefined }
}

export async function workspaceAppend(path: string, content: string, workspace: MarkdownAgentWorkspace = new MarkdownAgentWorkspace(), options: WorkspaceAppendOptions = {}): Promise<WorkspaceAppendResult> {
  const { paths, target, existing } = await resolveTarget(path, workspace)
  await ensureParent(target, options.createDirs ?? true)
  let prefix = ''
  if (existing !== undefined && options.ensureNewline !== false) {
    const previous = await Bun.file(target).text()
    if (previous && !previous.endsWith('\n')) prefix = '\n'
  }
  const payload = prefix + content
  await appendFile(target, payload, 'utf8')
  return { path: (await paths.relative(target)).replaceAll('\\', '/'), appendedBytes: ENCODER.encode(payload).length, created: existing === undefined }
}

export async function workspaceDiff(path: string, newContent: string, workspace: MarkdownAgentWorkspace = new MarkdownAgentWorkspace()): Promise<string> {
  const { target, existing } = await resolveTarget(path, workspace)
  const previous = existing === undefined ? '' : await Bun.file(target).text()
  return createUnifiedDiff(previous, newContent, path, path)
}

async function resolveWorkspace(workspace: MarkdownAgentWorkspace): Promise<{ readonly paths: WorkspacePathResolver; readonly root: string }> {
  await workspace.ensure()
  const paths = new WorkspacePathResolver(workspace.path)
  return { paths, root: await paths.resolve('.') }
}

async function resolveTarget(path: string, workspace: MarkdownAgentWorkspace) {
  const { paths } = await resolveWorkspace(workspace)
  const target = await paths.resolve(path)
  let existing: Awaited<ReturnType<typeof lstat>> | undefined
  try { existing = await lstat(target) } catch (error) { if (!isMissingFileError(error)) throw error }
  if (existing !== undefined && !existing.isFile()) throw new ValidationError('path', 'must refer to a regular file', path)
  return { paths, target, existing }
}

async function collectFiles(root: string, directory: string, files: WorkspaceFileMetadata[], paths: WorkspacePathResolver): Promise<void> {
  for (const entry of await readdir(directory, { withFileTypes: true })) {
    const target = join(directory, entry.name)
    if (paths.isPrivatePath(target)) continue
    const meta = await lstat(target)
    if (meta.isSymbolicLink()) continue
    if (meta.isDirectory()) { await collectFiles(root, target, files, paths); continue }
    if (meta.isFile()) files.push({ path: relative(root, target).split(sep).join('/'), bytes: meta.size, modified: meta.mtimeMs / 1_000 })
  }
}

async function ensureParent(target: string, createDirs: boolean): Promise<void> {
  const parent = dirname(target)
  if (createDirs) { await mkdir(parent, { recursive: true }); return }
  try {
    if (!(await stat(parent)).isDirectory()) throw new ValidationError('path', 'parent path must be a directory', parent)
  } catch (error) {
    if (isMissingFileError(error)) throw new ValidationError('path', 'parent directory does not exist and createDirs is false', target)
    throw error
  }
}

function truncateUtf8(text: string, maxBytes: number): string {
  const encoded = ENCODER.encode(text)
  let end = Math.min(maxBytes, encoded.length)
  while (end > 0 && ((encoded[end] ?? 0) & 0b1100_0000) === 0b1000_0000) end -= 1
  return DECODER.decode(encoded.subarray(0, end))
}

export class WorkspaceFileNotFoundError extends Error {
  constructor(path: string) { super(`workspace file not found: ${path}`); this.name = 'FileNotFoundError' }
}
