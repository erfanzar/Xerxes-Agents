// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { readdir } from 'node:fs/promises'

import { errMsg } from './webhookRelay.js'
import { MAX_CONTEXT_FILE_BYTES, MarkdownAgentWorkspace, isDefaultWorkspaceFile } from './workspace.js'
import {
  WorkspaceFilesystemError, existingWorkspaceDirectory, inspectWorkspaceChild, normalizeWorkspacePath,
  readWorkspaceFile, requireWorkspaceFileSize, writeWorkspaceFile,
} from './workspaceFilesystem.js'

export const IMPORTABLE_FILES = ['AGENTS.md', 'SOUL.md', 'USER.md', 'MEMORY.md', 'TOOLS.md', 'IDENTITY.md'] as const
const LEGACY_DEFAULT_BYTES = 600

export class WorkspaceImportError extends Error {
  constructor(message: string) { super(message); this.name = 'WorkspaceImportError' }
}

export interface ImportResult {
  readonly conflicts: string[]
  readonly copied: string[]
  readonly skipped: string[]
  readonly source: string
  readonly target: string
}
export type WorkspaceImportResult = ImportResult
export interface ImportWorkspaceOptions { readonly dryRun?: boolean; readonly overwrite?: boolean; readonly targetWorkspace?: MarkdownAgentWorkspace }

/** Copy compatible workspace Markdown into a channel workspace. */
export async function importWorkspace(sourceDir: string, options: ImportWorkspaceOptions = {}): Promise<ImportResult> {
  try { return await importSafely(sourceDir, options) } catch (error) {
    if (error instanceof WorkspaceImportError) throw error
    throw new WorkspaceImportError(`workspace import failed: ${errMsg(error)}`)
  }
}

async function importSafely(sourceDir: string, options: ImportWorkspaceOptions): Promise<ImportResult> {
  const normSource = normalizeWorkspacePath(sourceDir)
  const source = await existingWorkspaceDirectory(normSource, 'workspace source directory')
  if (source === undefined) throw new WorkspaceImportError(`workspace source directory not found: ${normSource}`)
  const workspace = options.targetWorkspace ?? new MarkdownAgentWorkspace()
  const dryRun = options.dryRun ?? false, overwrite = options.overwrite ?? false
  if (!dryRun) await workspace.ensure()
  const targetRoot = await existingWorkspaceDirectory(workspace.path, 'workspace target directory')
  if (!dryRun && targetRoot === undefined) throw new WorkspaceImportError(`workspace target directory was not created: ${workspace.path}`)

  const result: ImportResult = { source, target: workspace.path, copied: [], skipped: [], conflicts: [] }
  const copyEntry = async (srcDir: string, dstDir: string | undefined, name: string, reportName: string, kind: string, allowDefault: boolean): Promise<boolean> => {
    const src = await inspectWorkspaceChild(srcDir, name, `source ${kind} ${name}`)
    if (src.kind !== 'file') return false
    requireWorkspaceFileSize(src.file, MAX_CONTEXT_FILE_BYTES, `source ${kind} ${name}`)
    const content = await readWorkspaceFile(src.file, `source ${kind} ${name}`)
    if (dstDir !== undefined) {
      const dst = await inspectWorkspaceChild(dstDir, name, `target ${kind} ${name}`)
      if (dst.kind === 'directory' || dst.kind === 'other') throw new WorkspaceFilesystemError(dst.path, `target ${kind} ${name} must be a regular file`)
      if (dst.kind === 'file' && !overwrite) {
        const isDef = allowDefault && (dst.file.size < LEGACY_DEFAULT_BYTES || (dst.file.size <= MAX_CONTEXT_FILE_BYTES && isDefaultWorkspaceFile(name, await readWorkspaceFile(dst.file, `target ${kind} ${name}`))))
        if (!isDef) { result.conflicts.push(reportName); return true }
      }
    }
    if (!dryRun) {
      if (dstDir === undefined) throw new WorkspaceImportError(`workspace target directory is unavailable: ${workspace.path}`)
      await writeWorkspaceFile(dstDir, name, content, `target ${kind} ${name}`)
    }
    result.copied.push(reportName)
    return true
  }

  for (const name of IMPORTABLE_FILES) {
    if (!(await copyEntry(source, targetRoot, name, name, 'workspace file', true))) result.skipped.push(name)
  }

  const srcMem = await inspectWorkspaceChild(source, 'memory', 'source workspace memory directory')
  if (srcMem.kind === 'directory') {
    let dstMem: string | undefined
    if (targetRoot !== undefined) {
      const m = await inspectWorkspaceChild(targetRoot, 'memory', 'target workspace memory directory')
      if (m.kind === 'directory') dstMem = m.path
      else if (!(m.kind === 'missing' && dryRun)) {
        throw new WorkspaceFilesystemError(m.kind === 'file' ? m.file.path : m.kind === 'missing' ? targetRoot : m.path, 'target workspace memory directory must be a directory')
      }
    }
    let names: string[]
    try { names = (await readdir(srcMem.path, { withFileTypes: true })).map(e => e.name).filter(n => n.endsWith('.md')).sort((a, b) => a.localeCompare(b)) } catch (error) {
      throw new WorkspaceImportError(`cannot list source workspace memory directory: ${errMsg(error)}`)
    }
    for (const name of names) await copyEntry(srcMem.path, dstMem, name, `memory/${name}`, 'workspace memory file', false)
  }
  return result
}
