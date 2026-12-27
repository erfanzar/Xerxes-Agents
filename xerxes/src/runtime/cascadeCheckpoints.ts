// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { realpathSync } from 'node:fs'
import { chmod, mkdir, readFile, rename, rm, stat } from 'node:fs/promises'
import { basename, dirname, isAbsolute, relative, resolve } from 'node:path'
import { isMissingFileError } from '../core/atomicFs.js'
import { runGit } from '../core/git.js'
import { isRecord } from '../core/parse.js'
import { fileStateTracker, type FileStateTracker } from '../tools/fileState.js'
import { changedWorkspacePaths, defaultCommandRunner, type CommandRunner } from './changeGuard.js'
import { captureCodeCheckBaseline, extractPatchTargetPaths, type CheckFinding } from './resultChecks.js'

const DEFAULT_MAX_SNAPSHOT_FILE_BYTES = 16 * 1024 * 1024
const MAX_CHECKPOINT_FILES = 4096

export const READ_ONLY_INSPECTION_TOOL_NAMES: ReadonlySet<string> = new Set([
  'FileOutlineTool', 'GlobTool', 'GrepTool', 'ListDir', 'ReadFile', 'XlsxReader',
  'file_outline', 'file_outline_tool', 'glob_tool', 'grep_tool', 'list_dir', 'read_file',
])
const PATCH_MUTATING_TOOL_NAMES = new Set(['ApplyPatchTool', 'apply_patch', 'apply_patch_tool', 'git_apply_patch'])
const FILE_MUTATING_TOOL_NAMES = new Set([
  'AppendFile', 'ApplyPatchTool', 'Edit', 'FileEditTool', 'MultiEdit', 'NotebookEdit', 'NotebookEditTool', 'Write', 'WriteFile', 'XlsxConvert', 'XlsxWriter', 'PdfWriter',
  'PdfEditor', 'DocxWriter', 'SlidesWriter', 'OfficeEditor',
  'append_file', 'apply_patch', 'apply_patch_tool', 'edit_file', 'file_edit_tool', 'find_and_replace', 'git_apply_patch', 'notebook_edit_tool', 'replace_in_file', 'write_file',
])
const CSV_TOOL_NAMES = new Set(['CSVProcessor', 'csv_processor'])
const JSON_TOOL_NAMES = new Set(['JSONProcessor', 'json_processor'])

export const isReadOnlyInspectionTool = (toolName: string): boolean => READ_ONLY_INSPECTION_TOOL_NAMES.has(toolName)

export function extractMutatedToolPaths(toolName: string, inputs: Readonly<Record<string, unknown>>): string[] {
  if (READ_ONLY_INSPECTION_TOOL_NAMES.has(toolName)) return []
  const paths: string[] = [], seen = new Set<string>()
  const push = (v: unknown): void => { if (typeof v === 'string') { const t = v.trim(); if (t && !seen.has(t)) { seen.add(t); paths.push(t) } } }
  if (PATCH_MUTATING_TOOL_NAMES.has(toolName)) {
    const patch = inputs['patch'] ?? inputs['diff'] ?? inputs['patch_text']
    if (typeof patch === 'string' && patch) for (const target of extractPatchTargetPaths(patch)) push(target)
    push(inputs['file_path']); push(inputs['path']); return paths
  }
  if (toolName === 'XlsxConvert') { push(inputs['output_path']); return paths }
  if (CSV_TOOL_NAMES.has(toolName) || JSON_TOOL_NAMES.has(toolName)) {
    const op = typeof inputs['operation'] === 'string' ? inputs['operation'].trim() : ''
    if (CSV_TOOL_NAMES.has(toolName) && /^(?:write|convert)$/iu.test(op)) push(inputs['output_path'] ?? inputs['file_path'] ?? inputs['path'])
    else if (JSON_TOOL_NAMES.has(toolName) && /^save$/iu.test(op)) push(inputs['file_path'])
    return paths
  }
  if (!FILE_MUTATING_TOOL_NAMES.has(toolName)) return []
  push(inputs['file_path'] ?? inputs['output_path'] ?? inputs['path'] ?? inputs['notebook_path'])
  if (toolName === 'MultiEdit' && Array.isArray(inputs['edits'])) {
    for (const entry of inputs['edits']) if (isRecord(entry)) push(entry['file_path'] ?? entry['path'])
  }
  return paths
}

export interface FileStateSnapshot { readonly exists: boolean; readonly bytes?: Uint8Array; readonly mode?: number; readonly oversized?: boolean }
export interface CascadeAttemptSnapshot {
  readonly attempt: number; readonly errorCount: number; readonly warnCount: number
  readonly findings: readonly CheckFinding[]; readonly files: ReadonlyMap<string, FileStateSnapshot>
}
export interface CascadeRollbackResult {
  readonly restoredAttempt: number; readonly bestErrors: number; readonly lastErrors: number
  readonly revertedPaths: readonly string[]; readonly bestFindings: readonly CheckFinding[]; readonly notice: string
}
export interface WorkspaceCheckpointOptions { readonly sessionId?: string; readonly maxSnapshotFileBytes?: number; readonly commandRunner?: CommandRunner; readonly fileTracker?: FileStateTracker }
export interface RecordAttemptOptions {
  readonly additionalTouchedPaths?: readonly string[]; readonly escalationAction?: 'retry_local' | 'change_model' | 'ask_advisor' | 'stop'; readonly rollbackEnabled?: boolean
}

export const formatCascadeRollbackNotice = (bestErrors: number, lastErrors: number, revertedPaths: readonly string[]): string =>
  `[harness] Workspace restored to best prior attempt (had ${bestErrors} error(s) vs ${lastErrors} in last attempt; reverted ${revertedPaths.join(', ')})`

/** Per-turn in-memory workspace checkpoint & baseline tracker for `cascade.ts`. */
export class WorkspaceCheckpointManager {
  readonly workspaceRoot: string
  readonly #sessionId: string | undefined
  readonly #maxSnapshotBytes: number
  readonly #commandRunner: CommandRunner
  readonly #fileTracker: FileStateTracker
  readonly #preTurnFiles = new Map<string, FileStateSnapshot>()
  readonly #touchedPaths = new Set<string>()
  readonly #baselineFindings = new Set<string>()
  #beganTurn = false
  #attemptCount = 0
  #bestAttempt: CascadeAttemptSnapshot | undefined

  constructor(workspaceRoot: string, options: WorkspaceCheckpointOptions = {}) {
    this.workspaceRoot = canonicalPath(workspaceRoot)
    this.#sessionId = options.sessionId
    this.#maxSnapshotBytes = options.maxSnapshotFileBytes ?? DEFAULT_MAX_SNAPSHOT_FILE_BYTES
    this.#commandRunner = options.commandRunner ?? readOnlyGitRunner
    this.#fileTracker = options.fileTracker ?? fileStateTracker
  }

  get baselineFindings(): ReadonlySet<string> { return this.#baselineFindings }
  get touchedPaths(): readonly string[] { return [...this.#touchedPaths].sort((a, b) => a.localeCompare(b)) }
  get bestAttempt(): CascadeAttemptSnapshot | undefined { return this.#bestAttempt }

  async beginTurn(): Promise<void> {
    if (this.#beganTurn) return
    this.#beganTurn = true
    const dirtyPaths = await changedWorkspacePaths(this.workspaceRoot, { commandRunner: this.#commandRunner })
    if (dirtyPaths.length) await this.capturePreTurnPaths(dirtyPaths, { markTouched: false })
  }

  async capturePreTurnPaths(candidatePaths: readonly string[], options: { readonly markTouched?: boolean } = {}): Promise<void> {
    const newTargets: string[] = []
    for (const candidate of candidatePaths) {
      if (!candidate) continue
      const absolute = this.#resolveInsideWorkspace(candidate)
      if (absolute === undefined) continue
      if (!this.#preTurnFiles.has(absolute) && this.#preTurnFiles.size < MAX_CHECKPOINT_FILES) {
        const snap = await this.#snapshotFile(absolute)
        this.#preTurnFiles.set(absolute, snap)
        if (snap.exists && !snap.oversized) newTargets.push(absolute)
      }
      if (options.markTouched === true && this.#touchedPaths.size < MAX_CHECKPOINT_FILES) this.#touchedPaths.add(absolute)
    }
    if (newTargets.length) for (const fp of await captureCodeCheckBaseline(this.workspaceRoot, newTargets)) this.#baselineFindings.add(fp)
  }

  async noteBeforeToolExecution(toolName: string, inputs: Readonly<Record<string, unknown>>): Promise<void> {
    const mutated = extractMutatedToolPaths(toolName, inputs)
    if (mutated.length) await this.capturePreTurnPaths(mutated, { markTouched: true })
  }

  async recordAttemptAndMaybeRollback(findings: readonly CheckFinding[], options: RecordAttemptOptions = {}): Promise<CascadeRollbackResult | undefined> {
    this.#attemptCount += 1
    for (const rawPath of options.additionalTouchedPaths ?? []) {
      const abs = this.#resolveInsideWorkspace(rawPath)
      if (abs !== undefined && this.#touchedPaths.size < MAX_CHECKPOINT_FILES) this.#touchedPaths.add(abs)
    }
    if (this.#beganTurn) {
      for (const candidate of await changedWorkspacePaths(this.workspaceRoot, { commandRunner: this.#commandRunner })) {
        const abs = this.#resolveInsideWorkspace(candidate)
        if (abs === undefined || this.#touchedPaths.has(abs) || this.#touchedPaths.size >= MAX_CHECKPOINT_FILES) continue
        const pre = this.#preTurnFiles.get(abs)
        if (pre === undefined || !snapshotsEqual(pre, await this.#snapshotFile(abs))) this.#touchedPaths.add(abs)
      }
    }
    let errorCount = 0, warnCount = 0
    for (const f of findings) if (f.severity === 'error') errorCount += 1; else warnCount += 1
    if (errorCount === 0) return undefined

    const currentFiles = new Map<string, FileStateSnapshot>()
    for (const abs of this.#touchedPaths) currentFiles.set(abs, await this.#snapshotFile(abs))
    const currentSnapshot: CascadeAttemptSnapshot = { attempt: this.#attemptCount, errorCount, warnCount, findings: [...findings], files: currentFiles }
    const best = this.#bestAttempt
    if (best === undefined || errorCount < best.errorCount || (errorCount === best.errorCount && warnCount < best.warnCount)) {
      this.#bestAttempt = currentSnapshot; return undefined
    }
    if ((options.rollbackEnabled ?? true) === false) return undefined
    const isEscalating = options.escalationAction === 'change_model' || options.escalationAction === 'ask_advisor'
    if (!(errorCount > best.errorCount || (isEscalating && errorCount === best.errorCount && warnCount > best.warnCount))) return undefined

    const revertedPaths = await this.#restoreToAttempt(best, currentFiles)
    if (!revertedPaths.length) return undefined
    return {
      restoredAttempt: best.attempt, bestErrors: best.errorCount, lastErrors: errorCount,
      revertedPaths, bestFindings: best.findings, notice: formatCascadeRollbackNotice(best.errorCount, errorCount, revertedPaths),
    }
  }

  async #restoreToAttempt(targetAttempt: CascadeAttemptSnapshot, currentFiles: ReadonlyMap<string, FileStateSnapshot>): Promise<string[]> {
    const reverted: string[] = []
    for (const abs of this.#touchedPaths) {
      const desired = targetAttempt.files.get(abs) ?? this.#preTurnFiles.get(abs)
      if (desired === undefined || desired.oversized === true) continue
      const current = currentFiles.get(abs) ?? await this.#snapshotFile(abs)
      if (snapshotsEqual(desired, current)) continue
      await this.#applyFileSnapshot(abs, desired)
      reverted.push(relative(this.workspaceRoot, abs).replaceAll('\\', '/') || basename(abs))
    }
    return reverted.sort((a, b) => a.localeCompare(b))
  }

  async #applyFileSnapshot(absolute: string, desired: FileStateSnapshot): Promise<void> {
    const sid = this.#sessionId
    if (!desired.exists || desired.bytes === undefined) {
      await rm(absolute, { force: true })
      if (sid) this.#fileTracker.forget(sid, absolute)
      return
    }
    await mkdir(dirname(absolute), { recursive: true })
    const temporary = `${dirname(absolute)}/.${basename(absolute)}.${crypto.randomUUID()}.cascade-tmp`
    try {
      await Bun.write(temporary, desired.bytes)
      if (desired.mode !== undefined) await chmod(temporary, desired.mode)
      await rename(temporary, absolute)
    } catch (error) { await rm(temporary, { force: true }).catch(() => undefined); throw error }
    if (sid && this.#fileTracker.peek(sid, absolute) !== undefined) {
      try {
        const s = await stat(absolute)
        this.#fileTracker.record(sid, absolute, new TextDecoder('utf-8', { fatal: true }).decode(desired.bytes), { mtimeMs: s.mtimeMs, partialView: false, size: s.size })
      } catch { this.#fileTracker.forget(sid, absolute) }
    }
  }

  async #snapshotFile(absolute: string): Promise<FileStateSnapshot> {
    try {
      const info = await stat(absolute)
      if (!info.isFile()) return { exists: false }
      if (info.size > this.#maxSnapshotBytes) return { exists: true, mode: info.mode, oversized: true }
      return { exists: true, bytes: new Uint8Array(await readFile(absolute)), mode: info.mode }
    } catch (error) { if (isMissingFileError(error)) return { exists: false }; throw error }
  }

  #resolveInsideWorkspace(candidate: string): string | undefined {
    const resolved = canonicalPath(isAbsolute(candidate) ? candidate : resolve(this.workspaceRoot, candidate))
    if (resolved === this.workspaceRoot) return undefined
    const rel = relative(this.workspaceRoot, resolved)
    return !rel || rel.startsWith('..') || isAbsolute(rel) || rel.split(/[\\/]/u)[0] === '.git' ? undefined : resolved
  }
}

const readOnlyGitRunner: CommandRunner = (args, options) =>
  args[0] === 'git'
    ? runGit(['--no-optional-locks', ...args.slice(1)], { cwd: options.cwd, env: { GIT_OPTIONAL_LOCKS: '0' }, allowNonZero: true })
    : defaultCommandRunner(args, options)

function canonicalPath(target: string): string {
  const abs = resolve(target)
  try { return realpathSync(abs) } catch {
    const parent = dirname(abs)
    return parent === abs ? abs : resolve(canonicalPath(parent), basename(abs))
  }
}

function snapshotsEqual(left: FileStateSnapshot, right: FileStateSnapshot): boolean {
  if (left.exists !== right.exists) return false
  if (!left.exists) return true
  if (left.oversized || right.oversized) return left.oversized === right.oversized
  if (left.bytes === undefined || right.bytes === undefined) return left.bytes === right.bytes
  return Buffer.from(left.bytes.buffer, left.bytes.byteOffset, left.bytes.byteLength)
    .equals(Buffer.from(right.bytes.buffer, right.bytes.byteOffset, right.bytes.byteLength))
}
