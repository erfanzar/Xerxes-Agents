// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { existsSync, realpathSync } from 'node:fs'
import { mkdtemp, readdir, realpath, rm, stat } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from 'node:path'

import { runGit as runSafeGit } from '../core/git.js'
import { findCommandSandbox, type BoundCommandSandbox, type CommandSandbox } from '../security/commandSandbox.js'
import { inspectPatchTargets } from '../tools/applyPatchTool.js'
import type { ToolCall } from '../types/toolCalls.js'
import type { CheckFinding } from './resultChecks.js'

export const MAX_LOCKED_INPUTS = 2_000
const GIT_TIMEOUT_MS = 15_000
const PROTECTED_FOLDER_NAMES = new Set(['.git', '.hg', '.svn', 'node_modules', '.venv', 'venv'])
const FILE_WRITERS: Readonly<Record<string, string>> = {
  Write: 'file_path', WriteFile: 'file_path', AppendFile: 'file_path', Edit: 'file_path',
  FileEditTool: 'file_path', XlsxWriter: 'path', XlsxConvert: 'output_path', find_and_replace: 'file_path',
}
const CODING_FILE_TARGETS: Readonly<Record<string, readonly string[]>> = {
  delete_file: ['path'], move_file: ['source', 'destination'], copy_file: ['destination'], find_and_replace: ['file_path'],
}
const PATCH_REMOVES_FILE = /^(?:\*\*\*\s+(?:Delete File|Move to):|deleted file mode|rename (?:from|to) |\+\+\+ \/dev\/null)/m

export interface RunSafetyOptions {
  readonly outputFolder: string; readonly sandbox?: CommandSandbox
  readonly sandboxUnavailable?: string; readonly git?: boolean
  readonly isolatedCheck?: boolean
  readonly localAccess?: boolean
  readonly lockfile?: (path: string) => boolean
  /** Used only by isolated checks. Shared by the checks of one job, never by the owner's own builds. */
  readonly cacheFolder?: string
  /** The session's private scratch folder. Commands may write there; isolated checks never get it. */
  readonly scratchFolder?: string
}
export interface RunOutput { readonly path: string; readonly size: number; readonly modifiedAt: number }
export interface RunSafetyPort {
  toolDisposition(call: Pick<ToolCall, 'function'>): 'allow' | undefined
  commandSandbox(): BoundCommandSandbox | undefined
  approved(call: Pick<ToolCall, 'function'>): void
}

interface InputSnapshot {
  readonly files: ReadonlyMap<string, string>; readonly protectedFolders: readonly string[]
  readonly complete: boolean; readonly tracked?: ReadonlySet<string>; readonly untracked?: ReadonlySet<string>
}

const runGit = (cwd: string, args: readonly string[]): Promise<string | undefined> =>
  runSafeGit(args, { cwd, env: { GIT_OPTIONAL_LOCKS: '0' }, timeoutMs: GIT_TIMEOUT_MS, allowNonZero: true })
    .then(r => (r.exitCode === 0 ? r.stdout : undefined), () => undefined)
const splitNul = (text: string): string[] => text.split('\0').filter(Boolean)
const errorCode = (err: unknown): unknown => (typeof err === 'object' && err !== null && 'code' in err ? err.code : undefined)

async function signature(path: string): Promise<string | undefined> {
  try { const info = await stat(path); return `${info.size}:${info.mtimeMs}` } catch (err) {
    if (errorCode(err) === 'ENOENT') return undefined
    throw err
  }
}

async function snapshotGitFolder(root: string): Promise<InputSnapshot | undefined> {
  if ((await runGit(root, ['rev-parse', '--is-inside-work-tree']))?.trim() !== 'true') return undefined
  const [trackedOut, untrackedOut, gitDirsOut] = await Promise.all([
    runGit(root, ['ls-files', '-z', '--cached']),
    runGit(root, ['ls-files', '-z', '--others', '--exclude-standard']),
    runGit(root, ['rev-parse', '--absolute-git-dir', '--git-common-dir']),
  ])
  if (trackedOut === undefined || untrackedOut === undefined) return undefined
  const tracked = new Set(splitNul(trackedOut).map(p => resolve(root, p)))
  const untracked = new Set(splitNul(untrackedOut).map(p => resolve(root, p)))
  const files = new Map<string, string>()
  const untrackedList = [...untracked].slice(0, MAX_LOCKED_INPUTS)
  for (let i = 0; i < untrackedList.length; i += 32) {
    const batch = untrackedList.slice(i, i + 32)
    const sigs = await Promise.all(batch.map(signature))
    batch.forEach((p, idx) => { const s = sigs[idx]; if (s !== undefined) files.set(p, s) })
  }
  const protectedFolders = (await Promise.all([...PROTECTED_FOLDER_NAMES].map(async n => {
    const p = join(root, n)
    return (await stat(p).then(() => true, () => false)) ? p : undefined
  }))).filter((p): p is string => p !== undefined)
  for (const dir of (gitDirsOut ?? '').split('\n').map(l => l.trim()).filter(Boolean)) {
    const real = await realpath(resolve(root, dir)).catch(() => undefined)
    if (real && !protectedFolders.includes(real)) protectedFolders.push(real)
  }
  return { files, protectedFolders, complete: true, tracked, untracked }
}

async function snapshotFolder(root: string): Promise<InputSnapshot> {
  const files = new Map<string, string>()
  const protectedFolders: string[] = []
  const pending = [root]
  for (let folder = pending.pop(); folder !== undefined; folder = pending.pop()) {
    let entries
    try { entries = await readdir(folder, { withFileTypes: true }) } catch (err) {
      const code = errorCode(err)
      if (folder !== root && (code === 'EACCES' || code === 'EPERM')) { protectedFolders.push(folder); continue }
      throw err
    }
    for (const entry of entries) {
      const p = join(folder, entry.name)
      if (entry.isDirectory()) {
        if (PROTECTED_FOLDER_NAMES.has(entry.name)) protectedFolders.push(p)
        else pending.push(p)
      } else if (entry.isFile()) {
        if (files.size >= MAX_LOCKED_INPUTS) return { files, protectedFolders, complete: false }
        const val = await signature(p)
        if (val !== undefined) files.set(p, val)
      }
    }
  }
  return { files, protectedFolders, complete: true }
}

export class RunSafety implements RunSafetyPort {
  readonly outputFolder: string
  readonly sandboxUnavailable: string | undefined
  readonly #inputs: Map<string, string>
  readonly #protectedFolders: readonly string[]
  readonly #complete: boolean
  readonly #tracked: ReadonlySet<string> | undefined
  readonly #untracked: ReadonlySet<string> | undefined
  readonly #writable = new Set<string>()
  readonly #tempFolder: string
  readonly #sandbox: CommandSandbox | undefined
  readonly #isolatedCheck: boolean
  readonly #localAccess: boolean
  readonly #cacheFolder: string | undefined
  readonly #scratchFolder: string | undefined
  readonly #lockfile: RunSafetyOptions['lockfile']
  #bound: BoundCommandSandbox | undefined

  private constructor(outputFolder: string, snapshot: InputSnapshot, tempFolder: string, options: RunSafetyOptions) {
    this.outputFolder = outputFolder
    this.#inputs = new Map(snapshot.files)
    this.#isolatedCheck = options.isolatedCheck === true
    this.#localAccess = options.localAccess === true
    this.#cacheFolder = options.cacheFolder
    this.#scratchFolder = options.scratchFolder
    this.#lockfile = options.lockfile
    // Managed worktrees live *under* the common .git directory. That ancestor
    // isn't a tool target inside this checkout. Keep every internal guard,
    // including the checkout's own .git entry, and the canonical root check.
    this.#protectedFolders = this.#isolatedCheck
      ? snapshot.protectedFolders.filter(folder => !outputFolder.startsWith(folder + sep))
      : snapshot.protectedFolders
    this.#complete = snapshot.complete
    this.#tracked = snapshot.tracked
    this.#untracked = snapshot.untracked
    this.#tempFolder = tempFolder
    this.#sandbox = snapshot.complete ? options.sandbox : undefined
    this.sandboxUnavailable = !snapshot.complete
      ? `the folder has more than ${MAX_LOCKED_INPUTS.toLocaleString('en-US')} files, so its inputs can't be locked`
      : options.sandbox === undefined ? (options.sandboxUnavailable ?? 'no command sandbox is available') : undefined
  }

  static async start(options: RunSafetyOptions): Promise<RunSafety> {
    const outputFolder = await realpath(options.outputFolder)
    const [snapshot, tempFolder] = await Promise.all([
      (options.git === false ? Promise.resolve(undefined) : snapshotGitFolder(outputFolder)).then(s => s ?? snapshotFolder(outputFolder)),
      realpath(tmpdir()).then(dir => mkdtemp(join(dir, 'xerxes-run-'))),
    ])
    return new RunSafety(outputFolder, snapshot, tempFolder, options)
  }

  get gitMode(): boolean { return this.#tracked !== undefined }
  inputs(): string[] { return [...this.#inputs.keys()].map(p => relative(this.outputFolder, p)).sort() }

  async outputs(): Promise<RunOutput[] | undefined> {
    if (this.#untracked !== undefined) {
      const out = await runGit(this.outputFolder, ['ls-files', '-z', '--others', '--exclude-standard'])
      if (out === undefined) return undefined
      const written: RunOutput[] = []
      const newPaths = splitNul(out).map(p => resolve(this.outputFolder, p)).filter(p => !this.#untracked!.has(p))
      for (let i = 0; i < newPaths.length; i += 32) {
        const infos = await Promise.all(newPaths.slice(i, i + 32).map(async p => {
          try { const s = await stat(p); return { path: relative(this.outputFolder, p), size: s.size, modifiedAt: Math.round(s.mtimeMs) } } catch (err) {
            if (errorCode(err) !== 'ENOENT') throw err
            return undefined
          }
        }))
        for (const info of infos) if (info) written.push(info)
      }
      return written.sort((a, b) => b.modifiedAt - a.modifiedAt || a.path.localeCompare(b.path))
    }
    if (!this.#complete) return undefined
    const now = await snapshotFolder(this.outputFolder)
    if (!now.complete) return undefined
    const written: RunOutput[] = []
    for (const [p, val] of now.files) {
      if (this.#inputs.has(p)) continue
      const [size, modified] = val.split(':')
      written.push({ path: relative(this.outputFolder, p), size: Number(size), modifiedAt: Math.round(Number(modified)) })
    }
    return written.sort((a, b) => b.modifiedAt - a.modifiedAt || a.path.localeCompare(b.path))
  }

  commandSandbox(): BoundCommandSandbox | undefined {
    if (!this.#sandbox) return undefined
    if (this.#isolatedCheck) {
      // Verification is stricter than a normal Auto command. The source is
      // read-only, even for files the builder just created or was allowed to edit.
      return (this.#bound ??= this.#sandbox.bind({
        checkRoot: this.outputFolder, writable: [this.#tempFolder], readOnlyFolders: [],
        readOnlyFiles: [], tempFolder: this.#tempFolder, ...(this.#localAccess ? { localAccess: true } : {}),
        ...(this.#cacheFolder === undefined ? {} : { cacheFolder: this.#cacheFolder }), ...(this.#lockfile ? { lockfile: this.#lockfile } : {}),
      }))
    }
    return (this.#bound ??= this.#sandbox.bind({
      writable: [this.outputFolder, this.#tempFolder, ...(this.#scratchFolder === undefined ? [] : [this.#scratchFolder])], readOnlyFolders: this.#protectedFolders,
      readOnlyFiles: [...this.#inputs.keys()], tempFolder: this.#tempFolder,
    }))
  }

  #target(path: string): string {
    let existing = isAbsolute(path) ? path : resolve(this.outputFolder, path)
    const rest: string[] = []
    while (!existsSync(existing)) {
      const parent = dirname(existing)
      if (parent === existing) break
      rest.unshift(basename(existing))
      existing = parent
    }
    return join(realpathSync(existing), ...rest)
  }

  isOutputWrite(path: string): boolean {
    const target = this.#target(path)
    const inside = (folder: string) => target === folder || target.startsWith(folder + sep)
    if (!inside(this.outputFolder) || this.#protectedFolders.some(inside)) return false
    if (this.#tracked === undefined) return !this.#inputs.has(target)
    if (relative(this.outputFolder, target).split(sep).some(part => PROTECTED_FOLDER_NAMES.has(part))) return false
    if (this.#tracked.has(target) || this.#writable.has(target)) return true
    if (existsSync(target)) return false
    this.#writable.add(target)
    return true
  }

  toolDisposition(call: Pick<ToolCall, 'function'>): 'allow' | undefined {
    const { name, arguments: inputs } = call.function
    if (name === 'exec_command') return inputs.unsandboxed !== true && this.commandSandbox() !== undefined ? 'allow' : undefined
    if (name === 'CSVProcessor' || name === 'JSONProcessor') {
      return inputs.operation === (name === 'CSVProcessor' ? 'write' : 'save') && typeof inputs.file_path === 'string' && this.isOutputWrite(inputs.file_path) ? 'allow' : undefined
    }
    if (name === 'copy_file') return inputs.overwrite !== true && typeof inputs.destination === 'string' && this.isOutputWrite(inputs.destination) ? 'allow' : undefined
    if (name === 'ApplyPatchTool') {
      const patch = typeof inputs.patch === 'string' ? inputs.patch : ''
      if (!patch || PATCH_REMOVES_FILE.test(patch)) return undefined
      const targets = inspectPatchTargets(patch).writePaths
      return targets.length > 0 && targets.every(p => this.isOutputWrite(p)) ? 'allow' : undefined
    }
    const key = name === 'NotebookEditTool' ? 'notebook_path' : FILE_WRITERS[name]
    const p = key === undefined ? undefined : inputs[key]
    return typeof p === 'string' && this.isOutputWrite(p) ? 'allow' : undefined
  }

  approved(call: Pick<ToolCall, 'function'>): void {
    const { name, arguments: inputs } = call.function
    if (name === 'ApplyPatchTool') {
      if (typeof inputs.patch === 'string' && inputs.patch) for (const p of inspectPatchTargets(inputs.patch).writePaths) this.release(p)
      return
    }
    const codingTargets = CODING_FILE_TARGETS[name]
    if (codingTargets) {
      for (const k of codingTargets) if (typeof inputs[k] === 'string') this.release(inputs[k])
      return
    }
    const key = name === 'NotebookEditTool' ? 'notebook_path' : (name === 'CSVProcessor' || name === 'JSONProcessor') ? 'file_path' : FILE_WRITERS[name]
    const p = key === undefined ? undefined : inputs[key]
    if (typeof p === 'string') this.release(p)
  }

  release(path: string): void {
    const target = this.#target(path)
    if (this.#tracked !== undefined) this.#writable.add(target)
    if (this.#inputs.delete(target)) this.#bound = undefined
  }

  async inputFindings(): Promise<CheckFinding[]> {
    const entries = [...this.#inputs.entries()]
    const findings: CheckFinding[] = []
    for (let i = 0; i < entries.length; i += 32) {
      const batch = entries.slice(i, i + 32)
      const sigs = await Promise.all(batch.map(([p]) => signature(p)))
      batch.forEach(([p, before], idx) => {
        const now = sigs[idx], shown = relative(this.outputFolder, p)
        if (now === undefined) {
          findings.push({ code: 'input_modified', severity: 'error', path: shown, message: 'An input file was deleted; inputs stay read-only.' })
          this.#inputs.delete(p)
        } else if (now !== before) {
          findings.push({ code: 'input_modified', severity: 'error', path: shown, message: 'An input file was changed; inputs stay read-only. Write results to a new file.' })
          this.#inputs.set(p, now)
        }
      })
    }
    return findings
  }

  async dispose(): Promise<void> { await rm(this.#tempFolder, { recursive: true, force: true }) }
}

export class RunSafetyRegistry {
  readonly #find: () => ReturnType<typeof findCommandSandbox>
  #sandbox: ReturnType<typeof findCommandSandbox> | undefined
  readonly #runs = new Map<string, Promise<RunSafety>>()

  constructor(
    find: () => ReturnType<typeof findCommandSandbox> = () => findCommandSandbox(),
    private readonly scratchFor?: (sessionId: string) => string | undefined,
  ) { this.#find = find }

  forSession(sessionId: string, outputFolder: string, scope?: 'worker', localAccess = false, cacheFolder?: string, lockfile?: (path: string) => boolean): Promise<RunSafety> {
    const create = async () => {
      const found = await (this.#sandbox ??= this.#find())
      const scratchFolder = scope === 'worker' ? undefined : this.scratchFor?.(sessionId)
      return RunSafety.start({ outputFolder, ...(scratchFolder === undefined ? {} : { scratchFolder }), isolatedCheck: scope === 'worker', ...(scope === 'worker' && localAccess ? { localAccess } : {}), ...(scope === 'worker' && cacheFolder !== undefined ? { cacheFolder } : {}), ...(scope === 'worker' && lockfile ? { lockfile } : {}), ...(found.sandbox ? { sandbox: found.sandbox } : { sandboxUnavailable: found.reason }) })
    }
    // Ephemeral agents own and dispose their snapshot; never cache it here.
    if (scope === 'worker') return create()
    const key = `${sessionId}\0${outputFolder}`
    let run = this.#runs.get(key)
    if (!run) {
      run = create()
      this.#runs.set(key, run)
      run.catch(() => this.#runs.delete(key))
    }
    return run
  }

  async dispose(): Promise<void> {
    const runs = [...this.#runs.values()]
    this.#runs.clear()
    await Promise.all(runs.map(async r => (await r.catch(() => undefined))?.dispose()))
  }
}
