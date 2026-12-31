// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { dlopen, FFIType } from 'bun:ffi'
import { cp, lstat, mkdir, readdir, realpath, rename, rm } from 'node:fs/promises'
import { basename, dirname, isAbsolute, join, normalize } from 'node:path'
import { runGit } from '../core/git.js'
import { CHECK_SCRATCH } from '../security/commandSandbox.js'
import { isEnoent } from '../tools/pathSafety.js'

const DEPENDENCIES = 'node_modules'
/** Libraries often leave this one out of Git, and no cargo check can start without it. */
const CARGO_LOCK = 'Cargo.lock'
const SKIPPED = new Set([DEPENDENCIES, 'target', 'dist', 'coverage', 'venv', '__pycache__'])
const MAX_DEPTH = 6
const MAX_COPIES = 256
const MAX_FOLDERS = 20_000

export interface FactoryDependencyOptions {
  readonly source: string
  readonly checkout: string
  readonly signal?: AbortSignal
}

const statOf = (path: string) => lstat(path).catch(error => { if (isEnoent(error)) return undefined; throw error })

async function installedFolders(source: string, signal: AbortSignal | undefined): Promise<string[]> {
  const found: string[] = []
  let level = [''], seen = 0
  for (let depth = 0; depth < MAX_DEPTH && level.length; depth++) {
    const next: string[] = []
    for (const folder of level) {
      signal?.throwIfAborted()
      if (++seen > MAX_FOLDERS || found.length >= MAX_COPIES) return found
      const entries = await readdir(join(source, folder), { withFileTypes: true }).catch(() => [])
      // Another repository inside this one has its own ignore rules and is not in the checkout.
      if (folder && entries.some(entry => entry.name === '.git')) continue
      for (const entry of entries) {
        const path = folder ? `${folder}/${entry.name}` : entry.name
        if (entry.name === CARGO_LOCK && entry.isFile()) found.push(path)
        // A symbolic link is not a directory here, so a linked node_modules is never followed.
        if (!entry.isDirectory()) continue
        if (entry.name === DEPENDENCIES) found.push(path)
        else if (!entry.name.startsWith('.') && !SKIPPED.has(entry.name)) next.push(path)
      }
    }
    level = next
  }
  return found.slice(0, MAX_COPIES)
}

async function onlyIgnored(source: string, paths: readonly string[]): Promise<string[]> {
  if (!paths.length) return []
  const { exitCode, stdout } = await runGit(['-c', 'core.fsmonitor=false', '-c', 'core.quotePath=false', 'check-ignore', '--', ...paths], {
    cwd: source, env: { GIT_OPTIONAL_LOCKS: '0' }, allowNonZero: true, timeoutMs: 10_000,
  })
  if (exitCode !== 0 && exitCode !== 1) throw new Error('Cannot check which installed dependencies this project ignores.')
  const ignored = new Set(stdout.split('\n'))
  return paths.filter(path => ignored.has(path))
}

let clone: ((source: Uint8Array, destination: Uint8Array) => number) | undefined
/** One system call copies a whole folder on APFS. Blocks shared with the original split on the first write. */
function cloneFolder(source: string, destination: string): boolean {
  if (process.platform !== 'darwin') return false
  try {
    clone ??= (() => {
      const { symbols } = dlopen('/usr/lib/libSystem.B.dylib', { clonefile: { args: [FFIType.ptr, FFIType.ptr, FFIType.u32], returns: FFIType.i32 } })
      // 1 is CLONE_NOFOLLOW: a folder swapped for a link is not followed.
      return (from, to) => symbols.clonefile(from, to, 1)
    })()
    return clone(Buffer.from(`${source}\0`), Buffer.from(`${destination}\0`)) === 0
  } catch { return false }
}

async function copyFolder(source: string, destination: string, signal: AbortSignal | undefined): Promise<void> {
  if (cloneFolder(source, destination)) return
  await rm(destination, { recursive: true, force: true })
  if (process.platform === 'linux') {
    const child = Bun.spawn(['cp', '-a', '--reflink=auto', '--', source, destination], {
      stdin: 'ignore', stdout: 'ignore', stderr: 'ignore', ...(signal ? { signal } : {}),
    })
    if (await child.exited === 0) return
    signal?.throwIfAborted()
    await rm(destination, { recursive: true, force: true })
  }
  await cp(source, destination, {
    recursive: true, verbatimSymlinks: true, errorOnExist: true, force: false,
    filter: () => { signal?.throwIfAborted(); return true },
  })
}

/** The real folder that will hold a copy, or undefined if the checkout has no such folder of its own. */
async function parentInside(checkout: string, path: string): Promise<string | undefined> {
  const parent = join(checkout, dirname(path))
  return await realpath(parent).catch(() => undefined) === parent ? parent : undefined
}

/**
 * Give an isolated checkout its own copy of the project's installed packages.
 * Links between workspace packages are relative, so they reach the checkout's
 * packages and not the owner's. Returns the relative folders it created.
 */
export async function copyFactoryDependencies({ source, checkout, signal }: FactoryDependencyOptions): Promise<string[]> {
  signal?.throwIfAborted()
  const from = await realpath(source), to = await realpath(checkout)
  if (from === to) return []
  const copied: string[] = []
  for (const path of await onlyIgnored(from, await installedFolders(from, signal))) {
    signal?.throwIfAborted()
    const destination = join(to, path)
    try {
      if (!await parentInside(to, path)) continue
      if (await statOf(destination)) {
        // Left by a copy that was cut off, maybe halfway. Files that belong to the project itself stay.
        if ((await runGit(['ls-files', '-z', '--', path], { cwd: to, timeoutMs: 10_000 })).stdout) continue
        // The build may have updated its lockfile for a crate it added. That file is always whole.
        if (basename(path) === CARGO_LOCK) { copied.push(path); continue }
        await rm(destination, { recursive: true, force: true })
      }
      if (basename(path) === CARGO_LOCK) {
        const partial = `${destination}.${crypto.randomUUID()}.tmp`
        try { await cp(join(from, path), partial); await rename(partial, destination) } finally { await rm(partial, { force: true }) }
        copied.push(path)
        continue
      }
      await copyFolder(join(from, path), destination, signal)
      copied.push(path)
      // A Linux check can only be given a writable folder that already exists.
      if (process.platform === 'linux' && basename(path) === DEPENDENCIES) await mkdir(join(destination, CHECK_SCRATCH)).catch(() => undefined)
    } catch {
      // Only this call created the folder. A partial copy is worse than none.
      await rm(destination, { recursive: true, force: true }).catch(() => undefined)
      signal?.throwIfAborted()
    }
    // A clone blocks for its whole system call. Let other work run between folders.
    await new Promise(resolve => setImmediate(resolve))
  }
  return copied
}

/** Remove copies made above, and nothing else. */
export async function removeFactoryDependencies(checkout: string, paths: readonly string[]): Promise<void> {
  const root = await realpath(checkout)
  for (const path of paths) {
    if (isAbsolute(path) || normalize(path) !== path || path.split('/').includes('..') || ![DEPENDENCIES, CARGO_LOCK].includes(basename(path))) continue
    const info = await parentInside(root, path) ? await statOf(join(root, path)) : undefined
    if (!(basename(path) === DEPENDENCIES ? info?.isDirectory() : info?.isFile())) continue
    await rm(join(root, path), { recursive: true, force: true })
  }
}
