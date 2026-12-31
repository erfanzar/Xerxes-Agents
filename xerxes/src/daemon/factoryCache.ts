// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { lstat, mkdir, readdir, realpath, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

const KEEP_MS = 7 * 86_400_000
/** `base` holds only what the untouched project compiled to. `verify` starts from it each round,
 * so nothing the builder wrote in an earlier round can answer for a later one. */
export type FactoryCacheKind = 'base' | 'build' | 'verify'

async function privateFolder(path: string): Promise<boolean> {
  await mkdir(path, { mode: 0o700 }).catch((error: NodeJS.ErrnoException) => { if (error.code !== 'EEXIST') throw error })
  const info = await lstat(path)
  // The temporary folder can be shared. Never build into a folder someone else prepared.
  return info.isDirectory() && (process.platform === 'win32' || (info.uid === process.getuid?.() && (info.mode & 0o077) === 0))
}

async function home(create: boolean): Promise<string | undefined> {
  const root = join(await realpath(tmpdir()), 'xerxes-darius')
  if (!create) return root
  return await privateFolder(root) ? root : undefined
}

/** A missing cache only makes a check slower, so any problem means running without one. */
export async function factoryCache(job: string, kind: FactoryCacheKind): Promise<string | undefined> {
  if (!/^[\w-]{1,128}$/.test(job)) return
  try {
    const root = await home(true)
    if (!root) return
    const folder = join(root, job), path = join(folder, kind)
    return await privateFolder(folder) && await privateFolder(path) ? path : undefined
  } catch { return }
}

const SWIFT_CACHES = ['swift', 'swift-modules']
/** Copy-on-write where the disk supports it. File times are kept, or compilers would rebuild everything. */
export async function resetFactoryCache(job: string, from: FactoryCacheKind, to: FactoryCacheKind, signal: AbortSignal): Promise<void> {
  const source = await factoryCache(job, from), target = await factoryCache(job, to)
  if (!source || !target) return
  await rm(target, { recursive: true, force: true })
  const flags = process.platform === 'darwin' ? ['-cRp'] : process.platform === 'linux' ? ['-a', '--reflink=auto'] : undefined
  if (!flags) return
  const copy = Bun.spawn(['/bin/cp', ...flags, source, target], { stdin: 'ignore', stdout: 'ignore', stderr: 'ignore', signal })
  const ok = await copy.exited === 0
  signal.throwIfAborted()
  // Clang writes its own full path into every compiled module and refuses one that moved, so Swift starts over.
  for (const name of SWIFT_CACHES) await rm(join(target, name), { recursive: true, force: true })
  // Half a cache is worse than none.
  if (!ok) await rm(target, { recursive: true, force: true })
}

export async function removeFactoryCache(job: string): Promise<void> {
  const root = await home(false).catch(() => undefined)
  if (root && /^[\w-]{1,128}$/.test(job)) await rm(join(root, job), { recursive: true, force: true }).catch(() => undefined)
}

/** Abandoned jobs never come back to clean up after themselves. */
export async function pruneFactoryCaches(now = Date.now()): Promise<void> {
  const root = await home(false).catch(() => undefined)
  if (!root) return
  for (const name of await readdir(root).catch(() => [])) {
    const info = await lstat(join(root, name)).catch(() => undefined)
    if (info?.isDirectory() && now - info.mtimeMs > KEEP_MS) await rm(join(root, name), { recursive: true, force: true }).catch(() => undefined)
  }
}
