// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { realpathSync } from 'node:fs'
import { lstat, realpath, stat } from 'node:fs/promises'
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from 'node:path'

import { ValidationError } from '../core/errors.js'
import { errorMessage } from '../core/parse.js'
import { xerxesHome } from '../daemon/paths.js'
import { currentHiddenFolders, currentLentFiles } from '../security/hiddenFolders.js'

export class WorkspacePathError extends ValidationError {
  constructor(candidate: string, message: string) { super('path', message, candidate) }
}

export class WorkspacePathResolver {
  private readonly fallbackRoot: string
  private readonly privatePaths: readonly string[]
  constructor(
    root: string = process.cwd(),
    private readonly activeRoot?: () => string | undefined,
    private readonly readOnlyRoots: readonly string[] = [],
  ) {
    if (!root.trim()) throw new ValidationError('workspace_root', 'must not be empty', root)
    this.fallbackRoot = resolve(root)
    // The workspace can be HOME itself, or contain a custom XERXES_HOME.
    // Bind both spellings once, not a filesystem lookup for every glob entry.
    const home = xerxesHome(), daemon = join(home, 'daemon')
    this.privatePaths = [...new Set([
      join(home, 'personalization'), join(physicalAncestor(home), 'personalization'),
      join(daemon, 'desktop-personal.key'), join(physicalAncestor(daemon), 'desktop-personal.key'),
    ].map(pathKey))]
  }

  get root(): string { return resolve(this.activeRoot?.() ?? this.fallbackRoot) }

  /** For absolute children of already resolved parents in directory walkers.
   * User input must still pass resolve/recheck (including aliases). */
  isPrivatePath(absolute: string): boolean {
    const key = pathKey(absolute)
    return this.privatePaths.some(p => key === p || key.startsWith(p + sep) || (p.endsWith('.key') && key.startsWith(p + '.'))) || inHiddenFolder(key)
  }

  /** Tree operations like cp/rm do not resolve individual descendants. */
  assertPublicTree(absolute: string): void {
    const key = pathKey(absolute)
    if (this.privatePaths.some(p => isWithinRoot(key, p))) {
      throw new WorkspacePathError(absolute, 'cannot operate on a tree containing private Desktop data')
    }
    if (inHiddenFolder(key) || currentHiddenFolders().some(p => isWithinRoot(key, pathKey(p)))) {
      throw new WorkspacePathError(absolute, 'contains something the person keeps private from cloud models')
    }
  }

  private check(absolute: string): string {
    if (inHiddenFolder(pathKey(absolute))) throw new WorkspacePathError(absolute, 'is something the person keeps private from cloud models')
    if (this.isPrivatePath(absolute)) throw new WorkspacePathError(absolute, 'private Desktop data is not accessible to tools')
    return absolute
  }

  async resolve(candidate: string): Promise<string> { return this.resolveUnder(candidate, await this.canonicalRoot()) }

  async resolveReadable(candidate: string): Promise<string> {
    const normalized = validateCandidate(candidate)
    if (isAbsolute(normalized) && this.readOnlyRoots.length) {
      const lexicalTarget = this.check(resolve(normalized))
      for (const root of this.readOnlyRoots) {
        const lexicalRoot = resolve(root)
        if (!isWithinRoot(lexicalRoot, lexicalTarget)) continue
        const [physRoot, physTarget] = await Promise.all([resolveExistingAncestor(lexicalRoot), resolveExistingAncestor(lexicalTarget)])
        if (isWithinRoot(physRoot, physTarget)) return this.check(physTarget)
      }
    }
    return this.resolve(candidate)
  }

  async relative(candidate: string): Promise<string> {
    const workspaceRoot = await this.canonicalRoot()
    return relative(workspaceRoot, await this.resolveUnder(candidate, workspaceRoot)) || '.'
  }

  async recheck(resolved: string): Promise<string> {
    const workspaceRoot = await this.canonicalRoot()
    const phys = await resolveExistingAncestor(this.check(resolve(resolved)))
    if (!isWithinRoot(workspaceRoot, phys)) throw new WorkspacePathError(resolved, `resolves outside workspace root ${workspaceRoot}`)
    return this.check(phys)
  }

  private async resolveUnder(candidate: string, workspaceRoot: string): Promise<string> {
    const normalized = validateCandidate(candidate)
    const lexical = isAbsolute(normalized) ? resolve(normalized) : resolve(workspaceRoot, normalized)
    if (!isWithinRoot(workspaceRoot, lexical)) throw new WorkspacePathError(candidate, `escapes workspace root ${workspaceRoot}`)
    const phys = await resolveExistingAncestor(this.check(lexical))
    if (!isWithinRoot(workspaceRoot, phys)) throw new WorkspacePathError(candidate, `resolves outside workspace root ${workspaceRoot}`)
    return this.check(phys)
  }

  private async canonicalRoot(): Promise<string> {
    try { return await realpath(this.root) } catch (error) {
      throw new WorkspacePathError(this.root, `workspace root is unavailable: ${errorMessage(error)}`)
    }
  }
}

/** `key` is an absolute path through `pathKey`. */
const inHiddenFolder = (key: string): boolean => currentHiddenFolders().some(p => isWithinRoot(pathKey(p), key)) && !currentLentFiles().some(f => pathKey(f) === key)

function pathKey(path: string): string {
  if (process.platform === 'win32') return path.toLowerCase().replace(/[. ]+(?=\\|$)/g, '').replace(/:(?!\\).*$/, '')
  return process.platform === 'darwin' ? path.normalize('NFC').toLowerCase() : path
}

function physicalAncestor(path: string): string {
  try { return realpathSync(path) } catch {
    const parent = dirname(path)
    return parent === path ? path : join(physicalAncestor(parent), basename(path))
  }
}

function validateCandidate(candidate: string): string {
  if (!candidate.trim()) throw new WorkspacePathError(candidate, 'must not be empty')
  if (candidate.includes('\0')) throw new WorkspacePathError(candidate, 'must not contain a null byte')
  return candidate
}

export function isWithinRoot(root: string, candidate: string): boolean {
  const rel = relative(root, candidate)
  return rel === '' || (!rel.startsWith(`..${sep}`) && rel !== '..' && !isAbsolute(rel))
}

export const isEnoent = (error: unknown): boolean =>
  typeof error === 'object' && error !== null && 'code' in error && error.code === 'ENOENT'

export async function pathExists(target: string): Promise<boolean> {
  try { await lstat(target); return true } catch (error) { if (isEnoent(error)) return false; throw error }
}

export async function isDirectory(target: string): Promise<boolean> {
  try { return (await stat(target)).isDirectory() } catch (error) { if (isEnoent(error)) return false; throw error }
}

export async function isRegularFile(target: string): Promise<boolean> {
  try { return (await stat(target)).isFile() } catch (error) { if (isEnoent(error)) return false; throw error }
}

async function resolveExistingAncestor(candidate: string): Promise<string> {
  let current = candidate
  const missing: string[] = []
  while (true) {
    try { await lstat(current) } catch (error) {
      if (!isEnoent(error)) throw error
      const parent = dirname(current)
      if (parent === current) throw new WorkspacePathError(candidate, 'does not have an existing ancestor')
      missing.unshift(basename(current))
      current = parent
      continue
    }
    try { return resolve(await realpath(current), ...missing) } catch (error) {
      throw new WorkspacePathError(candidate, `contains an unresolved symlink: ${errorMessage(error)}`)
    }
  }
}
