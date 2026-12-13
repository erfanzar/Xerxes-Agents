// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { randomUUID } from 'node:crypto'
import { lstat, mkdir, readdir, realpath, rename, rm, writeFile } from 'node:fs/promises'
import { isAbsolute, relative, resolve, sep } from 'node:path'

import { isAlreadyExistsError, isMissingFileError } from '../core/atomicFs.js'
import { errorMessage, isRecord } from '../core/parse.js'

const SKILL_MARKDOWN_FILE = 'SKILL.md'
const RESERVED_SKILL_DIRECTORY_NAMES = new Set(['.hub'])

export interface SkillSyncBundle {
  readonly bodyMarkdown: string
  readonly metadata?: Readonly<Record<string, unknown>>
  readonly name: string
  readonly sourceName?: string
  readonly version: string
}

export interface SkillSyncSource { fetch(identifier: string): SkillSyncBundle | Promise<SkillSyncBundle> }
export interface SkillSyncManifestEntry { readonly identifier: string; readonly source: string }
export type SkillSyncSources = Readonly<Record<string, SkillSyncSource>> | ReadonlyMap<string, SkillSyncSource>
export interface SkillSyncOptions { readonly targetDirectory: string; readonly prune?: boolean }
export interface SkillSyncFailure { readonly identifier: string; readonly reason: string }

export interface SkillSyncResult {
  readonly failed: readonly SkillSyncFailure[]
  readonly installed: readonly string[]
  readonly removed: readonly string[]
  readonly skipped: readonly string[]
}

export class SkillSyncError extends Error {
  constructor(message: string, options: { readonly cause?: unknown } = {}) {
    super(message, options)
    this.name = 'SkillSyncError'
  }
}

const compareStrings = (a: string, b: string): number => (a < b ? -1 : a > b ? 1 : 0)

function assertContained(root: string, candidate: string, label: string): void {
  const rel = relative(root, candidate)
  if (rel !== '' && (rel.startsWith(`..${sep}`) || rel === '..' || isAbsolute(rel))) {
    throw new SkillSyncError(`${label} resolves outside targetDirectory`)
  }
}

function requiredText(value: string, label: string): string {
  if (typeof value !== 'string' || !value.trim()) throw new SkillSyncError(`${label} must be a non-empty string`)
  if (value.includes('\0')) throw new SkillSyncError(`${label} must not contain a null byte`)
  return value.trim()
}

function requiredChildName(value: string, label: string): string {
  const name = requiredText(value, label)
  if (name === '.' || name === '..' || name.includes('/') || name.includes('\\') || name.includes('\0')) {
    throw new SkillSyncError(`${label} must be a single contained directory name`)
  }
  return name
}

function requiredSkillName(value: string, label: string): string {
  const name = requiredChildName(value, label)
  if (RESERVED_SKILL_DIRECTORY_NAMES.has(name)) throw new SkillSyncError(`${label} is reserved for skill-system state`)
  return name
}

function containedChildPath(root: string, name: string, label: string): string {
  const path = resolve(root, requiredChildName(name, label))
  assertContained(root, path, label)
  return path
}

async function inspectContainedChild(root: string, name: string, label: string, kind: 'dir' | 'file'): Promise<string | undefined> {
  const path = containedChildPath(root, name, label)
  let meta
  try { meta = await lstat(path) } catch (error) {
    if (isMissingFileError(error)) return undefined
    throw new SkillSyncError(`cannot inspect ${JSON.stringify(path)}: ${errorMessage(error)}`, { cause: error })
  }
  if (meta.isSymbolicLink()) throw new SkillSyncError(`${label} must not be a symbolic link: ${JSON.stringify(name)}`)
  if (kind === 'dir' ? !meta.isDirectory() : !meta.isFile()) {
    throw new SkillSyncError(`${label} must be a ${kind === 'dir' ? 'directory' : 'regular file'}: ${JSON.stringify(name)}`)
  }
  try {
    const canonical = await realpath(path)
    assertContained(root, canonical, label)
    return canonical
  } catch (error) {
    if (error instanceof SkillSyncError) throw error
    throw new SkillSyncError(`cannot resolve ${label}: ${errorMessage(error)}`, { cause: error })
  }
}

async function ensureSkillRoot(targetDirectory: string): Promise<string> {
  if (typeof targetDirectory !== 'string' || !targetDirectory.trim()) throw new SkillSyncError('targetDirectory must be a non-empty path')
  if (targetDirectory.includes('\0')) throw new SkillSyncError('targetDirectory must not contain a null byte')
  try {
    const requested = resolve(targetDirectory)
    await mkdir(requested, { recursive: true })
    const canonical = await realpath(requested)
    if (!(await lstat(canonical)).isDirectory()) throw new SkillSyncError(`targetDirectory must be a directory: ${JSON.stringify(targetDirectory)}`)
    return canonical
  } catch (error) {
    if (error instanceof SkillSyncError) throw error
    throw new SkillSyncError(`cannot prepare targetDirectory ${JSON.stringify(targetDirectory)}: ${errorMessage(error)}`, { cause: error })
  }
}

async function ensureSkillDirectory(root: string, name: string): Promise<string> {
  const existing = await inspectContainedChild(root, name, 'skill directory', 'dir')
  if (existing) return existing
  const path = containedChildPath(root, name, 'skill directory')
  try { await mkdir(path) } catch (error) {
    if (!isAlreadyExistsError(error)) throw new SkillSyncError(`cannot create skill directory ${JSON.stringify(name)}: ${errorMessage(error)}`, { cause: error })
  }
  const created = await inspectContainedChild(root, name, 'skill directory', 'dir')
  if (!created) throw new SkillSyncError(`skill directory was not created: ${JSON.stringify(name)}`)
  return created
}

function normalizeBundle(bundle: SkillSyncBundle): { readonly bodyMarkdown: string; readonly name: string } {
  if (!isRecord(bundle)) throw new SkillSyncError('source returned an invalid skill bundle')
  const name = requiredSkillName(bundle.name, 'bundle name')
  if (typeof bundle.version !== 'string' || !bundle.version.trim()) throw new SkillSyncError('bundle version must be a non-empty string')
  if (typeof bundle.bodyMarkdown !== 'string') throw new SkillSyncError('bundle bodyMarkdown must be a string')
  return { bodyMarkdown: bundle.bodyMarkdown, name }
}

async function installBundleInRoot(bundle: { readonly bodyMarkdown: string; readonly name: string }, root: string): Promise<string> {
  const dir = await ensureSkillDirectory(root, bundle.name)
  const output = containedChildPath(dir, SKILL_MARKDOWN_FILE, 'skill file')
  await inspectContainedChild(dir, SKILL_MARKDOWN_FILE, 'skill file', 'file')
  const tmp = containedChildPath(dir, `.${SKILL_MARKDOWN_FILE}.${randomUUID()}.tmp`, 'temporary skill file')
  try {
    await writeFile(tmp, bundle.bodyMarkdown, { encoding: 'utf8', flag: 'wx' })
    await rename(tmp, output)
    return output
  } catch (error) {
    throw new SkillSyncError(`cannot write skill ${JSON.stringify(bundle.name)}: ${errorMessage(error)}`, { cause: error })
  } finally {
    await rm(tmp, { force: true }).catch(() => undefined)
  }
}

function sourceFor(sources: SkillSyncSources, name: string): SkillSyncSource | undefined {
  if (sources instanceof Map) return sources.get(name)
  const table = sources as Readonly<Record<string, SkillSyncSource>>
  const source = Object.hasOwn(table, name) ? table[name] : undefined
  return source && typeof source.fetch === 'function' ? source : undefined
}

export async function installSkillBundle(bundle: SkillSyncBundle, targetDirectory: string): Promise<string> {
  return installBundleInRoot(normalizeBundle(bundle), await ensureSkillRoot(targetDirectory))
}

export async function syncSkillManifest(
  manifest: Iterable<SkillSyncManifestEntry>,
  sources: SkillSyncSources,
  options: SkillSyncOptions,
): Promise<SkillSyncResult> {
  const root = await ensureSkillRoot(options.targetDirectory)
  const failed: SkillSyncFailure[] = [], installed: string[] = [], removed: string[] = [], skipped: string[] = []
  const groups = new Map<string, Set<string>>()
  for (const entry of manifest) {
    const label = typeof entry?.identifier === 'string' ? entry.identifier : '<invalid>'
    try {
      const id = requiredSkillName(entry.identifier, 'manifest identifier')
      const src = requiredText(entry.source, 'manifest source')
      const set = groups.get(id) ?? new Set<string>()
      set.add(src)
      groups.set(id, set)
    } catch (error) { failed.push({ identifier: label, reason: errorMessage(error) }) }
  }

  const entries = [...groups].map(([identifier, srcs]) => {
    const names = [...srcs].sort(compareStrings)
    return { identifier, source: names[0] ?? '', ...(names.length > 1 ? { conflictingSources: names } : {}) }
  }).sort((a, b) => compareStrings(a.identifier, b.identifier))

  for (const entry of entries) {
    if (entry.conflictingSources) {
      failed.push({ identifier: entry.identifier, reason: `manifest identifier is declared by multiple sources: ${entry.conflictingSources.join(', ')}` })
      continue
    }
    try {
      const dir = await inspectContainedChild(root, entry.identifier, 'skill directory', 'dir')
      if (dir && (await inspectContainedChild(dir, SKILL_MARKDOWN_FILE, 'skill file', 'file')) !== undefined) {
        skipped.push(entry.identifier)
        continue
      }
    } catch (error) { failed.push({ identifier: entry.identifier, reason: errorMessage(error) }); continue }

    const source = sourceFor(sources, entry.source)
    if (!source) { failed.push({ identifier: entry.identifier, reason: `unknown source: ${entry.source}` }); continue }
    try {
      const bundle = normalizeBundle(await source.fetch(entry.identifier))
      if (bundle.name !== entry.identifier) {
        throw new SkillSyncError(`source returned bundle name ${JSON.stringify(bundle.name)} for identifier ${JSON.stringify(entry.identifier)}`)
      }
      await installBundleInRoot(bundle, root)
      installed.push(entry.identifier)
    } catch (error) { failed.push({ identifier: entry.identifier, reason: errorMessage(error) }) }
  }

  if (options.prune) {
    try {
      const dirEntries = await readdir(root, { encoding: 'utf8', withFileTypes: true })
      for (const entry of dirEntries.filter(e => e.isDirectory() && !RESERVED_SKILL_DIRECTORY_NAMES.has(e.name)).sort((a, b) => compareStrings(a.name, b.name))) {
        if (groups.has(entry.name)) continue
        try {
          const path = await inspectContainedChild(root, entry.name, 'skill directory', 'dir')
          if (!path) continue
          await rm(path, { force: false, recursive: true })
          removed.push(entry.name)
        } catch (error) { failed.push({ identifier: entry.name, reason: errorMessage(error) }) }
      }
    } catch (error) { failed.push({ identifier: '<target>', reason: `cannot list target directory: ${errorMessage(error)}` }) }
  }

  return Object.freeze({
    failed: Object.freeze(failed.sort((a, b) => compareStrings(a.identifier, b.identifier) || compareStrings(a.reason, b.reason)).map(f => Object.freeze({ ...f }))),
    installed: Object.freeze(installed.sort(compareStrings)),
    removed: Object.freeze(removed.sort(compareStrings)),
    skipped: Object.freeze(skipped.sort(compareStrings)),
  })
}
