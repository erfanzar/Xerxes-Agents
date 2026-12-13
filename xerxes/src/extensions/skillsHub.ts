// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { lstat, mkdir, readFile, readdir, realpath, rename, rm, rmdir, unlink } from 'node:fs/promises'
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from 'node:path'

import { expandHome, isAlreadyExistsError, isMissingFileError } from '../core/atomicFs.js'
import { errorMessage, isRecord } from '../core/parse.js'
import { PathEscape, resolveWithin } from '../security/pathSecurity.js'
import { isJsonObject, type JsonObject } from '../types/toolCalls.js'
import { BUNDLED_SKILLS_DIRECTORY, MAX_SKILL_FILE_BYTES, parseSkillMarkdown, skillNamesUnderRoot, type Skill } from './skills.js'
import { HUB_DIR as DEFAULT_HUB_DIR, SKILLS_DIR as DEFAULT_SKILLS_DIR, SkillGuardPathError, approveSkill as approveGuardedSkill, loadTrustedHashes, scanSkill, type SkillGuardPaths } from './skillsGuard.js'

export const SKILL_HUB_LOCK_FILE = join(DEFAULT_HUB_DIR, 'lock.json')
export const SKILL_HUB_AUDIT_LOG = join(DEFAULT_HUB_DIR, 'audit.log')
export const DEFAULT_OFFICIAL_SKILLS_DIRECTORY = BUNDLED_SKILLS_DIRECTORY

export class SkillHubPathError extends SkillGuardPathError {
  constructor(path: string, reason: string) { super(path, reason); this.name = 'SkillHubPathError' }
}

export interface SkillBundle { readonly content: string; readonly files?: Readonly<Record<string, string>>; readonly metadata?: Readonly<JsonObject>; readonly name: string }
export interface SkillSearchResult { readonly identifier: string; readonly name: string; readonly source: string }
export interface SkillSource { readonly name: string; fetch(identifier: string): Promise<SkillBundle>; search(query: string, limit?: number): Promise<readonly SkillSearchResult[]> }
export interface RemoteSkillTransport { fetch(identifier: string): Promise<SkillBundle>; search(query: string, limit: number): Promise<readonly SkillSearchResult[]> }
export interface LocalSkillSourceOptions { readonly skillsDirectory?: string }
export interface OfficialSkillSourceOptions { readonly directory?: string }
export interface SkillsHubOptions extends SkillGuardPaths {
  readonly now?: () => Date; readonly officialSkillsDirectory?: string
  readonly reservedSkillNames?: (() => readonly string[] | Promise<readonly string[]>) | readonly string[]
  readonly sources?: readonly SkillSource[]
}
export interface SkillHubEntry { readonly identifier: string; readonly installedAt: number; readonly metadata: Readonly<JsonObject>; readonly name: string; readonly path: string; readonly source: string }

interface StoredSkillEntry { readonly identifier: string; readonly installedAt: number; readonly metadata: Readonly<JsonObject>; readonly source: string }
interface HubDirectories { readonly hub: string; readonly skills: string }
type ChildEntry = { readonly kind: 'directory' | 'file' | 'other'; readonly path: string } | { readonly kind: 'missing' }

const mutationLocks = new Map<string, Promise<void>>()
const isWithin = (root: string, candidate: string): boolean => {
  const rel = relative(root, candidate)
  return rel === '' || (!rel.startsWith(`..${sep}`) && rel !== '..' && !isAbsolute(rel))
}
const compareLexical = (a: string, b: string): number => (a < b ? -1 : a > b ? 1 : 0)
const hubPathError = (path: string, action: string, error: unknown): SkillHubPathError => new SkillHubPathError(path, `${action}: ${errorMessage(error)}`)
const pad = (v: number): string => String(v).padStart(2, '0')

function normalizePath(path: string): string {
  if (typeof path !== 'string') throw new TypeError('skill path must be a string')
  const trimmed = path.trim()
  if (!trimmed || trimmed.includes('\0')) throw new SkillHubPathError(path, 'path must be non-empty and contain no null bytes')
  return resolve(expandHome(trimmed))
}

function validateSkillName(name: string): string {
  if (typeof name !== 'string' || !name || name === '.' || name === '..' || name === '.hub' || name.includes('\0') || basename(name) !== name || name.includes('..')) {
    throw new SkillHubPathError(String(name), 'skill name must be a plain directory name')
  }
  return name
}

function validateSourceName(name: string): string {
  if (typeof name !== 'string' || !/^[a-z][a-z0-9_-]*$/i.test(name)) throw new TypeError(`invalid skill source name: ${JSON.stringify(name)}`)
  return name
}

const normalizeLimit = (limit: number): number => {
  if (!Number.isSafeInteger(limit) || limit < 1) throw new RangeError('limit must be a positive safe integer')
  return limit
}

const validNow = (now: Date): Date => {
  if (!(now instanceof Date) || Number.isNaN(now.valueOf())) throw new TypeError('now must return a valid Date')
  return now
}

function formatTimestamp(date: Date): string {
  const offset = -date.getTimezoneOffset(), abs = Math.abs(offset)
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}T${pad(date.getHours())}:${pad(date.getMinutes())}:${pad(date.getSeconds())}${offset >= 0 ? '+' : '-'}${pad(Math.floor(abs / 60))}${pad(abs % 60)}`
}

function directChildPath(root: string, name: string, label: string): string {
  if (!name || name.includes('\0') || basename(name) !== name || name === '.' || name === '..') throw new SkillHubPathError(name, `${label} must use one path segment`)
  const candidate = resolve(root, name)
  if (!isWithin(root, candidate)) throw new SkillHubPathError(candidate, `${label} escapes root ${root}`)
  return candidate
}

async function resolveSafe(root: string, name: string, subject: string, label: string): Promise<string> {
  try { return await resolveWithin(root, name) } catch (error) {
    if (error instanceof PathEscape) throw new SkillHubPathError(subject, `${label} escapes root ${root}`)
    throw hubPathError(subject, `cannot resolve ${label}`, error)
  }
}

async function containedChildPath(root: string, name: string, label: string): Promise<string> {
  directChildPath(root, name, label)
  return resolveSafe(root, name, name, label)
}

async function containedPath(root: string, candidate: string, label: string): Promise<string> {
  if (!isWithin(root, candidate)) throw new SkillHubPathError(candidate, `${label} escapes root ${root}`)
  const name = relative(root, candidate)
  if (!name || name === '..' || name.includes(`..${sep}`)) throw new SkillHubPathError(candidate, `${label} must be below root ${root}`)
  return resolveSafe(root, name, candidate, label)
}

async function inspectChild(root: string, name: string, label: string): Promise<ChildEntry> {
  const candidate = directChildPath(root, name, label)
  let meta
  try { meta = await lstat(candidate) } catch (error) {
    if (isMissingFileError(error)) return { kind: 'missing' }
    throw hubPathError(candidate, `cannot inspect ${label}`, error)
  }
  if (meta.isSymbolicLink()) throw new SkillHubPathError(candidate, `${label} must not be a symbolic link`)
  return { kind: meta.isDirectory() ? 'directory' : meta.isFile() ? 'file' : 'other', path: await containedChildPath(root, name, label) }
}

async function inspectTop(path: string, label: string, kind: 'dir' | 'file', required: true): Promise<string>
async function inspectTop(path: string, label: string, kind: 'dir' | 'file', required: false): Promise<string | undefined>
async function inspectTop(path: string, label: string, kind: 'dir' | 'file', required: boolean): Promise<string | undefined> {
  let meta
  try { meta = await lstat(path) } catch (error) {
    if (isMissingFileError(error)) {
      if (!required) return undefined
      throw kind === 'file' ? new Error(`${label} not found`) : new SkillHubPathError(path, `${label} does not exist`)
    }
    throw hubPathError(path, `cannot inspect ${label}`, error)
  }
  if (meta.isSymbolicLink()) throw new SkillHubPathError(path, `${label} must not be a symbolic link`)
  if (kind === 'dir' ? !meta.isDirectory() : !meta.isFile()) throw new SkillHubPathError(path, `${label} must be a ${kind === 'dir' ? 'directory' : 'regular file'}`)
  try { return await realpath(path) } catch (error) { throw hubPathError(path, `cannot resolve ${label}`, error) }
}

async function childOfKind(root: string, name: string, label: string, kind: 'directory' | 'file', required: true): Promise<string>
async function childOfKind(root: string, name: string, label: string, kind: 'directory' | 'file', required: false): Promise<string | undefined>
async function childOfKind(root: string, name: string, label: string, kind: 'directory' | 'file', required: boolean): Promise<string | undefined> {
  const entry = await inspectChild(root, name, label)
  if (entry.kind === 'missing') {
    if (!required) return undefined
    throw kind === 'file' ? new Error(`${label} not found`) : new SkillHubPathError(join(root, name), `${label} does not exist`)
  }
  if (entry.kind !== kind) throw new SkillHubPathError(entry.path, `${label} must be a ${kind === 'directory' ? 'directory' : 'regular file'}`)
  return entry.path
}

async function ensureDir(path: string, label: string): Promise<string> {
  const existing = await inspectTop(path, label, 'dir', false)
  if (existing !== undefined) return existing
  try { await mkdir(path, { recursive: true }) } catch (error) { throw hubPathError(path, `cannot create ${label}`, error) }
  return inspectTop(path, label, 'dir', true)
}

async function ensureChildDir(root: string, name: string, label: string): Promise<string> {
  const existing = await childOfKind(root, name, label, 'directory', false)
  if (existing !== undefined) return existing
  const candidate = directChildPath(root, name, label)
  try { await mkdir(candidate) } catch (error) { if (!isAlreadyExistsError(error)) throw hubPathError(candidate, `cannot create ${label}`, error) }
  return childOfKind(root, name, label, 'directory', true)
}

async function readBoundedSkillFile(path: string, label: string): Promise<string> {
  const meta = await lstat(path)
  if (!meta.isFile() || meta.size > MAX_SKILL_FILE_BYTES) throw new SkillHubPathError(path, `${label} exceeds the ${MAX_SKILL_FILE_BYTES}-byte limit`)
  return readFile(path, 'utf8')
}

async function writeDirectFile(root: string, name: string, content: string, label: string): Promise<void> {
  const target = (await childOfKind(root, name, label, 'file', false)) ?? await containedChildPath(root, name, label)
  const tmp = join(dirname(target), `.${basename(target)}.${crypto.randomUUID()}.tmp`)
  try { await Bun.write(tmp, content); await rename(tmp, target) }
  catch (error) { throw hubPathError(target, `cannot write ${label}`, error) }
  finally { await rm(tmp, { force: true }).catch(() => undefined) }
}

async function removeDirectoryTree(root: string, directory: string): Promise<void> {
  const safe = await containedPath(root, directory, 'skill directory')
  let entries
  try { entries = await readdir(safe, { withFileTypes: true }) } catch (error) { throw hubPathError(safe, 'cannot list skill directory for removal', error) }
  for (const entry of entries) {
    const child = join(safe, entry.name)
    let meta
    try { meta = await lstat(child) } catch (error) { throw hubPathError(child, 'cannot inspect skill entry for removal', error) }
    if (meta.isSymbolicLink()) throw new SkillHubPathError(child, 'skill removal refuses symbolic links')
    if (meta.isDirectory()) { await removeDirectoryTree(root, child); continue }
    if (!meta.isFile()) throw new SkillHubPathError(child, 'skill removal refuses non-file entries')
    try { await unlink(child) } catch (error) { throw hubPathError(child, 'cannot remove skill file', error) }
  }
  try { await rmdir(safe) } catch (error) { throw hubPathError(safe, 'cannot remove skill directory', error) }
}

async function resolveExternalSkillMarkdown(identifier: string, label: string): Promise<string> {
  const path = normalizePath(identifier)
  let meta
  try { meta = await lstat(path) } catch (error) {
    if (isMissingFileError(error)) throw new Error(`${label} not found: ${identifier}`)
    throw hubPathError(path, `cannot inspect ${label}`, error)
  }
  if (meta.isSymbolicLink()) throw new SkillHubPathError(path, `${label} must not be a symbolic link`)
  if (meta.isFile()) {
    if (basename(path) !== 'SKILL.md') throw new Error(`No SKILL.md at ${path}`)
    return inspectTop(path, 'SKILL.md', 'file', true)
  }
  if (!meta.isDirectory()) throw new Error(`${label} must be a directory or SKILL.md file`)
  return childOfKind(await inspectTop(path, label, 'dir', true), 'SKILL.md', 'SKILL.md', 'file', true)
}

async function searchDirectory(path: string, query: string, limit: number, source: string, skipHubDirectory = false): Promise<SkillSearchResult[]> {
  const max = normalizeLimit(limit)
  let root: string
  try { root = await inspectTop(path, 'skill search directory', 'dir', true) } catch { return [] }
  const needle = query.toLowerCase(), matches: SkillSearchResult[] = []
  const walk = async (dir: string): Promise<void> => {
    if (matches.length >= max) return
    let entries
    try { entries = await readdir(dir, { withFileTypes: true }) } catch { return }
    for (const name of entries.map(e => e.name).sort(compareLexical)) {
      if (matches.length >= max) return
      if (skipHubDirectory && dir === root && name === '.hub') continue
      const candidate = join(dir, name)
      let meta
      try { meta = await lstat(candidate) } catch { continue }
      if (meta.isSymbolicLink()) continue
      if (meta.isDirectory()) { await walk(candidate); continue }
      if (!meta.isFile() || name !== 'SKILL.md' || meta.size > MAX_SKILL_FILE_BYTES) continue
      try {
        if ((await readFile(candidate, 'utf8')).toLowerCase().includes(needle)) matches.push({ name: basename(dirname(candidate)), source, identifier: dirname(candidate) })
      } catch { /* ignore */ }
    }
  }
  await walk(root)
  return matches
}

function normalizedMetadata(value: Readonly<JsonObject> | undefined): Readonly<JsonObject> {
  if (value === undefined) return {}
  try { const parsed: unknown = JSON.parse(JSON.stringify(value)); return isJsonObject(parsed) ? parsed : {} } catch { return {} }
}

function normalizeBundle(value: SkillBundle): SkillBundle {
  if (!isRecord(value) || typeof value.name !== 'string' || !value.name || typeof value.content !== 'string') throw new TypeError('skill source returned an invalid bundle')
  if (value.files !== undefined && (!isRecord(value.files) || !Object.values(value.files).every(v => typeof v === 'string'))) throw new TypeError('skill bundle files must map strings to strings')
  return {
    name: value.name, content: value.content,
    ...(value.files === undefined ? {} : { files: { ...value.files } }),
    ...(value.metadata === undefined ? {} : { metadata: normalizedMetadata(value.metadata) }),
  }
}

function parseLock(raw: string): Record<string, StoredSkillEntry> {
  const decoded: unknown = JSON.parse(raw)
  if (!isJsonObject(decoded)) throw new TypeError('lock root must be a JSON object')
  const entries: Record<string, StoredSkillEntry> = {}
  for (const [name, value] of Object.entries(decoded)) {
    try { validateSkillName(name) } catch { throw new TypeError(`invalid lock entry for ${JSON.stringify(name)}`) }
    if (!isJsonObject(value) || typeof value.source !== 'string' || typeof value.identifier !== 'string' || typeof value.installedAt !== 'number' || !Number.isFinite(value.installedAt)) {
      throw new TypeError(`invalid lock entry for ${JSON.stringify(name)}`)
    }
    entries[name] = { source: value.source, identifier: value.identifier, installedAt: value.installedAt, metadata: normalizedMetadata(isJsonObject(value.metadata) ? value.metadata : {}) }
  }
  return entries
}

async function withInProcessLock<T>(locks: Map<string, Promise<void>>, key: string, operation: () => Promise<T>): Promise<T> {
  const previous = locks.get(key) ?? Promise.resolve()
  let release: (() => void) | undefined
  const current = new Promise<void>(r => { release = r })
  locks.set(key, current)
  await previous
  try { return await operation() } finally { release?.(); if (locks.get(key) === current) locks.delete(key) }
}

export class LocalSkillSource implements SkillSource {
  readonly name = 'local'; readonly skillsDirectory: string
  constructor(options: LocalSkillSourceOptions = {}) { this.skillsDirectory = normalizePath(options.skillsDirectory ?? DEFAULT_SKILLS_DIR) }
  async fetch(identifier: string): Promise<SkillBundle> {
    const md = await resolveExternalSkillMarkdown(identifier, 'local skill')
    const content = await readBoundedSkillFile(md, 'local skill')
    return { name: parseSkillMarkdown(content, md).metadata.name, content, files: {}, metadata: { path: dirname(md) } }
  }
  search(query: string, limit = 10): Promise<readonly SkillSearchResult[]> { return searchDirectory(this.skillsDirectory, query, limit, this.name, true) }
}

export class OfficialSkillSource implements SkillSource {
  readonly directory: string; readonly name = 'official'
  constructor(options: OfficialSkillSourceOptions = {}) { this.directory = normalizePath(options.directory ?? DEFAULT_OFFICIAL_SKILLS_DIRECTORY) }
  async fetch(identifier: string): Promise<SkillBundle> {
    const name = validateSkillName(identifier)
    const dir = await childOfKind(await inspectTop(this.directory, 'official skills directory', 'dir', true), name, 'official skill directory', 'directory', true)
    const md = await childOfKind(dir, 'SKILL.md', 'official SKILL.md', 'file', true)
    return { name, content: await readBoundedSkillFile(md, 'official SKILL.md'), files: {}, metadata: { official: true } }
  }
  search(query: string, limit = 10): Promise<readonly SkillSearchResult[]> { return searchDirectory(this.directory, query, limit, this.name) }
}

export class InjectedRemoteSkillSource implements SkillSource {
  readonly name: string; private readonly transport: RemoteSkillTransport
  constructor(name: string, transport: RemoteSkillTransport) { this.name = validateSourceName(name); this.transport = transport }
  async fetch(identifier: string): Promise<SkillBundle> { return normalizeBundle(await this.transport.fetch(identifier)) }
  async search(query: string, limit = 10): Promise<readonly SkillSearchResult[]> {
    return (await this.transport.search(query, normalizeLimit(limit)))
      .filter(v => typeof v?.name === 'string' && typeof v.identifier === 'string')
      .map(v => ({ name: v.name, identifier: v.identifier, source: this.name }))
  }
}

export class SkillsHub {
  private readonly auditLocks = new Map<string, Promise<void>>()
  private readonly guardPaths: SkillGuardPaths
  private readonly now: () => Date
  private reservedSkillNamesCache: Promise<Set<string>> | undefined
  private readonly reservedSkillNamesProvider: (() => readonly string[] | Promise<readonly string[]>) | undefined
  private readonly sources = new Map<string, SkillSource>()

  constructor(options: SkillsHubOptions = {}) {
    this.guardPaths = {
      ...(options.skillsDirectory === undefined ? {} : { skillsDirectory: options.skillsDirectory }),
      ...(options.quarantineDirectory === undefined ? {} : { quarantineDirectory: options.quarantineDirectory }),
    }
    this.now = options.now ?? (() => new Date())
    const reserved = options.reservedSkillNames
    this.reservedSkillNamesProvider = reserved === undefined ? undefined : typeof reserved === 'function' ? reserved : () => reserved
    const defaults: readonly SkillSource[] = [
      new LocalSkillSource(options.skillsDirectory === undefined ? {} : { skillsDirectory: options.skillsDirectory }),
      new OfficialSkillSource(options.officialSkillsDirectory === undefined ? {} : { directory: options.officialSkillsDirectory }),
    ]
    for (const source of options.sources ?? defaults) this.registerSource(source)
  }

  async install(uri: string, options: { readonly force?: boolean } = {}): Promise<string> {
    if (typeof uri !== 'string' || !uri.trim()) throw new TypeError('skill URI must be a non-empty string')
    const sepIdx = uri.indexOf(':')
    const hasScheme = sepIdx > 0 && this.sources.has(uri.slice(0, sepIdx))
    const sourceName = hasScheme ? uri.slice(0, sepIdx) : 'local'
    const identifier = hasScheme ? uri.slice(sepIdx + 1) : uri
    const source = this.sources.get(sourceName)
    if (!source) return `[Error] Unknown source: ${sourceName}`
    let bundle: SkillBundle, skillName: string
    try { bundle = normalizeBundle(await source.fetch(identifier)) } catch (error) { return `[Error] Failed to fetch ${uri}: ${errorMessage(error)}` }
    try { skillName = validateSkillName(bundle.name) } catch (error) { return `[Error] Invalid skill name from ${sourceName}: ${errorMessage(error)}` }

    try {
      return await withInProcessLock(mutationLocks, normalizePath(this.guardPaths.skillsDirectory ?? DEFAULT_SKILLS_DIR), async () => {
        const dirs = await this.ensureDirectories()
        let stagedSkill: Skill
        try { stagedSkill = parseSkillMarkdown(bundle.content, join(dirs.skills, skillName, 'SKILL.md')) }
        catch (error) { return `[Error] Failed to install ${uri}: ${errorMessage(error)}` }
        if (!stagedSkill.nameFromDirectory && stagedSkill.metadata.name !== skillName) {
          return `[Error] Skill '${skillName}' declares 'name: ${stagedSkill.metadata.name}' in its SKILL.md frontmatter. A hub install may only activate under its own directory name; fix the declared name to '${skillName}' and retry.`
        }
        const existing = await inspectChild(dirs.skills, skillName, 'installed skill directory')
        if (existing.kind === 'file' || existing.kind === 'other') return `[Error] Skill '${skillName}' has an unsafe existing destination.`
        if (existing.kind === 'directory' && !options.force) return `[Error] Skill '${skillName}' already installed. Use force=true to overwrite.`
        if (!options.force && (await this.reservedSkillNames()).has(skillName)) {
          return `[Error] Skill '${skillName}' collides with an already-discovered native or host skill. Installing it from the hub would shadow the trusted skill. Pass force=true only if replacing it is intended.`
        }

        const staging = await ensureChildDir(dirs.hub, `.stage-${skillName}-${crypto.randomUUID()}`, 'staged skill directory')
        try {
          await writeDirectFile(staging, 'SKILL.md', bundle.content, 'staged SKILL.md')
          const trustedHashes = await loadTrustedHashes(this.guardPaths)
          const expectedHash = trustedHashes[join(dirs.skills, skillName, 'SKILL.md')]
          const scanHashes = expectedHash === undefined ? trustedHashes : { [join(staging, 'SKILL.md')]: expectedHash }
          const scan = await scanSkill(staging, Object.keys(scanHashes).length ? { trustedHashes: scanHashes } : {})
          if (!scan.isSafe) {
            const qRoot = this.guardPaths.quarantineDirectory === undefined
              ? await ensureChildDir(dirs.hub, 'quarantine', 'quarantine directory')
              : await ensureDir(normalizePath(this.guardPaths.quarantineDirectory), 'quarantine directory')
            const qExisting = await inspectChild(qRoot, skillName, 'quarantined skill directory')
            if (qExisting.kind === 'file' || qExisting.kind === 'other') throw new SkillHubPathError(qExisting.path, 'quarantined skill destination must be a directory')
            if (qExisting.kind === 'directory') await removeDirectoryTree(qRoot, qExisting.path)
            await rename(staging, directChildPath(qRoot, skillName, 'quarantined skill directory'))
            await this.appendAudit(dirs, 'quarantine', `${skillName} from ${sourceName}:${identifier}: ${scan.summary}`)
            return `[Error] Skill '${skillName}' failed the security scan and was quarantined: ${scan.summary}`
          }
          const lock = await this.loadLock(dirs)
          const target = directChildPath(dirs.skills, skillName, 'installed skill directory')
          if (existing.kind !== 'directory') await rename(staging, target)
          else {
            const backup = directChildPath(dirs.hub, `.backup-${skillName}-${crypto.randomUUID()}`, 'skill replacement backup')
            await rename(existing.path, backup)
            try { await rename(staging, target) } catch (error) { await rename(backup, existing.path); throw error }
            await removeDirectoryTree(dirs.hub, backup)
          }
          lock[skillName] = { source: sourceName, identifier, installedAt: validNow(this.now()).valueOf() / 1000, metadata: normalizedMetadata(bundle.metadata) }
          await this.saveLock(dirs, lock)
          await this.appendAudit(dirs, 'install', `${skillName} from ${sourceName}:${identifier}`)
          return `Installed skill '${skillName}' from ${sourceName}:${identifier}`
        } finally {
          try { const meta = await lstat(staging); if (meta.isDirectory() && !meta.isSymbolicLink()) await removeDirectoryTree(dirs.hub, staging) }
          catch (error) { if (!isMissingFileError(error)) throw error }
        }
      })
    } catch (error) { return `[Error] Failed to install ${uri}: ${errorMessage(error)}` }
  }

  async uninstall(skillName: string): Promise<string> {
    let name: string
    try { name = validateSkillName(skillName) } catch (error) { return `[Error] Invalid skill name: ${errorMessage(error)}` }
    try {
      return await withInProcessLock(mutationLocks, normalizePath(this.guardPaths.skillsDirectory ?? DEFAULT_SKILLS_DIR), async () => {
        const dirs = await this.ensureDirectories()
        const installed = await inspectChild(dirs.skills, name, 'installed skill directory')
        if (installed.kind === 'missing') return `[Error] Skill '${name}' is not installed.`
        if (installed.kind !== 'directory') return `[Error] Skill '${name}' has an unsafe installed path.`
        const lock = await this.loadLock(dirs)
        await removeDirectoryTree(dirs.skills, installed.path)
        if (lock[name] !== undefined) { delete lock[name]; await this.saveLock(dirs, lock) }
        await this.appendAudit(dirs, 'uninstall', name)
        return `Uninstalled skill '${name}'`
      })
    } catch (error) { return `[Error] Failed to uninstall '${name}': ${errorMessage(error)}` }
  }

  async approveSkill(skillName: string): Promise<string> {
    const result = await approveGuardedSkill(skillName, this.guardPaths)
    if (!result.startsWith('[Error]')) await this.appendAudit(await this.ensureDirectories(), 'approve', skillName)
    return result
  }

  async listInstalled(): Promise<SkillHubEntry[]> {
    const skills = await inspectTop(normalizePath(this.guardPaths.skillsDirectory ?? DEFAULT_SKILLS_DIR), 'skills directory', 'dir', false)
    if (!skills) return []
    const hub = (await childOfKind(skills, '.hub', 'skills hub directory', 'directory', false)) ?? join(skills, '.hub')
    return Object.entries(await this.loadLock({ skills, hub })).sort(([a], [b]) => compareLexical(a, b)).map(([name, entry]) => ({
      name, source: entry.source, identifier: entry.identifier, installedAt: entry.installedAt, metadata: entry.metadata, path: join(skills, name),
    }))
  }

  async search(query = '', limit = 10): Promise<SkillSearchResult[]> {
    const max = normalizeLimit(limit), results: SkillSearchResult[] = []
    for (const [sourceName, source] of this.sources) {
      try { for (const m of await source.search(query, max)) results.push({ name: m.name, identifier: m.identifier, source: sourceName }) } catch { /* ignore */ }
    }
    return results
  }

  getSource(name: string): SkillSource | undefined { return this.sources.get(name) }

  registerSource(source: SkillSource): void {
    const name = validateSourceName(source.name)
    if (this.sources.has(name)) throw new Error(`Skill source '${name}' is already registered`)
    this.sources.set(name, source)
  }

  private async reservedSkillNames(): Promise<Set<string>> {
    this.reservedSkillNamesCache ??= (async () => {
      const names = await skillNamesUnderRoot(DEFAULT_OFFICIAL_SKILLS_DIRECTORY)
      if (this.reservedSkillNamesProvider) for (const name of await this.reservedSkillNamesProvider()) names.add(name)
      return names
    })()
    const cached = this.reservedSkillNamesCache
    void cached.catch(() => { if (this.reservedSkillNamesCache === cached) this.reservedSkillNamesCache = undefined })
    return cached
  }

  private async ensureDirectories(): Promise<HubDirectories> {
    const skills = await ensureDir(normalizePath(this.guardPaths.skillsDirectory ?? DEFAULT_SKILLS_DIR), 'skills directory')
    return { skills, hub: await ensureChildDir(skills, '.hub', 'skills hub directory') }
  }

  private async loadLock(dirs: HubDirectories): Promise<Record<string, StoredSkillEntry>> {
    const lock = await childOfKind(dirs.hub, 'lock.json', 'skills hub lock file', 'file', false)
    if (!lock) return {}
    try { return parseLock(await readFile(lock, 'utf8')) } catch (error) { throw new Error(`Malformed skills hub lock file: ${errorMessage(error)}`) }
  }

  private saveLock(dirs: HubDirectories, lock: Readonly<Record<string, StoredSkillEntry>>): Promise<void> {
    return writeDirectFile(dirs.hub, 'lock.json', JSON.stringify(lock, null, 2), 'skills hub lock file')
  }

  private appendAudit(dirs: HubDirectories, event: string, detail: string): Promise<void> {
    return withInProcessLock(this.auditLocks, dirs.hub, async () => {
      const audit = await childOfKind(dirs.hub, 'audit.log', 'skills hub audit log', 'file', false)
      const previous = audit ? await readFile(audit, 'utf8') : ''
      await writeDirectFile(dirs.hub, 'audit.log', `${previous}${formatTimestamp(validNow(this.now()))}  ${event.padEnd(12)}  ${detail.replace(/[\r\n]+/g, ' ')}\n`, 'skills hub audit log')
    })
  }
}
