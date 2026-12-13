// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash } from 'node:crypto'
import { copyFile, lstat, mkdir, readFile, readdir, realpath, rename, rm, rmdir, unlink } from 'node:fs/promises'
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from 'node:path'

import { expandHome, isAlreadyExistsError, isMissingFileError } from '../core/atomicFs.js'
import { errorMessage, isRecord } from '../core/parse.js'
import { xerxesSubdir } from '../core/paths.js'
import { PathEscape, resolveWithin } from '../security/pathSecurity.js'
import { scanContextContent } from '../security/promptScanner.js'

export const TRUSTED_REPOS = new Set<string>(['erfanzar/xerxes'])
export const SKILLS_DIR = xerxesSubdir('skills')
export const HUB_DIR = join(SKILLS_DIR, '.hub')
export const QUARANTINE_DIR = join(HUB_DIR, 'quarantine')
export const TRUSTED_HASHES_PATH = join(HUB_DIR, 'trusted_hashes.json')

export class SkillGuardPathError extends Error {
  readonly path: string
  constructor(path: string, reason: string) { super(`unsafe skill path ${JSON.stringify(path)}: ${reason}`); this.name = 'SkillGuardPathError'; this.path = path }
}

export interface SkillGuardPaths { readonly skillsDirectory?: string; readonly quarantineDirectory?: string }
export interface ScanSkillOptions { readonly sourceRepo?: string; readonly trustedHashes?: Readonly<Record<string, string>>; readonly trustedRepos?: ReadonlySet<string> }

export class ScanResult {
  readonly hashMismatch: boolean; readonly injectionDetected: boolean; readonly isSafe: boolean
  readonly reasons: readonly string[]; readonly untrustedSource: boolean
  constructor(options: { readonly hashMismatch?: boolean; readonly injectionDetected?: boolean; readonly reasons?: readonly string[]; readonly untrustedSource?: boolean } = {}) {
    this.reasons = [...(options.reasons ?? [])]; this.hashMismatch = options.hashMismatch ?? false
    this.injectionDetected = options.injectionDetected ?? false; this.untrustedSource = options.untrustedSource ?? false
    this.isSafe = this.reasons.length === 0
  }
  get summary(): string { return this.isSafe ? 'Safe' : this.reasons.join('; ') || 'Unsafe' }
}

const isWithin = (root: string, candidate: string): boolean => {
  const rel = relative(root, candidate)
  return rel === '' || (!rel.startsWith(`..${sep}`) && rel !== '..' && !isAbsolute(rel))
}
const compareLexical = (a: string, b: string): number => (a < b ? -1 : a > b ? 1 : 0)
const pathError = (path: string, action: string, error: unknown): SkillGuardPathError => new SkillGuardPathError(path, `${action}: ${errorMessage(error)}`)
const hasCode = (error: unknown, code: string): boolean => isRecord(error) && error.code === code

function normalizePath(path: string): string {
  if (typeof path !== 'string') throw new TypeError('skill path must be a string')
  const trimmed = path.trim()
  if (!trimmed || trimmed.includes('\0')) throw new SkillGuardPathError(path, 'path must be non-empty and contain no null bytes')
  return resolve(expandHome(trimmed))
}

function validateSkillName(name: string): string {
  if (!name || name === '.' || name === '..' || name === '.hub' || name.includes('\0') || basename(name) !== name || name.includes('..')) {
    throw new SkillGuardPathError(name, 'skill name must be a plain active-skill directory name')
  }
  return name
}

function directChildPath(root: string, name: string, label: string): string {
  if (!name || name.includes('\0') || basename(name) !== name || name === '.' || name === '..') throw new SkillGuardPathError(name, `${label} must use one path segment`)
  const candidate = resolve(root, name)
  if (!isWithin(root, candidate)) throw new SkillGuardPathError(candidate, `${label} escapes root ${root}`)
  return candidate
}

async function resolveSafe(root: string, name: string, subject: string, label: string): Promise<string> {
  try { return await resolveWithin(root, name) } catch (error) {
    if (error instanceof PathEscape) throw new SkillGuardPathError(subject, `${label} escapes root ${root}`)
    throw pathError(subject, `cannot resolve ${label}`, error)
  }
}

async function containedChildPath(root: string, name: string, label: string): Promise<string> {
  directChildPath(root, name, label)
  return resolveSafe(root, name, name, label)
}

async function containedPath(root: string, candidate: string, label: string): Promise<string> {
  if (!isWithin(root, candidate)) throw new SkillGuardPathError(candidate, `${label} escapes root ${root}`)
  const name = relative(root, candidate)
  if (!name || name === '..' || name.includes(`..${sep}`)) throw new SkillGuardPathError(candidate, `${label} must be below root ${root}`)
  return resolveSafe(root, name, candidate, label)
}

async function inspectEntry(path: string, label: string, kind: 'dir' | 'file', required: true, root?: string, childName?: string): Promise<string>
async function inspectEntry(path: string, label: string, kind: 'dir' | 'file', required: false, root?: string, childName?: string): Promise<string | undefined>
async function inspectEntry(path: string, label: string, kind: 'dir' | 'file', required: boolean, root?: string, childName?: string): Promise<string | undefined> {
  const target = root !== undefined && childName !== undefined ? directChildPath(root, childName, label) : path
  let meta
  try { meta = await lstat(target) } catch (error) {
    if (isMissingFileError(error)) { if (required) throw new SkillGuardPathError(target, `${label} does not exist`); return undefined }
    throw pathError(target, `cannot inspect ${label}`, error)
  }
  if (meta.isSymbolicLink()) throw new SkillGuardPathError(target, `${label} must not be a symbolic link`)
  if (kind === 'dir' ? !meta.isDirectory() : !meta.isFile()) throw new SkillGuardPathError(target, `${label} must be a ${kind === 'dir' ? 'directory' : 'regular file'}`)
  if (root !== undefined && childName !== undefined) return containedChildPath(root, childName, label)
  try { return await realpath(target) } catch (error) { throw pathError(target, `cannot resolve ${label}`, error) }
}

async function ensureDir(path: string, label: string, root?: string, childName?: string): Promise<string> {
  const existing = await inspectEntry(path, label, 'dir', false, root, childName)
  if (existing !== undefined) return existing
  const target = root !== undefined && childName !== undefined ? directChildPath(root, childName, label) : path
  try { await mkdir(target, root === undefined ? { recursive: true } : undefined) } catch (error) {
    if (root === undefined || !isAlreadyExistsError(error)) throw pathError(target, `cannot create ${label}`, error)
  }
  return inspectEntry(path, label, 'dir', true, root, childName)
}

function normalizeTrustedHashes(value: unknown): Record<string, string> {
  if (!isRecord(value)) return {}
  const out: Record<string, string> = {}
  for (const [k, v] of Object.entries(value)) if (typeof v === 'string') out[k] = v
  return out
}

export async function hashSkillFile(path: string): Promise<string> {
  return createHash('sha256').update(await readFile(await inspectEntry(normalizePath(path), 'skill file', 'file', true))).digest('hex')
}

export async function hashSkillDirectory(path: string): Promise<string> {
  const root = await inspectEntry(normalizePath(path), 'skill directory', 'dir', true)
  const hash = createHash('sha256')
  const walk = async (dir: string): Promise<void> => {
    let entries
    try { entries = await readdir(dir, { withFileTypes: true }) } catch (error) { throw pathError(dir, 'cannot list skill directory', error) }
    for (const name of entries.map(e => e.name).sort(compareLexical)) {
      const candidate = join(dir, name)
      let meta
      try { meta = await lstat(candidate) } catch (error) { throw pathError(candidate, 'cannot inspect skill entry', error) }
      if (meta.isSymbolicLink()) throw new SkillGuardPathError(candidate, 'skill directory must not contain symbolic links')
      if (meta.isDirectory()) { await walk(await containedPath(root, candidate, 'skill directory entry')); continue }
      if (!meta.isFile()) continue
      const file = await containedPath(root, candidate, 'skill file')
      hash.update(relative(root, candidate).split(sep).join('/'), 'utf8')
      try { hash.update(await readFile(file)) } catch (error) { throw pathError(file, 'cannot read skill file', error) }
    }
  }
  await walk(root)
  return hash.digest('hex')
}

export async function loadTrustedHashes(paths: SkillGuardPaths = {}): Promise<Record<string, string>> {
  const root = await inspectEntry(normalizePath(paths.skillsDirectory ?? SKILLS_DIR), 'skills directory', 'dir', false)
  const hub = root && await inspectEntry('', 'skills hub directory', 'dir', false, root, '.hub')
  const hashFile = hub && await inspectEntry('', 'trusted hash database', 'file', false, hub, 'trusted_hashes.json')
  if (!hashFile) return {}
  try { return normalizeTrustedHashes(JSON.parse(await readFile(hashFile, 'utf8'))) } catch { return {} }
}

export async function saveTrustedHashes(data: Readonly<Record<string, string>>, paths: SkillGuardPaths = {}): Promise<void> {
  const root = await ensureDir(normalizePath(paths.skillsDirectory ?? SKILLS_DIR), 'skills directory')
  const hub = await ensureDir('', 'skills hub directory', root, '.hub')
  const target = (await inspectEntry('', 'trusted hash database', 'file', false, hub, 'trusted_hashes.json')) ?? await containedChildPath(hub, 'trusted_hashes.json', 'trusted hash database')
  const tmp = join(dirname(target), `.${basename(target)}.${crypto.randomUUID()}.tmp`)
  try { await Bun.write(tmp, JSON.stringify(normalizeTrustedHashes(data), null, 2)); await rename(tmp, target) }
  catch (error) { throw pathError(target, 'cannot write trusted hash database', error) }
  finally { await rm(tmp, { force: true }).catch(() => undefined) }
}

let trustedContentWrites: Promise<void> = Promise.resolve()

export function recordTrustedSkillContent(path: string, content: string, paths: SkillGuardPaths = {}): Promise<void> {
  const hash = createHash('sha256').update(content).digest('hex')
  const save = trustedContentWrites.then(async () => saveTrustedHashes({ ...(await loadTrustedHashes(paths)), [path]: hash }, paths))
  trustedContentWrites = save.catch(() => undefined)
  return save
}

const unreadableResult = (error: unknown): ScanResult => new ScanResult({ reasons: [`Unreadable SKILL.md: ${errorMessage(error)}`] })

async function skillMarkdownPath(input: string): Promise<{ readonly path: string; readonly trustedHashKey: string } | undefined> {
  const normalized = normalizePath(input)
  let meta
  try { meta = await lstat(normalized) } catch (error) {
    if (isMissingFileError(error)) return undefined
    throw pathError(normalized, 'cannot inspect skill path', error)
  }
  if (meta.isSymbolicLink()) throw new SkillGuardPathError(normalized, 'skill path must not be a symbolic link')
  if (meta.isFile()) return basename(normalized) === 'SKILL.md' ? { path: await inspectEntry(normalized, 'SKILL.md', 'file', true), trustedHashKey: normalized } : undefined
  if (!meta.isDirectory()) return undefined
  const path = await inspectEntry('', 'SKILL.md', 'file', false, await inspectEntry(normalized, 'skill directory', 'dir', true), 'SKILL.md')
  return path === undefined ? undefined : { path, trustedHashKey: join(normalized, 'SKILL.md') }
}

export async function scanSkill(skillPath: string, options: ScanSkillOptions = {}): Promise<ScanResult> {
  let skill, content: string
  try { skill = await skillMarkdownPath(skillPath) } catch (error) { return unreadableResult(error) }
  if (!skill) return new ScanResult({ reasons: ['Missing SKILL.md'] })
  try { content = await readFile(skill.path, 'utf8') } catch (error) { return unreadableResult(error) }

  const reasons: string[] = []
  let injectionDetected = false, hashMismatch = false, untrustedSource = false
  if (scanContextContent(content, skill.path).includes('[BLOCKED:')) { injectionDetected = true; reasons.push('Prompt injection detected in SKILL.md') }
  if (options.trustedHashes !== undefined) {
    try {
      const expected = options.trustedHashes[skill.trustedHashKey] ?? options.trustedHashes[skill.path]
      if (expected === undefined) { hashMismatch = true; reasons.push('No trusted hash recorded for SKILL.md') }
      else if ((await hashSkillFile(skill.path)) !== expected) { hashMismatch = true; reasons.push('Content hash mismatch') }
    } catch (error) { return unreadableResult(error) }
  }
  if (options.sourceRepo !== undefined && !(options.trustedRepos ?? TRUSTED_REPOS).has(options.sourceRepo)) {
    untrustedSource = true; reasons.push(`Source repo '${options.sourceRepo}' not in trusted list`)
  }
  return new ScanResult({ reasons, hashMismatch, injectionDetected, untrustedSource })
}

async function resolveQuarantineDir(skillsRoot: string, paths: SkillGuardPaths, create: true): Promise<string>
async function resolveQuarantineDir(skillsRoot: string, paths: SkillGuardPaths, create: false): Promise<string | undefined>
async function resolveQuarantineDir(skillsRoot: string, paths: SkillGuardPaths, create: boolean): Promise<string | undefined> {
  if (paths.quarantineDirectory !== undefined) {
    const p = normalizePath(paths.quarantineDirectory)
    return create ? ensureDir(p, 'quarantine directory') : inspectEntry(p, 'quarantine directory', 'dir', false)
  }
  const hub = create ? await ensureDir('', 'skills hub directory', skillsRoot, '.hub') : await inspectEntry('', 'skills hub directory', 'dir', false, skillsRoot, '.hub')
  if (!hub) return undefined
  return create ? ensureDir('', 'quarantine directory', hub, 'quarantine') : inspectEntry('', 'quarantine directory', 'dir', false, hub, 'quarantine')
}

async function skillNameFromPath(skillsRoot: string, skillPath: string): Promise<string> {
  if (typeof skillPath !== 'string' || !skillPath.trim() || skillPath.includes('\0')) throw new SkillGuardPathError(String(skillPath), 'skill path must be a non-empty string without null bytes')
  const expanded = expandHome(skillPath.trim())
  let candidate = isAbsolute(expanded) ? resolve(expanded) : resolve(skillsRoot, expanded)
  try {
    const meta = await lstat(candidate)
    if (meta.isSymbolicLink()) throw new SkillGuardPathError(candidate, 'skill path must not be a symbolic link')
    if (meta.isDirectory()) { try { candidate = await realpath(candidate) } catch (error) { throw pathError(candidate, 'cannot resolve skill path', error) } }
  } catch (error) {
    if (error instanceof SkillGuardPathError) throw error
    if (!isMissingFileError(error)) throw pathError(candidate, 'cannot inspect skill path', error)
  }
  if (!isWithin(skillsRoot, candidate)) throw new SkillGuardPathError(skillPath, `skill must be a direct child of ${skillsRoot}`)
  return validateSkillName(relative(skillsRoot, candidate))
}

async function removeDirectoryTree(root: string, directory: string): Promise<void> {
  const safe = await containedPath(root, directory, 'skill directory')
  let entries
  try { entries = await readdir(safe, { withFileTypes: true }) } catch (error) { throw pathError(safe, 'cannot list skill directory for replacement', error) }
  for (const entry of entries) {
    const child = join(safe, entry.name)
    let meta
    try { meta = await lstat(child) } catch (error) { throw pathError(child, 'cannot inspect skill entry for replacement', error) }
    if (meta.isSymbolicLink()) throw new SkillGuardPathError(child, 'skill directory replacement refuses symbolic links')
    if (meta.isDirectory()) { await removeDirectoryTree(root, child); continue }
    if (!meta.isFile()) throw new SkillGuardPathError(child, 'skill directory replacement refuses non-file entries')
    try { await unlink(child) } catch (error) { throw pathError(child, 'cannot remove skill file for replacement', error) }
  }
  try { await rmdir(safe) } catch (error) { throw pathError(safe, 'cannot remove skill directory for replacement', error) }
}

async function copyDirectoryTree(source: string, destination: string, label: string): Promise<void> {
  let entries
  try { entries = await readdir(source, { withFileTypes: true }) } catch (error) { throw pathError(source, `cannot list ${label} source`, error) }
  try { await mkdir(destination, { recursive: true }) } catch (error) { throw pathError(destination, `cannot create ${label} destination`, error) }
  for (const entry of entries) {
    const from = join(source, entry.name), to = join(destination, entry.name)
    if (entry.isSymbolicLink()) throw new SkillGuardPathError(from, `${label} refuses symbolic links`)
    if (entry.isDirectory()) { await copyDirectoryTree(from, to, label); continue }
    if (!entry.isFile()) throw new SkillGuardPathError(from, `${label} refuses non-file entries`)
    try { await copyFile(from, to) } catch (error) { throw pathError(from, `cannot copy ${label} file`, error) }
  }
}

async function moveDirectory(source: string, destination: string, label: string): Promise<void> {
  try { await rename(source, destination); return } catch (error) { if (!hasCode(error, 'EXDEV')) throw pathError(source, `cannot ${label}`, error) }
  await copyDirectoryTree(source, destination, label)
  await removeDirectoryTree(dirname(source), source)
}

export async function quarantineSkill(skillPath: string, paths: SkillGuardPaths = {}): Promise<string> {
  const skillsRoot = await inspectEntry(normalizePath(paths.skillsDirectory ?? SKILLS_DIR), 'skills directory', 'dir', true)
  const skillName = await skillNameFromPath(skillsRoot, skillPath)
  const source = await inspectEntry('', 'active skill directory', 'dir', true, skillsRoot, skillName)
  const quarantineRoot = await resolveQuarantineDir(skillsRoot, paths, true)
  const destination = await containedChildPath(quarantineRoot, skillName, 'quarantined skill directory')
  if (isWithin(source, quarantineRoot) || isWithin(quarantineRoot, source)) throw new SkillGuardPathError(quarantineRoot, 'quarantine directory must not overlap the skill being quarantined')
  const stale = await inspectEntry('', 'quarantined skill directory', 'dir', false, quarantineRoot, skillName)
  if (stale !== undefined) await removeDirectoryTree(quarantineRoot, stale)
  await moveDirectory(source, destination, 'quarantine skill')
  return destination
}

export async function approveSkill(skillName: string, paths: SkillGuardPaths = {}): Promise<string> {
  const name = validateSkillName(skillName)
  const skillsRoot = await ensureDir(normalizePath(paths.skillsDirectory ?? SKILLS_DIR), 'skills directory')
  const quarantineRoot = await resolveQuarantineDir(skillsRoot, paths, false)
  const quarantined = quarantineRoot && await inspectEntry('', 'quarantined skill directory', 'dir', false, quarantineRoot, name)
  if (!quarantined) return `[Error] Skill '${name}' not found in quarantine.`
  const destination = await containedChildPath(skillsRoot, name, 'active skill directory')
  if (isWithin(destination, quarantined) || isWithin(quarantined, destination)) throw new SkillGuardPathError(quarantined, 'quarantined skill must not overlap its active destination')
  const replaced = await inspectEntry('', 'active skill directory', 'dir', false, skillsRoot, name)
  let backup: { readonly path: string; readonly restoreTo: string } | undefined
  if (replaced !== undefined) {
    const backupPath = await containedChildPath(skillsRoot, `.${name}.approve-${crypto.randomUUID()}.bak`, 'replaced skill backup')
    await moveDirectory(replaced, backupPath, 'set aside active skill')
    backup = { path: backupPath, restoreTo: replaced }
  }
  try { await moveDirectory(quarantined, destination, 'approve skill') } catch (error) {
    if (backup !== undefined) await moveDirectory(backup.path, backup.restoreTo, 'restore active skill')
    throw error
  }
  if (backup !== undefined) await removeDirectoryTree(skillsRoot, backup.path)
  return `Approved and activated skill '${name}'`
}
