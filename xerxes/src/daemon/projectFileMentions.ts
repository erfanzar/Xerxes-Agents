// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { readdir } from 'node:fs/promises'
import { relative, resolve } from 'node:path'

export const PROJECT_FILE_INDEX_LIMIT = 50_000
export const PROJECT_FILE_MENTION_LIMIT = 50
export const PROJECT_FILE_INDEX_CACHE_TTL_MS = 30_000

const BINARY_EXTENSIONS = new Set([
  '.png', '.jpg', '.jpeg', '.gif', '.webp', '.ico', '.bmp', '.tiff',
  '.mp3', '.mp4', '.wav', '.avi', '.mov', '.mkv', '.flac', '.ogg',
  '.zip', '.tar', '.gz', '.bz2', '.7z', '.rar', '.xz',
  '.woff', '.woff2', '.ttf', '.eot', '.otf',
  '.pdf', '.doc', '.docx', '.xls', '.xlsx', '.ppt', '.pptx',
  '.exe', '.dll', '.so', '.dylib', '.o', '.a', '.pyc', '.class', '.wasm',
])
const FUZZY_RANK_BASE = 10, FUZZY_PATH_RANK_BASE = 1_000

export type ProjectFileIndexSource = 'filesystem' | 'git'
export interface ProjectFileMention { readonly absolutePath: string; readonly basename: string; readonly relativePath: string }
export interface ProjectFileIndex { readonly files: readonly ProjectFileMention[]; readonly rootDirectory: string; readonly source: ProjectFileIndexSource }
export interface ProjectFileMentionSearchResult { readonly matches: readonly ProjectFileMention[]; readonly rootDirectory: string; readonly source: ProjectFileIndexSource }
export interface ProjectFileMentionIndexOptions { readonly cacheTtlMs?: number; readonly maxFiles?: number }

interface CachedIndex { readonly createdAt: number; readonly pending: Promise<ProjectFileIndex> }
interface ScoredFile { readonly file: ProjectFileMention; readonly normalizedPath: string; readonly rank: number }

export class ProjectFileMentionIndexCache {
  readonly #cache = new Map<string, CachedIndex>()
  readonly #cacheTtlMs: number
  readonly #maxFiles: number

  constructor(options: ProjectFileMentionIndexOptions = {}) {
    const ttl = options.cacheTtlMs ?? PROJECT_FILE_INDEX_CACHE_TTL_MS, max = options.maxFiles ?? PROJECT_FILE_INDEX_LIMIT
    if (!Number.isInteger(ttl) || ttl < 0) throw new RangeError('cacheTtlMs must be a non-negative integer')
    if (!Number.isInteger(max) || max <= 0) throw new RangeError('maxFiles must be a positive integer')
    this.#cacheTtlMs = ttl; this.#maxFiles = Math.min(max, PROJECT_FILE_INDEX_LIMIT)
  }

  async search(projectDirectory: string, query: string): Promise<ProjectFileMentionSearchResult> {
    const index = await this.#index(projectDirectory)
    return { rootDirectory: index.rootDirectory, source: index.source, matches: searchProjectFileIndex(index, query) }
  }

  invalidate(projectDirectory?: string): void {
    if (projectDirectory === undefined) this.#cache.clear(); else this.#cache.delete(resolve(projectDirectory))
  }

  async #index(projectDirectory: string): Promise<ProjectFileIndex> {
    const cacheKey = resolve(projectDirectory), now = Date.now()
    for (const [k, e] of this.#cache) if (now - e.createdAt >= this.#cacheTtlMs) this.#cache.delete(k)
    const cached = this.#cache.get(cacheKey)
    if (cached !== undefined && now - cached.createdAt < this.#cacheTtlMs) return await cached.pending
    if (cached !== undefined) this.#cache.delete(cacheKey)
    const entry = { createdAt: now, pending: loadProjectFileIndex(cacheKey, this.#maxFiles) }
    this.#cache.set(cacheKey, entry)
    try { return await entry.pending }
    catch (error) { if (this.#cache.get(cacheKey) === entry) this.#cache.delete(cacheKey); throw error }
  }
}

const defaultIndex = new ProjectFileMentionIndexCache()
export const searchProjectFileMentions = (projectDirectory: string, query: string): Promise<ProjectFileMentionSearchResult> => defaultIndex.search(projectDirectory, query)
export const invalidateProjectFileMentionIndex = (projectDirectory?: string): void => { defaultIndex.invalidate(projectDirectory) }
export async function resolveProjectFileMentionRoot(projectDirectory: string): Promise<string> {
  const cwd = resolve(projectDirectory)
  return (await findGitRoot(cwd)) ?? cwd
}

export function searchProjectFileIndex(index: ProjectFileIndex, query: string): readonly ProjectFileMention[] {
  const q = normalizeRel(query.startsWith('@') ? query.slice(1) : query).toLowerCase()
  const scored: ScoredFile[] = []
  for (const file of index.files) {
    const normalizedPath = file.relativePath.toLowerCase(), base = file.basename.toLowerCase()
    if (normalizedPath.includes(q)) {
      const rank = !q ? 4 : base === q ? 0 : base.startsWith(q) ? 1 : base.includes(q) ? 2 : normalizedPath.startsWith(q) ? 3 : 4
      scored.push({ file, normalizedPath, rank }); continue
    }
    const inBase = subsequenceScore(base, q), fuzzy = inBase ?? subsequenceScore(normalizedPath, q)
    if (fuzzy !== undefined) scored.push({ file, normalizedPath, rank: (inBase === undefined ? FUZZY_PATH_RANK_BASE : FUZZY_RANK_BASE) + fuzzy })
  }
  scored.sort((a, b) => a.rank - b.rank || a.file.relativePath.length - b.file.relativePath.length || cmp(a.normalizedPath, b.normalizedPath) || cmp(a.file.relativePath, b.file.relativePath))
  return scored.slice(0, PROJECT_FILE_MENTION_LIMIT).map(s => s.file)
}

async function loadProjectFileIndex(projectDirectory: string, maximum: number): Promise<ProjectFileIndex> {
  const gitRoot = await findGitRoot(projectDirectory)
  if (gitRoot !== undefined) {
    const files = await listGitProjectFiles(gitRoot, maximum)
    if (files !== undefined) return { rootDirectory: gitRoot, source: 'git', files }
  }
  const files: ProjectFileMention[] = []
  await walkDirectory(projectDirectory, projectDirectory, files, maximum)
  return { rootDirectory: projectDirectory, source: 'filesystem', files }
}

async function findGitRoot(projectDirectory: string): Promise<string | undefined> {
  const root = (await runGit(projectDirectory, ['rev-parse', '--show-toplevel']))?.trim()
  return root ? resolve(root) : undefined
}

async function listGitProjectFiles(gitRoot: string, maximum: number): Promise<readonly ProjectFileMention[] | undefined> {
  const [output, deletedOut] = await Promise.all([
    runGit(gitRoot, ['ls-files', '--cached', '--others', '--exclude-standard', '-z']),
    runGit(gitRoot, ['ls-files', '--deleted', '-z']),
  ])
  if (output === undefined) return undefined
  const deleted = new Set((deletedOut ?? '').split('\0').map(normalizeRel).filter(Boolean))
  const files: ProjectFileMention[] = [], seen = new Set<string>()
  for (const rawPath of output.split('\0')) {
    if (files.length >= maximum) break
    const rel = normalizeRel(rawPath)
    if (!rel || rel === '..' || rel.startsWith('../') || isBinary(rel) || seen.has(rel)) continue
    seen.add(rel)
    if (!deleted.has(rel)) files.push(projectFile(gitRoot, rel))
  }
  return files
}

async function runGit(cwd: string, args: readonly string[]): Promise<string | undefined> {
  try {
    const proc = Bun.spawn(['git', ...args], { cwd, stdin: 'ignore', stdout: 'pipe', stderr: 'ignore' })
    const [exitCode, output] = await Promise.all([proc.exited, new Response(proc.stdout).text()])
    return exitCode === 0 ? output : undefined
  } catch { return undefined }
}

async function walkDirectory(root: string, dir: string, files: ProjectFileMention[], maximum: number): Promise<void> {
  let entries
  try { entries = await readdir(dir, { withFileTypes: true }) }
  catch (error) {
    const code = typeof error === 'object' && error !== null && 'code' in error ? (error as { code?: unknown }).code : undefined
    if (code === 'EACCES' || code === 'ENOENT' || code === 'EPERM') return
    throw error
  }
  entries.sort((a, b) => cmp(a.name, b.name))
  for (const entry of entries) {
    if (files.length >= maximum) return
    const abs = resolve(dir, entry.name)
    if (entry.isDirectory()) { if (entry.name !== 'node_modules' && !entry.name.startsWith('.')) await walkDirectory(root, abs, files, maximum); continue }
    if (!entry.isFile()) continue
    const rel = normalizeRel(relative(root, abs))
    if (rel && !isBinary(rel)) files.push(projectFile(root, rel))
  }
}

function projectFile(root: string, relativePath: string): ProjectFileMention {
  const sep = relativePath.lastIndexOf('/')
  return { relativePath, absolutePath: resolve(root, ...relativePath.split('/')), basename: sep < 0 ? relativePath : relativePath.slice(sep + 1) }
}

const normalizeRel = (p: string): string => p.replaceAll('\\', '/').replace(/^\.\/+/, '').replace(/\/{2,}/g, '/')
const isBinary = (p: string): boolean => { const ext = p.lastIndexOf('.'); return ext >= 0 && BINARY_EXTENSIONS.has(p.slice(ext).toLowerCase()) }
const cmp = (a: string, b: string): number => (a < b ? -1 : a > b ? 1 : 0)

function subsequenceScore(haystack: string, query: string): number | undefined {
  if (!query) return undefined
  let cursor = 0, first = -1, consecutive = 0, previous = -2
  for (const ch of query) {
    const found = haystack.indexOf(ch, cursor)
    if (found === -1) return undefined
    if (first === -1) first = found
    if (found === previous + 1) consecutive += 1
    previous = found; cursor = found + 1
  }
  return Math.max(0, cursor - first - consecutive) + (first === 0 ? 0 : 1)
}
