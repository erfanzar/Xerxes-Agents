// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { Dirent } from 'node:fs'
import { lstat, open, readdir, readFile, realpath } from 'node:fs/promises'
import { isAbsolute, join, relative, resolve, sep } from 'node:path'

import { expandHome } from '../core/atomicFs.js'
import { scanContextContent } from '../security/promptScanner.js'

export const PROJECT_AGENTS_DIR = '.agents'
export const PROJECT_AGENT_CONTEXT_FILES = ['AGENTS.md', 'SKILL_MAP.md', 'ops/OPS.md', 'projects/README.md'] as const

const ON_DEMAND_DIRS = ['commands', 'agents', 'references'] as const
const CONTEXT_ROOTS = [
  { name: '.agents', excluded: ['skills', ...ON_DEMAND_DIRS], priority: PROJECT_AGENT_CONTEXT_FILES },
  { name: '.xerxes', excluded: ['agents', 'skills', 'commands', 'plugins', 'review', 'reports', 'lessons', 'memory'], priority: ['AGENTS.md', 'README.md', 'repo-map.yaml', 'repo-map.yml', 'ops/OPS.md', 'projects/README.md'] },
] as const
const MAX_DISCOVERED_CONTEXT_FILES = 200
const MAX_DISCOVERY_DEPTH = 8
const MAX_ON_DEMAND_PATHS = 24
const MAX_ON_DEMAND_BYTES = 1_600
const MAX_ON_DEMAND_DIRECTORIES = 200
const SAFE_INDEX_SEGMENT = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}(?![\s\S])/
/**
 * Total eager bytes for discovered workspace files (same size as MAX_BOOTSTRAP_INSTRUCTIONS_BYTES),
 * so the bootstrap layer stays inside its prompt budget. Priority files and `rules/` stay eager;
 * anything past the budget is listed on demand instead of being cut mid-file.
 */
export const MAX_EAGER_WORKSPACE_BYTES = 32 * 1024
const MAX_HEADING_CHARS = 80
const HEADING_PROBE_BYTES = 4_096

export interface ProjectAgentWorkspaceContextOptions {
  readonly agentsDir: string; readonly loadedFiles: readonly string[]; readonly prompt: string; readonly root: string
}
export interface LoadProjectAgentWorkspaceOptions { readonly maxBytesPerFile?: number; readonly maxEagerBytes?: number }

export class ProjectAgentWorkspaceContext {
  readonly agentsDir: string; readonly loadedFiles: readonly string[]; readonly prompt: string; readonly root: string
  constructor(options: ProjectAgentWorkspaceContextOptions) {
    this.root = options.root; this.agentsDir = options.agentsDir; this.prompt = options.prompt
    this.loadedFiles = Object.freeze([...options.loadedFiles])
    Object.freeze(this)
  }
}

export const projectAgentsDir = (projectRoot: string): string => join(normalizeProjectRoot(projectRoot), PROJECT_AGENTS_DIR)
export const projectAgentSkillsDir = (projectRoot: string): string => join(projectAgentsDir(projectRoot), 'skills')

export async function loadProjectAgentWorkspace(
  projectRoot: string,
  options: LoadProjectAgentWorkspaceOptions = {},
): Promise<ProjectAgentWorkspaceContext> {
  const maximum = options.maxBytesPerFile ?? 6_000
  if (!Number.isSafeInteger(maximum) || maximum < 0) throw new RangeError('maxBytesPerFile must be a non-negative safe integer')
  const maxEager = options.maxEagerBytes ?? MAX_EAGER_WORKSPACE_BYTES
  if (!Number.isSafeInteger(maxEager) || maxEager < 0) throw new RangeError('maxEagerBytes must be a non-negative safe integer')
  const lexicalRoot = normalizeProjectRoot(projectRoot)
  const root = await canonicalDirOrLexical(lexicalRoot)
  const agentsDir = join(root, PROJECT_AGENTS_DIR)
  const parts = [
    '# Project Agent Workspace', `Project: ${root}`, '',
    'This is project-owned operating context from `.agents/` and `.xerxes/`.',
    'Skills, commands, and specialist definitions are discovered separately and load on demand.',
    'Files clipped with a truncation note can be read directly with normal file tools.',
  ]
  const loadedFiles: string[] = []
  const overflow: { readonly label: string; readonly content: string }[] = []
  let eagerBytes = 0

  for (const ctxRoot of CONTEXT_ROOTS) {
    const dir = await containedDirectory(root, join(root, ctxRoot.name))
    if (!dir) continue
    const relOf = (candidate: string) => relative(dir, candidate).split(sep).join('/')
    const isPinned = (rel: string) => (ctxRoot.priority as readonly string[]).includes(rel) || rel.startsWith('rules/')
    // Pinned files (priority files and rules/) claim the eager budget before discretionary ones; order is otherwise stable.
    const ordered = await orderedContextFiles(dir, ctxRoot.priority, ctxRoot.excluded)
    const candidates = [...ordered.filter(c => isPinned(relOf(c))), ...ordered.filter(c => !isPinned(relOf(c)))]
    for (const candidate of candidates) {
      if (loadedFiles.length + overflow.length >= MAX_DISCOVERED_CONTEXT_FILES) break
      const content = await loadContextFile(root, dir, candidate, maximum)
      if (!content?.trim()) continue
      const rel = relOf(candidate)
      const label = `${ctxRoot.name}/${rel}`
      const safe = scanContextContent(content, `Project agent workspace: ${candidate}`).trim()
      const size = Buffer.byteLength(safe, 'utf8')
      const pinned = isPinned(rel)
      if (!pinned && eagerBytes + size > maxEager) { overflow.push({ label, content: safe }); continue }
      eagerBytes += size
      loadedFiles.push(candidate)
      parts.push('', `## ${label}`, safe)
    }
  }
  const catalog = createCatalog()
  // Over-budget files claim catalog slots first: unlike command/agent/reference files they are otherwise absent.
  // Names with unsafe segments are never advertised, matching the directory catalog, but still counted.
  for (const o of overflow) {
    if (o.label.split('/').slice(1).every(s => SAFE_INDEX_SEGMENT.test(s))) catalog.add(o.label, headingOf(o.content, o.label))
    else catalog.omit()
  }
  await addOnDemandDirectories(agentsDir, catalog)
  const onDemandPaths = catalog.lines
  if (catalog.omitted() > 0) onDemandPaths.push(`- (${catalog.omitted()} more project files under .agents/ or .xerxes/ not listed; find them with GlobTool or ListDir.)`)
  if (onDemandPaths.length) parts.push('', '## On-demand project files',
    'Read a listed project-relative file with normal file tools only when the task needs it.', ...onDemandPaths)
  return new ProjectAgentWorkspaceContext({ root, agentsDir, prompt: loadedFiles.length || onDemandPaths.length ? parts.join('\n').trim() : '', loadedFiles })
}

interface Catalog {
  readonly lines: string[]; add(path: string, heading: string): void; fits(path: string): boolean; full(): boolean
  omit(): void; omitted(): number
}

function createCatalog(): Catalog {
  const lines: string[] = []
  let bytes = 0, omitted = 0
  const render = (path: string, heading: string) => `- \`${path}\`${heading ? ` - ${heading}` : ''}`
  const size = (line: string) => Buffer.byteLength(line, 'utf8') + 1
  return {
    lines,
    full: () => lines.length >= MAX_ON_DEMAND_PATHS,
    fits: path => bytes + size(render(path, '')) <= MAX_ON_DEMAND_BYTES,
    omit: () => { omitted += 1 },
    omitted: () => omitted,
    add(path, heading) {
      if (lines.length >= MAX_ON_DEMAND_PATHS) { omitted += 1; return }
      const line = render(path, heading)
      if (bytes + size(line) > MAX_ON_DEMAND_BYTES) { omitted += 1; return }
      lines.push(line); bytes += size(line)
    },
  }
}

/** First Markdown heading, scanned and flattened to one short line; '' when absent or unsafe. */
function headingOf(text: string, label: string): string {
  const match = /^[ \t]{0,3}#{1,6}[ \t]+(.+?)[ \t#]*$/m.exec(text)
  if (!match?.[1]) return ''
  const scanned = scanContextContent(match[1], `Project on-demand file: ${label}`)
  if (scanned.includes('[BLOCKED:')) return ''
  const flat = scanned.replace(/[`\u0000-\u001f\u007f]/g, '').replace(/\s+/g, ' ').trim()
  return flat.length <= MAX_HEADING_CHARS ? flat : `${flat.slice(0, MAX_HEADING_CHARS - 1)}…`
}

async function readHead(path: string): Promise<string> {
  try {
    const handle = await open(path, 'r')
    try {
      const buffer = Buffer.alloc(HEADING_PROBE_BYTES)
      const { bytesRead } = await handle.read(buffer, 0, HEADING_PROBE_BYTES, 0)
      return buffer.subarray(0, bytesRead).toString('utf8')
    } finally { await handle.close() }
  } catch { return '' }
}

async function addOnDemandDirectories(agentsDir: string, catalog: Catalog): Promise<void> {
  let directories = 0
  // Unlike the existing eager context, the index only advertises direct project paths,
  // never aliases (including a .agents symlink into .xerxes or another subtree).
  async function entriesAt(dir: string): Promise<Dirent[]> {
    try {
      if (!(await lstat(dir)).isDirectory() || await realpath(dir) !== dir) return []
      const entries = await readdir(dir, { withFileTypes: true })
      return entries.some(e => e.name === '.git') ? [] : entries
    } catch { return [] }
  }
  if (!(await entriesAt(agentsDir)).length) return

  async function walk(dir: string, label: string, depth: number): Promise<void> {
    // Keep walking once the catalog is full (still bounded by depth and directory caps) so skipped files are counted.
    if (depth > MAX_DISCOVERY_DEPTH || directories >= MAX_ON_DEMAND_DIRECTORIES) return
    directories++
    const entries = (await entriesAt(dir)).sort((a, b) => a.name < b.name ? -1 : a.name > b.name ? 1 : 0)
    for (const entry of entries) {
      if (!SAFE_INDEX_SEGMENT.test(entry.name) || entry.name === 'node_modules') continue
      const path = `${label}/${entry.name}`
      if (entry.isDirectory()) await walk(join(dir, entry.name), path, depth + 1)
      else if (entry.isFile() && entry.name.endsWith('.md')) {
        if (catalog.full() || !catalog.fits(path)) catalog.omit()
        else catalog.add(path, headingOf(await readHead(join(dir, entry.name)), path))
      }
    }
  }

  for (const subdir of ON_DEMAND_DIRS) await walk(join(agentsDir, subdir), `${PROJECT_AGENTS_DIR}/${subdir}`, 0)
}

async function canonicalDirOrLexical(path: string): Promise<string> {
  try { const canonical = await realpath(path); return (await lstat(canonical)).isDirectory() ? canonical : path } catch { return path }
}

async function orderedContextFiles(canonicalDir: string, priorityFiles: readonly string[], excluded: readonly string[]): Promise<string[]> {
  const priority = priorityFiles.map(p => join(canonicalDir, ...p.split('/')))
  const prioritySet = new Set(priority.map(p => resolve(p)))
  const discovered = await discoverMarkdownFiles(canonicalDir, excluded)
  const rest = discovered.filter(p => !prioritySet.has(resolve(p))).sort((a, b) => (a < b ? -1 : a > b ? 1 : 0))
  return [...priority, ...rest]
}

async function discoverMarkdownFiles(agentsDir: string, excluded: readonly string[]): Promise<string[]> {
  const discovered: string[] = []
  async function walk(dir: string, depth: number): Promise<void> {
    if (depth > MAX_DISCOVERY_DEPTH || discovered.length >= MAX_DISCOVERED_CONTEXT_FILES) return
    let entries: Dirent[]
    try { entries = await readdir(dir, { withFileTypes: true }) } catch { return }
    if (depth > 0 && entries.some(e => e.name === '.git')) return
    for (const e of entries) {
      if (discovered.length >= MAX_DISCOVERED_CONTEXT_FILES) return
      const candidate = join(dir, e.name)
      if (e.isDirectory()) {
        if ((depth === 0 && excluded.includes(e.name)) || e.name.startsWith('.') || e.name === 'node_modules') continue
        await walk(candidate, depth + 1)
      } else if (e.isFile() && e.name.endsWith('.md')) {
        discovered.push(candidate)
      }
    }
  }
  await walk(agentsDir, 0)
  return discovered
}

async function containedDirectory(root: string, candidate: string): Promise<string | undefined> {
  try {
    const canonical = await realpath(candidate)
    return (await lstat(canonical)).isDirectory() && isWithin(root, canonical) ? canonical : undefined
  } catch { return undefined }
}

async function loadContextFile(root: string, agentsDir: string, candidate: string, maximum: number): Promise<string | undefined> {
  if (!isWithin(agentsDir, candidate)) return undefined
  try {
    if (!(await lstat(candidate)).isFile()) return undefined
    const canonical = await realpath(candidate)
    if (!isWithin(root, canonical) || !isWithin(agentsDir, canonical)) return undefined
    return clipUtf8(await readFile(canonical, 'utf8'), maximum)
  } catch { return undefined }
}

function clipUtf8(content: string, maximum: number): string {
  const buf = Buffer.from(content, 'utf8')
  if (buf.length <= maximum) return content
  let end = Math.min(maximum, buf.length)
  while (end > 0 && ((buf[end] ?? 0) & 0xc0) === 0x80) end -= 1
  return `${buf.subarray(0, end).toString('utf8')}\n\n[truncated: read this file directly for the rest]`
}

function normalizeProjectRoot(projectRoot: string): string {
  if (typeof projectRoot !== 'string' || !projectRoot.trim()) throw new TypeError('projectRoot must be a non-empty string')
  if (projectRoot.includes('\0')) throw new TypeError('projectRoot must not contain a null byte')
  return resolve(expandHome(projectRoot.trim()))
}

const isWithin = (root: string, candidate: string): boolean => {
  const rel = relative(root, candidate)
  return rel === '' || (!rel.startsWith(`..${sep}`) && rel !== '..' && !isAbsolute(rel))
}
