// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { Dirent } from 'node:fs'
import { lstat, readdir, readFile, realpath } from 'node:fs/promises'
import { isAbsolute, join, relative, resolve, sep } from 'node:path'

import { expandHome } from '../core/atomicFs.js'
import { scanContextContent } from '../security/promptScanner.js'

export const PROJECT_AGENTS_DIR = '.agents'
export const PROJECT_AGENT_CONTEXT_FILES = ['AGENTS.md', 'SKILL_MAP.md', 'ops/OPS.md', 'projects/README.md'] as const

const CONTEXT_ROOTS = [
  { name: '.agents', excluded: ['skills'], priority: PROJECT_AGENT_CONTEXT_FILES },
  { name: '.xerxes', excluded: ['agents', 'skills', 'commands', 'plugins', 'review', 'reports', 'lessons', 'memory'], priority: ['AGENTS.md', 'README.md', 'repo-map.yaml', 'repo-map.yml', 'ops/OPS.md', 'projects/README.md'] },
] as const
const MAX_DISCOVERED_CONTEXT_FILES = 200
const MAX_DISCOVERY_DEPTH = 8

export interface ProjectAgentWorkspaceContextOptions {
  readonly agentsDir: string; readonly loadedFiles: readonly string[]; readonly prompt: string; readonly root: string
}
export interface LoadProjectAgentWorkspaceOptions { readonly maxBytesPerFile?: number }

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

  for (const ctxRoot of CONTEXT_ROOTS) {
    const dir = await containedDirectory(root, join(root, ctxRoot.name))
    if (!dir) continue
    for (const candidate of await orderedContextFiles(dir, ctxRoot.priority, ctxRoot.excluded)) {
      if (loadedFiles.length >= MAX_DISCOVERED_CONTEXT_FILES) break
      const content = await loadContextFile(root, dir, candidate, maximum)
      if (!content?.trim()) continue
      const rel = relative(dir, candidate).split(sep).join('/')
      loadedFiles.push(candidate)
      parts.push('', `## ${ctxRoot.name}/${rel}`, scanContextContent(content, `Project agent workspace: ${candidate}`).trim())
    }
  }
  return new ProjectAgentWorkspaceContext({ root, agentsDir, prompt: loadedFiles.length ? parts.join('\n').trim() : '', loadedFiles })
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
