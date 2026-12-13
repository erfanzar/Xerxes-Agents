// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { lstatSync, mkdirSync, readFileSync, readdirSync, renameSync, rmSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { withFileLock } from '../session/daemonTranscript.js'
import { parseAgentMarkdown, parseAgentMarkdownContent } from './definitions.js'

const SLUG = /^[a-z][a-z0-9-]{0,63}$/
const SLUG_MD = /^[a-z][a-z0-9-]{0,63}\.md$/

function directory(cwd: string): string {
  const base = join(cwd, '.xerxes')
  const agents = join(base, 'agents')
  for (const p of [base, agents]) {
    if (lstatSync(p, { throwIfNoEntry: false })?.isSymbolicLink()) throw new Error('Agent editing does not follow symbolic links.')
  }
  return agents
}

function target(cwd: string, id: string): string {
  const parts = id.split('/')
  if (parts.length > 17 || parts.some(p => !p || p.startsWith('.') || /[\\\0]/.test(p)) || !SLUG.test(parts.at(-1)!)) {
    throw new Error('Agent ID must be a relative path ending in a lowercase slug, up to 64 characters.')
  }
  let parent = directory(cwd)
  for (const part of parts.slice(0, -1)) {
    parent = join(parent, part)
    if (!lstatSync(parent).isDirectory()) throw new Error('Agent editing does not follow symbolic links or non-directories.')
  }
  const path = join(parent, `${parts.at(-1)}.md`)
  const stat = lstatSync(path, { throwIfNoEntry: false })
  if (stat && !stat.isFile()) throw new Error('Agent file must be a regular file.')
  return path
}

const revision = (content: string): string => new Bun.CryptoHasher('sha256').update(content).digest('hex')

export function listProjectAgents(cwd: string) {
  const dir = directory(cwd)
  const stat = lstatSync(dir, { throwIfNoEntry: false })
  if (!stat?.isDirectory()) return []
  const items: { id: string; description: string; error?: string }[] = []
  const walk = (relative: string, depth: number): void => {
    if (depth > 16) return
    const current = relative ? join(dir, relative) : dir
    for (const entry of readdirSync(current, { withFileTypes: true })) {
      if (entry.isSymbolicLink()) continue
      const name = relative ? `${relative}/${entry.name}` : entry.name
      if (entry.isDirectory() && !entry.name.startsWith('.') && !entry.name.includes('\\')) walk(name, depth + 1)
      else if (entry.isFile() && SLUG_MD.test(entry.name)) {
        const id = name.slice(0, -3)
        try { items.push({ id, description: parseAgentMarkdown(join(current, entry.name), 'project').description }) }
        catch (error) { items.push({ id, description: '', error: String(error) }) }
      }
    }
  }
  walk('', 0)
  return items.sort((a, b) => a.id.localeCompare(b.id))
}

export function readProjectAgent(cwd: string, id: string) {
  const content = readFileSync(target(cwd, id), 'utf8')
  return { id, content, revision: revision(content) }
}

export async function writeProjectAgent(cwd: string, id: string, content: string, expected: string | null) {
  const dir = directory(cwd)
  if (content.length > 256_000 || !content.trim()) throw new Error('Agent definition must contain 1–256000 characters.')
  mkdirSync(dir, { recursive: true })
  return withFileLock(join(dir, '.editor.lock'), async () => {
    directory(cwd)
    const temporary = join(dir, `.draft-${crypto.randomUUID()}.md`)
    try {
      writeFileSync(temporary, content, { encoding: 'utf8', mode: 0o600, flag: 'wx' })
      const definition = parseAgentMarkdownContent(content, id ? target(cwd, id) : temporary, 'project')
      if (!definition.description.trim()) throw new Error('Agent frontmatter.description is required for runtime discovery.')
      const resolvedId = id || definition.name
      const path = target(cwd, resolvedId)
      const filenameName = resolvedId.split('/').at(-1)!
      let existing: string | undefined
      try { existing = readFileSync(path, 'utf8') } catch (e) { if (!(typeof e === 'object' && e !== null && 'code' in e && e.code === 'ENOENT')) throw e }
      if (definition.name !== filenameName && (existing === undefined || parseAgentMarkdownContent(existing, path, 'project').name !== definition.name)) {
        throw new Error(`Frontmatter name must be ${filenameName} or the existing declared name.`)
      }
      if (existing !== undefined ? expected !== revision(existing) : expected !== null) {
        throw new Error('Agent changed on disk. Reopen it before saving; your draft has been preserved.')
      }
      renameSync(temporary, path)
      return { id: resolvedId, content, revision: revision(content) }
    } finally { rmSync(temporary, { force: true }) }
  }, { waitMs: 5000, staleMs: 30000, label: 'project agents' })
}
