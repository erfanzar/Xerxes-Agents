// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { readFile, readdir, stat } from 'node:fs/promises'
import { basename, dirname, join, resolve } from 'node:path'

import { errorMessage } from '../../core/parse.js'
import { MAX_SKILL_FILE_BYTES } from '../skills.js'
import { normalizeSkillSearchLimit, requireSkillSearchQuery, SkillSourceError, SkillSourceNotFoundError, type SkillBundle, type SkillSearchHit, type SkillSource } from './base.js'

const SKILL_MARKDOWN_FILE = 'SKILL.md'
export interface LocalSkillSourceOptions { readonly root: string }

export class LocalSkillSource implements SkillSource {
  readonly name = 'local'; readonly root: string
  constructor(options: LocalSkillSourceOptions) {
    if (!options.root.trim()) throw new SkillSourceError('local skill source root must be a non-empty path')
    this.root = resolve(options.root)
  }

  async search(query: string, limit = 20): Promise<readonly SkillSearchHit[]> {
    const q = requireSkillSearchQuery(query).toLowerCase(), max = normalizeSkillSearchLimit(limit)
    if (max === 0) return []
    const hits: SkillSearchHit[] = []
    for (const skillPath of await localSkillMarkdownPaths(this.root)) {
      let body: string
      try { body = await readBoundedSkillFile(skillPath) } catch { continue }
      const name = basename(dirname(skillPath))
      if (body.toLowerCase().includes(q) || name.toLowerCase().includes(q)) {
        hits.push({ name, description: firstDescriptionLine(body), sourceName: this.name, version: extractSkillVersion(body), tags: [] })
        if (hits.length >= max) break
      }
    }
    return hits
  }

  async fetch(identifier: string): Promise<SkillBundle> {
    if (typeof identifier !== 'string' || !identifier || identifier === '.' || identifier === '..' || identifier.includes('/') || identifier.includes('\\') || identifier.includes('\0')) {
      throw new SkillSourceError('local skill identifier must be a single directory name')
    }
    const skillPath = (await localSkillMarkdownPaths(this.root)).find(p => basename(dirname(p)) === identifier)
    if (!skillPath) throw new SkillSourceNotFoundError(this.root, identifier)
    try {
      const body = await readBoundedSkillFile(skillPath)
      return { name: identifier, version: extractSkillVersion(body), bodyMarkdown: body, metadata: {}, sourceName: this.name }
    } catch (error) { throw new SkillSourceError(`cannot read local skill ${identifier}: ${errorMessage(error)}`, { cause: error }) }
  }
}

export function extractSkillVersion(body: string): string {
  for (const line of body.split(/\r?\n/).slice(0, 20)) {
    const match = /^version:\s*(.*)$/i.exec(line)
    if (match?.[1] !== undefined) return match[1].trim().replace(/^(?:"([\s\S]*)"|'([\s\S]*)')$/, '$1$2')
  }
  return '0.0.1'
}

export function firstDescriptionLine(body: string): string {
  const lines = body.split(/\r?\n/)
  let frontmatter = lines[0]?.trim() === '---'
  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i]?.trim()
    if (line === undefined) continue
    if (frontmatter) { if (i > 0 && line === '---') frontmatter = false; continue }
    if (line && !line.startsWith('#')) return line.slice(0, 200)
  }
  return ''
}

async function localSkillMarkdownPaths(root: string): Promise<readonly string[]> {
  const found: string[] = [], dirs = [root]
  while (dirs.length) {
    const dir = dirs.pop()!
    try {
      for (const entry of (await readdir(dir, { encoding: 'utf8', withFileTypes: true })).sort((a, b) => a.name.localeCompare(b.name))) {
        const path = join(dir, entry.name)
        if (entry.isDirectory()) dirs.push(path)
        else if (entry.isFile() && entry.name === SKILL_MARKDOWN_FILE) found.push(path)
      }
    } catch { continue }
  }
  return found.sort((a, b) => a.localeCompare(b))
}

async function readBoundedSkillFile(path: string): Promise<string> {
  const meta = await stat(path)
  if (!meta.isFile() || meta.size > MAX_SKILL_FILE_BYTES) throw new SkillSourceError(`skill file exceeds the ${MAX_SKILL_FILE_BYTES}-byte limit: ${path}`)
  return readFile(path, 'utf8')
}
