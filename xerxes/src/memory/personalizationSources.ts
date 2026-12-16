// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { opendir } from 'node:fs/promises'
import { join } from 'node:path'
import { type LocalProfilePreview, type LocalProfileSource } from '../client/personalization.js'
import { comparableText, extractProfileDrafts, profileTextProblem } from '../client/personalizationRecall.js'
import { directory, PrivateReadError, readPrivateText } from './personalizationFile.js'

// Bound both directory enumeration and content reads, including trees with no matches.
const MAX_DRAFTS = 2_000, MAX_ENTRIES = 1024, MAX_PROJECTS = 128, MAX_FILES = 128
const CODEX_FILES = ['memory_summary.md', 'MEMORY.md']

function preview(source: LocalProfileSource, path: string): LocalProfilePreview {
  return { source, path, files: 0, drafts: [], duplicates: 0, sensitive: 0, unsafe: 0, unreadable: 0, binary: 0, large: 0, limited: false }
}

function skipped(result: LocalProfilePreview, error: unknown) {
  result[error instanceof PrivateReadError ? error.kind : 'unreadable']++
}

// Recheck the whole fixed chain with the file open. Refuse even in-tree links.
// Never follow an index entry, Markdown link, front matter path or runtime setting.
async function safeDirectory(root: string, parts: readonly string[]): Promise<boolean> {
  let path = root
  if (!await directory(path, false, 0o022)) return false
  for (const part of parts) {
    path = join(path, part)
    if (!await directory(path, false, 0o022)) return false
  }
  return true
}

async function collect(result: LocalProfilePreview, seen: Set<string>, root: string, parts: readonly string[], name: string) {
  try {
    const safe = () => safeDirectory(root, parts)
    if (!await safe()) return
    const text = await readPrivateText(join(root, ...parts, name), result.source === 'legacy' ? 32 * 1024 : 64_000, 0o022, safe)
    if (text === undefined) return
    if (/[\x00-\x08\x0b-\x0c\x0e-\x1f\x7f-\x9f]/.test(text)) throw new PrivateReadError('binary')
    const file = result.source === 'legacy' ? result.path : join('~', ...parts, name)
    result.files++
    for (const draft of extractProfileDrafts(text, 'summary', 'global', undefined, result)) {
      const key = comparableText(draft.text)
      if (seen.has(key)) result.duplicates++
      else if (result.drafts.length < MAX_DRAFTS) { seen.add(key); result.drafts.push({ ...draft, file }) }
      else { result.limited = true; break }
    }
  } catch (error) { skipped(result, error) }
}

async function claudeProjects(root: string, result: LocalProfilePreview) {
  let entries = 0, projects = 0, files = 0
  const seen = new Set<string>()
  async function visit(parts: string[], projectList: boolean): Promise<void> {
    try {
      if (!await safeDirectory(root, parts)) return
      for await (const entry of await opendir(join(root, ...parts))) {
        if (++entries > MAX_ENTRIES || result.limited) { result.limited = true; break }
        if (entry.name.startsWith('.')) continue
        if (profileTextProblem(entry.name) || /(?:^|[-_. ])(?:passwords?|credentials?|tokens?|secrets?|api[-_]?keys?|private[-_]?keys?)(?:[-_. ]|$)/i.test(entry.name)) {
          result.sensitive++
          continue
        }
        if (projectList) {
          if (entry.isSymbolicLink()) { result.unsafe++; continue }
          if (!entry.isDirectory()) continue
          if (++projects > MAX_PROJECTS) { result.limited = true; break }
          await visit([...parts, entry.name, 'memory'], false)
        } else if (/\.md$/i.test(entry.name)) {
          if (++files > MAX_FILES) { result.limited = true; break }
          await collect(result, seen, root, parts, entry.name)
        }
      }
    } catch (error) { skipped(result, error) }
  }
  await visit(['.claude', 'projects'], true)
}

/** Called only by the explicit owner preview RPC. Do not scan raw transcripts,
 * rollouts, tool instructions, credentials, or arbitrary Markdown below home. */
export async function scanUserProfile(home: string, userHome: string): Promise<LocalProfilePreview> {
  const legacy = preview('legacy', join(home === join(userHome, '.xerxes') ? '~/.xerxes' : home, 'memory', 'USER.md'))
  await collect(legacy, new Set(), home, ['memory'], 'USER.md')
  return legacy
}

export async function scanLocalProfiles(home: string, userHome: string): Promise<LocalProfilePreview[]> {
  const legacy = await scanUserProfile(home, userHome)
  const claude = preview('claude', '~/.claude/projects/*/memory/*.md')
  const codex = preview('codex', CODEX_FILES.map(name => '~/.codex/memories/' + name).join('\n'))
  await claudeProjects(userHome, claude)
  const memories = ['.codex', 'memories'], seen = new Set<string>()
  try {
    if (await safeDirectory(userHome, memories)) {
      for (const name of CODEX_FILES) await collect(codex, seen, userHome, memories, name)
    }
  } catch (error) { skipped(codex, error) }
  return [legacy, claude, codex]
}
