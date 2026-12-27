// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Finds the documents a turn made or changed, by any tool or script, so a chat can show them without being asked. */

import { existsSync } from 'node:fs'
import { readdir, realpath, stat } from 'node:fs/promises'
import { homedir, tmpdir } from 'node:os'
import { isAbsolute, join, relative, resolve, sep } from 'node:path'

import { isMadeFileType, isOfficeFile, MAX_MADE_FILES, madeFileName, readMadeFiles, type MadeFile } from '../client/madeFiles.js'
import { isRecord } from '../core/parse.js'
import { isCodeProjectFolder } from '../runtime/objectiveGuard.js'

export const MADE_FILES_KEY = 'made_files'
const MAX_KEPT_TURNS = 80, MAX_ENTRIES = 5_000, MAX_DEPTH = 6, MAX_NAMED = 60, WALK_MS = 1_500
const SKIPPED_FOLDERS = new Set(['node_modules', '__pycache__', 'venv', 'Library'])
/** What people put into a chat. A copy the agent made there only counts when the reply names it. */
const UPLOADS = 'Attachments'

export interface MadeFilesRequest {
  readonly cwd: string
  /** When the turn began, in epoch milliseconds. */
  readonly since: number
  /** The turn's own messages: what the tools were given, what they returned and the reply. */
  readonly messages: readonly Readonly<Record<string, unknown>>[]
  /** Another chat worked in the same folder meanwhile, so a file nobody named may be its own. */
  readonly shared?: boolean
  /** Files earlier turns made; many tools replace a file to change it, so its dates alone say "new". */
  readonly known?: ReadonlySet<string>
  readonly home?: string
  /** Where scripts leave leftovers: a file there is only shown when the chat's own folder is there too. */
  readonly temporary?: readonly string[]
}

const inside = (folder: string, path: string): boolean => path === folder || path.startsWith(folder.endsWith(sep) ? folder : folder + sep)
const hiddenIn = (path: string): boolean => path.split(/[\\/]/).some(part => part.startsWith('.') && part !== '.' && part !== '..')
const real = (path: string): Promise<string> => realpath(path).catch(() => resolve(path))

function textsOf(value: unknown, out: string[], depth = 0): void {
  if (typeof value === 'string') { if (value) out.push(value) } else if (depth < 6 && value && typeof value === 'object') for (const v of Object.values(value)) textsOf(v, out, depth + 1)
}

/** Tool arguments and results are often JSON text; the paths in them are easier to find once they are strings again. */
function unpacked(value: unknown, out: string[]): void {
  if (typeof value === 'string' && /^\s*[{[]/.test(value)) { try { textsOf(JSON.parse(value), out); return } catch { /* cut short or not JSON */ } }
  textsOf(value, out)
}

function turnTexts(messages: MadeFilesRequest['messages']): { readonly all: string[]; readonly reply: string } {
  const all: string[] = []
  let reply = ''
  for (const m of messages) {
    if (m.role === 'user' || m.role === 'system') continue
    if (m.role === 'assistant') { const said: string[] = []; textsOf(m.content, said); if (said.length) reply = said.join('\n') }
    unpacked(m.content, all)
    for (const call of Array.isArray(m.tool_calls) ? m.tool_calls : []) {
      const args = isRecord(call) && isRecord(call.function) ? call.function.arguments : undefined
      unpacked(args, all)
    }
  }
  return { all, reply }
}

/** Absolute and `~/` paths to a document anywhere in the turn's text. */
function namedPaths(texts: readonly string[], home: string): string[] {
  const found = new Set<string>()
  const add = (raw: string): void => {
    const path = raw.trim().replace(/^file:\/\//, '').replace(/^~(?=\/)/, home)
    if (found.size < MAX_NAMED && isAbsolute(path) && isMadeFileType(path) && path.length < 1_024) found.add(resolve(path))
  }
  for (const text of texts) {
    for (const line of text.slice(0, 200_000).split('\n')) if (/^\s*(?:~\/|\/|file:\/\/|[A-Za-z]:\\)/.test(line)) add(line)
    for (const m of text.slice(0, 200_000).matchAll(/[`"'“(]((?:~|\/|file:\/\/)[^`"'”)\n]{1,600})[`"'”)]|(?:^|\s)((?:~\/|\/|file:\/\/)[^\s`"'<>|]{1,600})/g)) add((m[1] ?? m[2]!).replace(/[.,;:]+$/, ''))
  }
  return [...found]
}

async function walk(root: string, since: number): Promise<{ path: string; file: Found }[]> {
  const files: { path: string; file: Found }[] = [], stopAt = Date.now() + WALK_MS
  let seen = 0, level = [root]
  for (let depth = 0; depth < MAX_DEPTH && level.length; depth += 1) {
    const next: string[] = []
    for (const folder of level) {
      if (seen >= MAX_ENTRIES || Date.now() > stopAt) return files
      const entries = await readdir(folder, { withFileTypes: true }).catch(() => [])
      seen += entries.length
      const documents = entries.filter(e => e.isFile() && !/^(?:\.|~\$)/.test(e.name) && isMadeFileType(e.name)).map(e => join(folder, e.name))
      for (const [i, file] of (await Promise.all(documents.map(p => freshFile(p, since)))).entries()) if (file) files.push({ path: documents[i]!, file })
      for (const e of entries) if (e.isDirectory() && !e.name.startsWith('.') && !SKIPPED_FOLDERS.has(e.name)) next.push(join(folder, e.name))
    }
    level = next
  }
  return files
}

interface Found { readonly size: number; readonly modifiedAt: number; readonly isNew: boolean }
/** A copy can keep its old date, so a file also counts as fresh when it was created during the turn. */
async function freshFile(path: string, since: number): Promise<Found | undefined> {
  const info = await stat(path).catch(() => undefined)
  if (!info?.isFile() || info.size === 0) return undefined
  const isNew = info.birthtimeMs >= since
  // A Keynote deck is a zip archive; a `.key` that is not one is a security key.
  if (/\.key$/i.test(path) && await Bun.file(path).slice(0, 2).text().catch(() => '') !== 'PK') return undefined
  return isNew || info.mtimeMs >= since ? { size: info.size, modifiedAt: Math.round(info.mtimeMs), isNew } : undefined
}

/** The folder is worth reading through: never a whole home folder or disk, where macOS would also ask for permission. */
const walkable = (root: string, home: string): boolean => root !== sep && !inside(root, home)

export async function findMadeFiles(request: MadeFilesRequest): Promise<MadeFile[]> {
  const home = await real(request.home ?? homedir()), root = await real(request.cwd)
  const { all, reply } = turnTexts(request.messages)
  const found = new Map<string, Found>()
  if (existsSync(root) && walkable(root, home)) for (const { path, file } of await walk(root, request.since)) found.set(path, file)
  const temporary = await Promise.all((request.temporary ?? [tmpdir(), '/tmp', '/private/tmp', '/var/folders']).map(real))
  for (const named of namedPaths(all, home)) {
    const path = await real(named)
    if (found.has(path) || (!inside(root, path) && (temporary.some(t => inside(t, path)) || hiddenIn(relative(home, path))))) continue
    if (inside(root, path) && hiddenIn(relative(root, path))) continue
    const file = await freshFile(path, request.since)
    if (file) found.set(path, file)
  }
  if (!found.size) return []

  const codeProject = isCodeProjectFolder(root), said = all.join('\n').toLowerCase(), answer = reply.toLowerCase()
  const rows = [...found].map(([path, file]) => {
    const name = madeFileName(path).toLowerCase(), local = inside(root, path) ? relative(root, path) : path
    return { path: local, file, name, inReply: answer.includes(name), at: answer.indexOf(name), mentioned: said.includes(name), office: isOfficeFile(path), page: /\.html?$/i.test(path), depth: isAbsolute(local) ? 0 : local.split(sep).length }
  }).filter(r => (!codeProject || r.office) && (r.inReply || r.path.split(sep)[0] !== UPLOADS) && (r.mentioned || !request.shared))
  // Pictures, tables and notes on the way to a document are its ingredients: show them only when the reply names them.
  const main = rows.filter(r => r.inReply || r.office)
  const pages = main.length ? main : rows.filter(r => r.page)
  const shown = pages.length ? pages : rows
  return shown
    .sort((a, b) => Number(b.inReply) - Number(a.inReply) || Number(b.office) - Number(a.office) || Number(b.page) - Number(a.page) || a.at - b.at || a.depth - b.depth || b.file.modifiedAt - a.file.modifiedAt || a.path.localeCompare(b.path))
    .slice(0, MAX_MADE_FILES)
    .map(r => ({ path: r.path, size: r.file.size, modified_at: r.file.modifiedAt, status: r.file.isNew && !request.known?.has(r.path) ? 'new' : 'updated' }))
}

/** Kept in the chat's metadata by turn, so a reopened chat shows the same cards. It never reaches the model. */
export function withMadeFiles(metadata: Record<string, unknown>, turnId: string, files: readonly MadeFile[]): void {
  const kept = Array.isArray(metadata[MADE_FILES_KEY]) ? metadata[MADE_FILES_KEY] as unknown[] : []
  metadata[MADE_FILES_KEY] = [...kept, { turn_id: turnId, files }].slice(-MAX_KEPT_TURNS)
}

export function madeFilesByTurn(metadata: Readonly<Record<string, unknown>> | undefined): ReadonlyMap<string, readonly MadeFile[]> {
  const raw = metadata?.[MADE_FILES_KEY], byTurn = new Map<string, readonly MadeFile[]>()
  for (const entry of Array.isArray(raw) ? raw : []) {
    if (!isRecord(entry) || typeof entry.turn_id !== 'string') continue
    const files = readMadeFiles(entry.files)
    if (files.length) byTurn.set(entry.turn_id, files)
  }
  return byTurn
}
