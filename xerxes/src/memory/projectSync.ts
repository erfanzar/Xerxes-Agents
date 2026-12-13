// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash } from 'node:crypto'
import { constants } from 'node:fs'
import { lstat, mkdir, open, readdir, readFile, realpath } from 'node:fs/promises'
import { dirname, join, resolve } from 'node:path'
import { parseSkillMarkdown, skillInstructionsAreSafe } from '../extensions/skills.js'
import { containsCredential, scanContextContent } from '../security/promptScanner.js'
import type { LessonSharing } from './lessonSharing.js'
import { createRepoIdentityResolver, lessonGit, lessonGitRoot } from './repoIdentity.js'
import { atomicWriteFile, errorMessage, isMissing, isRecord } from './shared.js'

export const PROJECT_SYNC_PARTS = ['lessons', 'memory', 'skills'] as const
export type ProjectSyncPart = (typeof PROJECT_SYNC_PARTS)[number]

const MAX_MEMORY_FILE_BYTES = 256 * 1024, MAX_SKILL_FILE_BYTES = 512 * 1024, MAX_SKILL_BUNDLE_FILES = 64, MAX_FOLDER_FILES = 1000, MAX_DEPTH = 6
const SKILL_NAME = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/u, DIGEST = /^[0-9a-f]{64}$/u

export interface ProjectSyncSkipped { readonly path: string; readonly reason: string }
export interface ProjectMirrorResult { readonly exported: readonly string[]; readonly imported: readonly string[]; readonly merged: readonly string[]; readonly unchanged: number; readonly skipped: readonly ProjectSyncSkipped[] }
export interface ProjectSkillSyncResult extends ProjectMirrorResult { readonly published: readonly string[]; readonly available: readonly string[] }
export type ProjectLessonSync =
  | { readonly kind: 'synced'; readonly exported: number; readonly written: number; readonly applied: number; readonly retired: number; readonly skipped: readonly { readonly id: string; readonly reason: string }[] }
  | { readonly kind: 'preview'; readonly shareable: number }
  | { readonly kind: 'unavailable'; readonly error: string }
export interface ProjectSyncResult {
  readonly root: string; readonly repo: string; readonly dryRun: boolean; readonly lessons?: ProjectLessonSync
  readonly memory?: ProjectMirrorResult; readonly skills?: ProjectSkillSyncResult; readonly ignored: readonly string[]; readonly uncommitted?: readonly string[]
}
export interface ProjectSyncRequest { readonly parts?: readonly ProjectSyncPart[]; readonly publishSkills?: readonly string[]; readonly dryRun?: boolean }
export interface ProjectSyncOptions {
  readonly memoryDirectory: (workspace: string) => string; readonly skillsDirectory: string; readonly stateDirectory: string
  readonly sharing?: LessonSharing; readonly resolveRoot?: (workspace: string) => Promise<string | undefined>
  readonly resolveRepo?: (workspace: string) => Promise<string | undefined>; readonly learnedSkills?: (workspace: string) => Promise<readonly string[]>
  readonly trustSkill?: (path: string, content: string) => Promise<void>
}

export class ProjectSyncError extends Error {
  constructor(readonly code: 'no_repository' | 'invalid_request' | 'unsafe_path', message: string) { super(message); this.name = 'ProjectSyncError' }
}

interface SyncState { version: 1; files: Record<string, string> }
interface MirrorBuilder { exported: string[]; imported: string[]; merged: string[]; unchanged: number; skipped: ProjectSyncSkipped[] }
type Decision = { kind: 'same' } | { kind: 'export' } | { kind: 'import' } | { kind: 'merge'; text: string } | { kind: 'skip'; reason: string }

/** Synchronizes lessons, project agent memory, and published skills via `<git root>/.xerxes/`. */
export class ProjectSync {
  private queue: Promise<unknown> = Promise.resolve()
  private readonly defaultRepo = createRepoIdentityResolver()
  constructor(private readonly options: ProjectSyncOptions) {}

  sync(workspace: string, request: ProjectSyncRequest = {}): Promise<ProjectSyncResult> {
    const run = this.queue.then(() => this.run(workspace, request))
    this.queue = run.catch(() => {})
    return run
  }

  private async run(workspace: string, request: ProjectSyncRequest): Promise<ProjectSyncResult> {
    const parts = request.parts?.length ? [...new Set(request.parts)] : [...PROJECT_SYNC_PARTS]
    for (const p of parts) if (!PROJECT_SYNC_PARTS.includes(p)) throw new ProjectSyncError('invalid_request', `Unknown sync part '${String(p)}'; use lessons, memory or skills.`)
    const dryRun = request.dryRun === true, cwd = resolve(workspace), canonical = await realpath(cwd)
    const root = await (this.options.resolveRoot ?? lessonGitRoot)(canonical), repo = await (this.options.resolveRepo ?? this.defaultRepo)(canonical)
    if (!root || !repo) throw new ProjectSyncError('no_repository', 'This folder is not in a Git repository with an identity (an origin URL or a first commit), so project sync is unavailable.')
    const statePath = join(this.options.stateDirectory, `${sha256(`${root}\0${resolve(this.options.memoryDirectory(cwd))}`).slice(0, 24)}.json`)
    const state = await loadState(statePath)
    const lessons = parts.includes('lessons') ? await this.syncLessons(cwd, dryRun) : undefined
    const memory = parts.includes('memory') ? await this.syncMemory(root, cwd, state, dryRun) : undefined
    const skills = parts.includes('skills') ? await this.syncSkills(root, cwd, state, request.publishSkills ?? [], dryRun) : undefined
    if (!dryRun) await saveState(statePath, state)
    const ignored: string[] = []
    for (const part of parts) { const f = `.xerxes/${part}/`; if ((await lessonGit(root, ['check-ignore', '--quiet', f]))?.code === 0) ignored.push(f) }
    const uncommitted = await uncommittedFolders(root, parts)
    return { root, repo, dryRun, ignored, ...(uncommitted ? { uncommitted } : {}), ...(lessons ? { lessons } : {}), ...(memory ? { memory } : {}), ...(skills ? { skills } : {}) }
  }

  private async syncLessons(ws: string, dryRun: boolean): Promise<ProjectLessonSync> {
    if (!this.options.sharing) return { kind: 'unavailable', error: 'Lesson sharing is not configured by this daemon host.' }
    try {
      if (dryRun) return { kind: 'preview', shareable: (await this.options.sharing.snapshot(ws, { markShared: false })).lessons.length }
      const r = await this.options.sharing.share(ws)
      return { kind: 'synced', exported: r.exported, written: r.written, applied: r.applied, retired: r.retired, skipped: r.skipped }
    } catch (e) { return { kind: 'unavailable', error: errorMessage(e) } }
  }

  private async syncMemory(root: string, cwd: string, state: SyncState, dryRun: boolean): Promise<ProjectMirrorResult> {
    const localDir = resolve(this.options.memoryDirectory(cwd)), repoDir = await repoFolder(root, 'memory'), out = mirror()
    const isMem = (rel: string) => rel.endsWith('.md') && !rel.startsWith('journal/')
    const local = await listFiles(localDir, isMem, MAX_FOLDER_FILES, true), remote = await listFiles(repoDir, isMem, MAX_FOLDER_FILES, false)
    if (local.truncated || remote.truncated) out.skipped.push({ path: 'memory', reason: `more than ${MAX_FOLDER_FILES} files; the rest were not synced` })
    for (const rel of [...new Set([...local.files, ...remote.files])].sort()) {
      const key = `memory/${rel}`
      try {
        const mine = await readBounded(join(localDir, ...rel.split('/')), MAX_MEMORY_FILE_BYTES)
        const theirs = await readBounded(join(repoDir, ...rel.split('/')), MAX_MEMORY_FILE_BYTES)
        const d = decide(mine, theirs, state.files[key], true)
        if (d.kind === 'same') { out.unchanged++; if (!dryRun) state.files[key] = sha256(mine!) }
        else if (d.kind === 'skip') out.skipped.push({ path: key, reason: d.reason })
        else if (d.kind === 'export') {
          if (containsCredential(mine!.toString('utf8'))) out.skipped.push({ path: key, reason: 'contains a credential pattern; not exported' })
          else { if (!dryRun) { await writeInside(repoDir, rel, mine!, 0o644, true); state.files[key] = sha256(mine!) } out.exported.push(key) }
        } else if (d.kind === 'import') {
          const refused = importRefusal(theirs!.toString('utf8'), rel)
          if (refused) out.skipped.push({ path: key, reason: refused })
          else { if (!dryRun) { await writeInside(localDir, rel, theirs!, 0o600, false); state.files[key] = sha256(theirs!) } out.imported.push(key) }
        } else {
          const refused = importRefusal(theirs!.toString('utf8'), rel) ?? (containsCredential(d.text) ? 'contains a credential pattern; not merged' : undefined)
          if (refused) out.skipped.push({ path: key, reason: refused })
          else {
            const buf = Buffer.from(d.text, 'utf8')
            if (!dryRun) { await writeInside(localDir, rel, buf, 0o600, false); await writeInside(repoDir, rel, buf, 0o644, true); state.files[key] = sha256(buf) }
            out.merged.push(key)
          }
        }
      } catch (e) { out.skipped.push({ path: key, reason: errorMessage(e) }) }
    }
    return out
  }

  private async syncSkills(root: string, cwd: string, state: SyncState, publish: readonly string[], dryRun: boolean): Promise<ProjectSkillSyncResult> {
    const repoSkills = await repoFolder(root, 'skills'), out = { ...mirror(), published: [] as string[] }, names = new Set<string>()
    for (const name of publish) {
      if (!SKILL_NAME.test(name)) throw new ProjectSyncError('invalid_request', `'${name}' is not a valid skill name.`)
      if (!await isRegularFile(join(this.options.skillsDirectory, name, 'SKILL.md'))) throw new ProjectSyncError('invalid_request', `No skill named '${name}' in ${this.options.skillsDirectory}.`)
      names.add(name)
    }
    for (const name of await this.options.learnedSkills?.(cwd) ?? []) if (SKILL_NAME.test(name) && await isRegularFile(join(this.options.skillsDirectory, name, 'SKILL.md'))) names.add(name)
    for (const key of Object.keys(state.files)) { const m = /^skills\/([^/]+)\//u.exec(key); if (m) names.add(m[1]!) }
    for (const name of [...names].sort()) await this.syncSkill(name, repoSkills, state, out, dryRun)
    return { ...out, available: await projectSkillNames(repoSkills) }
  }

  private async syncSkill(name: string, repoSkills: string, state: SyncState, out: MirrorBuilder & { published: string[] }, dryRun: boolean): Promise<void> {
    const label = `skills/${name}`, prefix = `${label}/`, localDir = join(this.options.skillsDirectory, name), repoDir = join(repoSkills, name)
    try {
      const local = await listFiles(localDir, () => true, MAX_SKILL_BUNDLE_FILES, true)
      if (!local.files.includes('SKILL.md')) { out.skipped.push({ path: label, reason: 'no SKILL.md on this machine; the project copy is left as is' }); return }
      if (local.truncated) { out.skipped.push({ path: label, reason: `more than ${MAX_SKILL_BUNDLE_FILES} files; not published` }); return }
      const remote = await listFiles(repoDir, () => true, MAX_SKILL_BUNDLE_FILES, false)
      const exports: { rel: string; data: Buffer }[] = [], same: { rel: string; data: Buffer }[] = []
      for (const rel of [...new Set([...local.files, ...remote.files])].sort()) {
        const path = join(...rel.split('/')), mine = await readBounded(join(localDir, path), MAX_SKILL_FILE_BYTES)
        const theirs = await readBounded(join(repoDir, path), MAX_SKILL_FILE_BYTES), base = state.files[prefix + rel], d = decide(mine, theirs, base, false)
        if (d.kind === 'same') same.push({ rel, data: mine! })
        else if (d.kind === 'export') exports.push({ rel, data: mine! })
        else if ((d.kind === 'import' && mine === undefined && base === undefined) || (d.kind === 'skip' && mine === undefined)) continue
        else {
          out.skipped.push({ path: label, reason: d.kind === 'import'
            ? `the project copy of ${rel} changed on another machine and already takes precedence here; copy it into ${localDir} to keep both in step`
            : `${rel} changed on this machine and in the project; resolve by hand` })
          return
        }
      }
      const skillText = (exports.find(f => f.rel === 'SKILL.md') ?? same.find(f => f.rel === 'SKILL.md'))?.data.toString('utf8')
      if (skillText === undefined) { out.skipped.push({ path: label, reason: 'SKILL.md is unreadable' }); return }
      if (!skillInstructionsAreSafe(parseSkillMarkdown(skillText, join(localDir, 'SKILL.md')))) { out.skipped.push({ path: label, reason: 'instructions were flagged by the prompt-injection scanner; not published' }); return }
      const leak = exports.find(f => containsCredential(f.data.toString('utf8')))
      if (leak) { out.skipped.push({ path: label, reason: `${leak.rel} contains a credential pattern; not published` }); return }
      if (!exports.length) { out.unchanged++; if (!dryRun) for (const f of same) state.files[prefix + f.rel] = sha256(f.data); return }
      exports.sort((a, b) => Number(a.rel === 'SKILL.md') - Number(b.rel === 'SKILL.md'))
      if (!dryRun) {
        for (const f of exports) await writeInside(repoDir, f.rel, f.data, 0o644, true, repoSkills)
        for (const f of [...exports, ...same]) state.files[prefix + f.rel] = sha256(f.data)
        await this.options.trustSkill?.(join(repoDir, 'SKILL.md'), skillText)
      }
      out.exported.push(...exports.map(f => prefix + f.rel)); out.published.push(name)
    } catch (e) { out.skipped.push({ path: label, reason: errorMessage(e) }) }
  }
}

export function renderProjectSync(result: ProjectSyncResult): string {
  const lines = [`${result.dryRun ? 'Project sync preview (nothing written)' : 'Project sync'} · ${result.root}`], l = result.lessons, verb = result.dryRun ? 'would be ' : ''
  if (l?.kind === 'synced') {
    lines.push(`Lessons: ${l.exported} in .xerxes/lessons (${l.written} new or changed), ${l.applied} imported, ${l.retired} retired, ${l.skipped.length} skipped.`)
    const groups = new Map<string, string[]>()
    for (const row of l.skipped) (groups.get(row.reason) ?? (groups.set(row.reason, []), groups.get(row.reason)!)).push(row.id)
    for (const [r, ids] of groups) {
      const desc = r === 'conflict' ? 'same id as a lesson on this machine but different content; neither copy was changed' : r === 'repo_mismatch' ? 'belongs to a different repository' : r === 'scanner_modified' ? 'the prompt-injection scanner flagged its text' : r
      lines.push(`  ${ids.length} skipped: ${desc} (${ids.slice(0, 3).join(', ')}${ids.length > 3 ? `, … ${ids.length - 3} more` : ''})`)
    }
  } else if (l?.kind === 'preview') lines.push(`Lessons: ${l.shareable} approved lesson(s) would be shared.`)
  else if (l) lines.push(`Lessons: unavailable — ${l.error}`)
  if (result.memory) {
    const m = result.memory
    lines.push(`Memory: ${m.exported.length} ${verb}exported, ${m.imported.length} ${verb}imported, ${m.merged.length} ${verb}merged, ${m.unchanged} unchanged.`, ...[...m.exported, ...m.imported, ...m.merged].slice(0, 20).map(p => `  ${p}`))
  }
  if (result.skills) {
    const s = result.skills
    lines.push(`Skills: ${s.published.length ? `${verb}published ${s.published.join(', ')}` : 'nothing new to publish'}; ${s.unchanged} unchanged.`)
    if (s.available.length) lines.push(`  In this project: ${s.available.join(', ')}. They load on every machine; /skills trust <name> lets one run commands there.`)
  }
  const skipped = [...result.memory?.skipped ?? [], ...result.skills?.skipped ?? []]
  if (skipped.length) { lines.push('Skipped:', ...skipped.slice(0, 20).map(r => `  ${r.path}: ${r.reason}`)); if (skipped.length > 20) lines.push(`  … ${skipped.length - 20} more`) }
  if (result.ignored.length) lines.push(`Warning: Git ignores ${result.ignored.join(', ')}, so it would never be committed.`, 'If .gitignore ignores all of .xerxes/, replace that line with `.xerxes/*` followed by `!.xerxes/lessons/`, `!.xerxes/memory/` and `!.xerxes/skills/`.')
  if (!result.dryRun) {
    const changed = result.uncommitted ?? [
      ...(l?.kind === 'synced' && l.written > 0 ? ['.xerxes/lessons'] : []),
      ...(result.memory && (result.memory.exported.length || result.memory.merged.length) ? ['.xerxes/memory'] : []),
      ...(result.skills && result.skills.exported.length ? ['.xerxes/skills'] : []),
    ]
    lines.push(changed.length ? `Uncommitted changes in ${changed.join(', ')}: commit them; on another machine, pull and Xerxes loads them on the next message.`
      : result.uncommitted ? 'Everything in the synced .xerxes folders is already committed.' : 'Nothing new was written to the project folder, so there is nothing to commit.')
  }
  return lines.join('\n')
}

export function unionBlocks(local: string, repo: string): string | undefined {
  if (/^---\r?\n/u.test(local) || /^---\r?\n/u.test(repo)) return undefined
  const blocks = (t: string) => t.split(/\r?\n[ \t]*\r?\n/u).map(b => b.trim()).filter(Boolean)
  const mine = blocks(local), seen = new Set(mine)
  return `${[...mine, ...blocks(repo).filter(b => !seen.has(b))].join('\n\n')}\n`
}

async function uncommittedFolders(root: string, parts: readonly ProjectSyncPart[]): Promise<string[] | undefined> {
  const folders = parts.map(p => `.xerxes/${p}`), st = await lessonGit(root, ['status', '--porcelain', '--untracked-files=normal', '--', ...folders])
  if (!st || st.code !== 0) return undefined
  const lines = st.text.split('\n').filter(Boolean)
  return folders.filter(f => lines.some(line => line.slice(3).replace(/^"/u, '').startsWith(`${f}/`) || line.includes(` -> ${f}/`)))
}
function mirror(): MirrorBuilder { return { exported: [], imported: [], merged: [], unchanged: 0, skipped: [] } }
function decide(local: Buffer | undefined, repo: Buffer | undefined, base: string | undefined, mergeable: boolean): Decision {
  const mine = local === undefined ? undefined : sha256(local), theirs = repo === undefined ? undefined : sha256(repo)
  if (mine === theirs) return { kind: 'same' }
  if (mine === undefined) return theirs === base ? { kind: 'skip', reason: 'deleted on this machine; not restored' } : { kind: 'import' }
  if (theirs === undefined) return mine === base ? { kind: 'skip', reason: 'deleted from the project folder; not restored' } : { kind: 'export' }
  if (mine === base) return { kind: 'import' }
  if (theirs === base) return { kind: 'export' }
  if (mergeable) { const text = unionBlocks(local!.toString('utf8'), repo!.toString('utf8')); if (text !== undefined) return { kind: 'merge', text } }
  return { kind: 'skip', reason: 'changed on this machine and in the project folder; resolve by hand' }
}
function importRefusal(text: string, rel: string): string | undefined {
  if (text.includes('\0')) return 'not a text file; not imported'
  if (scanContextContent(text, rel) !== text) return 'flagged by the prompt-injection scanner; not imported'
  return containsCredential(text) ? 'contains a credential pattern; not imported' : undefined
}
async function repoFolder(root: string, part: string): Promise<string> {
  const path = join(root, '.xerxes', part)
  for (const c of [join(root, '.xerxes'), path]) {
    try { if (await realpath(c) !== c) throw new ProjectSyncError('unsafe_path', `${c} must be a real directory inside the repository, not a symlink.`) } catch (e) { if (!isMissing(e)) throw e }
  }
  return path
}
async function listFiles(dir: string, accept: (rel: string) => boolean, limit: number, allowLinkedRoot: boolean): Promise<{ files: string[]; truncated: boolean }> {
  const files: string[] = []; let truncated = false
  try { if ((await lstat(dir)).isSymbolicLink() && !allowLinkedRoot) throw new ProjectSyncError('unsafe_path', `${dir} is a symlink; refusing to follow it.`) } catch (e) { if (isMissing(e)) return { files, truncated }; throw e }
  const walk = async (cur: string, prefix: string, depth: number): Promise<void> => {
    for (const e of (await readdir(cur, { withFileTypes: true })).sort((a, b) => a.name.localeCompare(b.name))) {
      if (truncated || e.name.startsWith('.')) continue
      const rel = prefix ? `${prefix}/${e.name}` : e.name
      if (e.isDirectory()) { if (depth < MAX_DEPTH) await walk(join(cur, e.name), rel, depth + 1); continue }
      if (!e.isFile() || !accept(rel)) continue
      if (files.length >= limit) { truncated = true; return }
      files.push(rel)
    }
  }
  await walk(dir, '', 0); return { files, truncated }
}
async function readBounded(path: string, max: number): Promise<Buffer | undefined> {
  let h
  try { h = await open(path, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK) } catch (e) { if (isMissing(e)) return undefined; throw e }
  try {
    const info = await h.stat()
    if (!info.isFile()) throw new Error('not a regular file')
    if (info.size > max) throw new Error(`larger than ${max} bytes`)
    const data = await h.readFile()
    if (data.byteLength > max) throw new Error(`larger than ${max} bytes`)
    return data
  } finally { await h.close() }
}
async function writeInside(base: string, rel: string, data: Uint8Array, mode: number, strict: boolean, anchor = base): Promise<void> {
  const segs = rel.split('/')
  if (segs.some(s => !s || s === '.' || s === '..')) throw new ProjectSyncError('unsafe_path', `Invalid relative path ${rel}.`)
  const target = join(base, ...segs), dir = dirname(target)
  await mkdir(dir, { recursive: true, mode: strict ? 0o755 : 0o700 })
  if (strict && await realpath(anchor) !== anchor) throw new ProjectSyncError('unsafe_path', `${anchor} must be a real directory inside the repository.`)
  if (await realpath(dir) !== join(await realpath(base), ...segs.slice(0, -1))) throw new ProjectSyncError('unsafe_path', `Refusing to write through a symlinked directory: ${dir}`)
  try { if (!(await lstat(target)).isFile()) throw new ProjectSyncError('unsafe_path', `${target} is not a regular file; not replaced.`) } catch (e) { if (!isMissing(e)) throw e }
  await atomicWriteFile(target, data, { ensureDir: false, mode, sync: true, prefix: '.xerxes-sync-' })
}
async function projectSkillNames(dir: string): Promise<string[]> {
  try {
    const names: string[] = []
    for (const e of await readdir(dir, { withFileTypes: true })) if (e.isDirectory() && !e.name.startsWith('.') && await isRegularFile(join(dir, e.name, 'SKILL.md'))) names.push(e.name)
    return names.sort()
  } catch (e) { if (isMissing(e)) return []; throw e }
}
async function isRegularFile(p: string): Promise<boolean> { try { return (await lstat(p)).isFile() } catch (e) { if (isMissing(e)) return false; throw e } }
async function loadState(path: string): Promise<SyncState> {
  let text: string
  try { text = await readFile(path, 'utf8') } catch (e) { if (isMissing(e)) return { version: 1, files: {} }; throw e }
  let v: unknown; try { v = JSON.parse(text) } catch { v = undefined }
  if (!isRecord(v) || v.version !== 1 || !isRecord(v.files) || Object.values(v.files).some(h => typeof h !== 'string' || !DIGEST.test(h))) {
    throw new ProjectSyncError('invalid_request', `Project sync state ${path} is invalid; move it aside to start over.`)
  }
  return { version: 1, files: { ...(v.files as Record<string, string>) } }
}
async function saveState(path: string, state: SyncState): Promise<void> {
  const sorted = Object.fromEntries(Object.entries(state.files).sort(([a], [b]) => a.localeCompare(b)))
  await atomicWriteFile(path, `${JSON.stringify({ version: 1, files: sorted }, null, 2)}\n`, { mkdirMode: 0o700, mode: 0o600, sync: true })
}
function sha256(data: string | Uint8Array): string { return createHash('sha256').update(data).digest('hex') }
