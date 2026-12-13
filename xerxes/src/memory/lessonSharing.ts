// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { lstat, mkdir, readdir, realpath } from 'node:fs/promises'
import { hostname } from 'node:os'
import { dirname, join } from 'node:path'
import { scanContextContent } from '../security/promptScanner.js'
import type { JsonObject } from '../types/toolCalls.js'
import { GovernedMemoryStore, type MemoryHistoryRecord } from './governedMemoryStore.js'
import { canonicalWorkspace, lessonProvenance, LessonStore, storedEvidence } from './lessons.js'
import { atomicLessonWrite, isMissingLessonFile, LessonSharingSettings, readLessonFile } from './lessonSharingFiles.js'
import { lessonGit, lessonGitRoot } from './repoIdentity.js'
import { compareStrings, errorMessage } from './shared.js'
import { mergeSharedLesson, parseSharedLessonWire, SHARED_LESSON_ID_PATTERN, SHARED_LESSON_LIMITS, type SharedLessonWire } from './sharedLessonWire.js'

export interface LessonSyncResult { readonly applied: number; readonly retired: number; readonly skipped: readonly { readonly id: string; readonly reason: string }[] }
export interface LessonFolderSyncResult extends LessonSyncResult { readonly repo: string | null; readonly exported: number; readonly written: number; readonly enabled: boolean }
export class LessonSyncError extends Error {
  constructor(readonly code: 'disabled' | 'repo_mismatch' | 'invalid_request', message: string) { super(message); this.name = 'LessonSyncError' }
}
interface SharingOptions {
  readonly memory: GovernedMemoryStore; readonly lessons: LessonStore; readonly report?: (message: string) => void
  readonly settingsPath?: string; readonly resolveRoot?: (workspace: string) => Promise<string | undefined>
  readonly hostname?: () => string; readonly preTurnDeadlineMs?: number
}

const LEGACY_EVIDENCE_CHARS = 1000

/** Serializes lesson imports, stable export metadata, and local trust settings. */
export class LessonSharing {
  private queue: Promise<unknown> = Promise.resolve()
  private pending = 0
  private readonly settings: LessonSharingSettings
  private readonly synced = new Map<string, { at: number; signature: string }>()
  private revision = 0
  private readonly unsubscribe: () => void

  constructor(private readonly options: SharingOptions) {
    this.settings = new LessonSharingSettings(options.settingsPath ?? join(dirname(options.memory.logPath), 'lesson-sharing.json'))
    this.unsubscribe = options.lessons.subscribe(async ws => {
      this.revision++
      if (disabled()) return
      try { await this.serial(async () => { await this.exportFolder(ws) }) } catch (e) { this.report(`Lesson export failed: ${errorMessage(e)}`) }
    })
  }

  close(): void { this.unsubscribe(); this.synced.clear() }
  private report(text: string): void { (this.options.report ?? console.error)(text) }
  private assertEnabled(): void { if (disabled()) throw new LessonSyncError('disabled', 'Lesson sharing is disabled by XERXES_LESSON_SYNC=off.') }
  private serial<T>(work: () => Promise<T>): Promise<T> {
    this.pending++
    const res = this.queue.then(work).finally(() => { this.pending-- })
    this.queue = res.catch(() => {})
    return res
  }

  async repoForWorkspace(ws: string): Promise<string | undefined> { this.assertEnabled(); return this.options.lessons.repoForWorkspace(await canonicalWorkspace(ws)) }
  async snapshot(ws: string, options: { readonly markShared?: boolean } = {}): Promise<{ repo: string | null; lessons: SharedLessonWire[] }> {
    this.assertEnabled(); return this.serial(() => this.snapshotRecords(ws, options.markShared !== false))
  }
  async markShared(lessons: readonly SharedLessonWire[]): Promise<void> {
    await this.serial(async () => {
      const records = (await this.options.memory.loadHistory()).records
      for (const w of lessons) {
        const rec = records.get(w.id)
        if (w.status === 'active' && rec && !sensitive(rec) && rec.payload?.shared_once !== true) await this.options.memory.updatePayload(w.id, { shared_once: true })
      }
    })
  }
  async apply(ws: string, input: readonly unknown[], source: 'repo' | 'hub'): Promise<LessonSyncResult> {
    this.assertEnabled()
    const root = await canonicalWorkspace(ws)
    const res = await this.serial(async () => source === 'repo' && !await this.optedIn(root) ? { applied: 0, retired: 0, skipped: [] } : this.applyBatch(root, input, source))
    if (res.applied || res.retired) await this.options.lessons.notifySharedChange(root)
    return res
  }
  async optIn(ws: string): Promise<void> {
    const repo = await this.repoForWorkspace(ws)
    if (!repo) throw new LessonSyncError('repo_mismatch', 'This workspace has no Git repository identity; lesson sharing is unavailable.')
    await this.settings.enable(repo)
  }
  async sync(ws: string): Promise<LessonFolderSyncResult> { await this.optIn(ws); return this.syncRepoFolder(ws, { force: true }) }

  async share(ws: string): Promise<LessonFolderSyncResult & { ignored: boolean }> {
    this.assertEnabled()
    const root = await this.root(ws)
    if (!root) throw new LessonSyncError('repo_mismatch', 'No Git toplevel; lesson sharing is unavailable.')
    const dir = join(root, '.xerxes')
    await mkdir(dir, { recursive: true })
    if (await realpath(dir) !== dir) throw new Error('Lesson folder must be inside the real workspace, not a symlinked .xerxes directory.')
    await mkdir(join(dir, 'lessons'), { recursive: true })
    await this.optIn(root)
    const result = await this.syncRepoFolder(root, { force: true })
    return { ...result, ignored: (await lessonGit(root, ['check-ignore', '--quiet', '.xerxes/lessons/']))?.code === 0 }
  }

  async syncBeforeTurn(ws: string, signal: AbortSignal): Promise<void> {
    if (disabled() || this.pending || signal.aborted) return
    const work = this.syncRepoFolder(ws, { signal }).catch(e => { if (!disabled() && !signal.aborted) this.report(`Lesson repository sync failed: ${errorMessage(e)}`) })
    let timer: ReturnType<typeof setTimeout> | undefined, onAbort: (() => void) | undefined
    const wait = new Promise<void>(resolve => {
      timer = setTimeout(resolve, this.options.preTurnDeadlineMs ?? 1500); timer.unref?.()
      onAbort = () => resolve(); signal.addEventListener('abort', onAbort, { once: true })
      if (signal.aborted) resolve()
    })
    try { await Promise.race([work, wait]) } finally { clearTimeout(timer); if (onAbort) signal.removeEventListener('abort', onAbort) }
  }

  async syncRepoFolder(ws: string, options: { readonly force?: boolean; readonly signal?: AbortSignal } = {}): Promise<LessonFolderSyncResult> {
    if (disabled()) return emptyResult(null, false)
    const result = await this.serial(async () => {
      const sig = options.signal; sig?.throwIfAborted()
      const repo = await this.repoForWorkspace(ws)
      if (!repo) return emptyResult(null, false)
      const optedIn = await this.settings.enabled(repo), root = await this.root(ws); sig?.throwIfAborted()
      if (!root) return emptyResult(repo, false)
      const folder = await this.folder(root), empty = emptyResult(repo, optedIn && folder !== undefined)
      if (!folder) return empty
      const all = (await readdir(folder)).filter(n => n.endsWith('.json')).sort(), entries = all.slice(0, SHARED_LESSON_LIMITS.listLessons)
      const signature = JSON.stringify([this.revision, all.length, await Promise.all(entries.map(async n => { const s = await lstat(join(folder, n)); return [n, s.mtimeMs, s.size] }))])
      const prior = this.synced.get(root)
      if (!options.force && prior && Date.now() - prior.at < 30_000 && prior.signature === signature) return empty
      const values: unknown[] = [], skipped: { id: string; reason: string }[] = []
      if (all.length > entries.length) skipped.push({ id: '(folder)', reason: 'folder file limit exceeded (at most 1000 JSON files are read)' })
      for (const name of entries) {
        sig?.throwIfAborted()
        try {
          const parsed = parseSharedLessonWire(JSON.parse(await readLessonFile(join(folder, name))))
          if (!parsed.ok) skipped.push({ id: name, reason: parsed.error })
          else if (name !== `${parsed.lesson.id}.json`) skipped.push({ id: name, reason: 'filename does not match lesson id' })
          else values.push(parsed.lesson)
        } catch (err) { skipped.push({ id: name, reason: errorMessage(err) }) }
      }
      sig?.throwIfAborted()
      const imported = await this.applyBatch(root, values, 'repo', sig)
      const exported = optedIn ? await this.exportFolder(root, sig) : { exported: 0, written: 0 }
      this.synced.delete(root); this.synced.set(root, { at: Date.now(), signature })
      if (this.synced.size > 256) { const oldest = this.synced.keys().next(); if (!oldest.done) this.synced.delete(oldest.value) }
      return { ...empty, ...imported, ...exported, skipped: [...skipped, ...imported.skipped] }
    })
    if (result.applied || result.retired) await this.options.lessons.notifySharedChange(ws)
    for (const row of result.skipped) this.report(`Lesson file ${row.id} skipped: ${row.reason}`)
    return result
  }

  private async snapshotRecords(ws: string, markShared: boolean, persist = markShared): Promise<{ repo: string | null; lessons: SharedLessonWire[] }> {
    const repo = await this.repoForWorkspace(ws)
    if (!repo) return { repo: null, lessons: [] }
    const adopted = await this.adoptLegacyLessons(repo, persist), lessons: SharedLessonWire[] = []
    for (const stored of (await this.options.memory.loadHistory()).records.values()) {
      const rec: MemoryHistoryRecord = adopted.has(stored.id) && stored.payload?.repo === undefined ? { ...stored, payload: { ...stored.payload, repo } } : stored
      if (rec.payload?.repo !== repo || rec.payload.kind !== 'lesson' || sensitive(rec)) continue
      if (isRetired(rec, this.options.memory.now()) ? !wasShared(rec) : rec.reviewStatus !== 'approved') continue
      const wire = await this.wire(rec, persist)
      if (!wire) continue
      lessons.push(wire)
      if (markShared && wire.status === 'active' && rec.payload.shared_once !== true) await this.options.memory.updatePayload(rec.id, { shared_once: true })
    }
    return { repo, lessons: lessons.sort((a, b) => compareStrings(a.id, b.id)) }
  }

  private async adoptLegacyLessons(repo: string, write: boolean): Promise<Set<string>> {
    const adopted = new Set<string>(), keys = new Map<string, string | undefined>()
    for (const rec of (await this.options.memory.loadHistory()).records.values()) {
      const p = rec.payload
      if (p?.kind !== 'lesson' || typeof p.repo === 'string' || typeof p.workspace !== 'string' || sensitive(rec)) continue
      if (!keys.has(p.workspace)) { try { keys.set(p.workspace, await this.options.lessons.repoForWorkspace(p.workspace)) } catch { keys.set(p.workspace, undefined) } }
      if (keys.get(p.workspace) !== repo) continue
      adopted.add(rec.id)
      if (write) await this.options.memory.updatePayload(rec.id, { repo })
    }
    return adopted
  }

  private async wire(rec: MemoryHistoryRecord, write = true): Promise<SharedLessonWire | undefined> {
    const ret = parseSharedLessonWire(rec.expiredPayload?.shared)
    if (ret.ok) return ret.lesson
    const frozen = parseSharedLessonWire(rec.payload?.shared)
    let orig: SharedLessonWire
    if (frozen.ok) orig = frozen.lesson
    else {
      const ev = storedEvidence(rec.payload?.evidence)
      if (!ev) { this.report(`Lesson ${rec.id} cannot be shared: invalid evidence`); return undefined }
      const host = typeof rec.payload?.origin_host === 'string' ? rec.payload.origin_host : (this.options.hostname ?? hostname)(), iso = new Date(rec.createdAt).toISOString()
      const parsed = parseSharedLessonWire({
        id: rec.id, repo: rec.payload?.repo, status: 'active', cue: rec.payload?.cue, lesson: rec.content, confidence: rec.payload?.confidence,
        evidence: lessonProvenance(ev).slice(0, SHARED_LESSON_LIMITS.evidence), supersedes: ancestry(rec), origin: { host, agent_id: rec.agentId }, recorded_at: iso, updated_at: iso,
      })
      if (!parsed.ok) { this.report(`Lesson ${rec.id} cannot be shared: ${parsed.error}`); return undefined }
      orig = parsed.lesson
      if (write) await this.options.memory.updatePayload(rec.id, { origin_host: host, shared: jsonWire(orig) })
    }
    if (!isRetired(rec, this.options.memory.now()) || orig.status === 'retired') return orig
    const at = rec.expiredAt ?? (rec.expiresAt !== undefined && rec.expiresAt <= this.options.memory.now() ? rec.expiresAt : rec.reviewedAt) ?? rec.createdAt
    return { ...orig, status: 'retired', updated_at: new Date(at).toISOString(), retired_reason: (rec.expiredReason ?? rec.reviewReason ?? 'retired locally').slice(0, SHARED_LESSON_LIMITS.reason) }
  }

  private async applyBatch(ws: string, input: readonly unknown[], source: 'repo' | 'hub', signal?: AbortSignal): Promise<LessonSyncResult> {
    this.assertEnabled()
    const repo = await this.repoForWorkspace(ws)
    if (!repo) throw new LessonSyncError('repo_mismatch', 'This workspace has no Git repository identity; lesson sharing is unavailable.')
    let applied = 0, countRetired = 0
    const skipped: { id: string; reason: string }[] = []
    await this.adoptLegacyLessons(repo, true)
    const records = new Map((await this.options.memory.loadHistory()).records)
    for (const value of input) {
      signal?.throwIfAborted()
      const parsed = parseSharedLessonWire(value), id = typeof value === 'object' && value !== null && 'id' in value && typeof value.id === 'string' ? value.id : '(invalid)'
      if (!parsed.ok) { skipped.push({ id, reason: parsed.error }); continue }
      const inc = parsed.lesson
      if (inc.repo !== repo) { skipped.push({ id, reason: 'repo_mismatch' }); continue }
      const cur = records.get(id)
      let curWire: SharedLessonWire | undefined, freezeLegacy = false
      if (cur) {
        if (!parseSharedLessonWire(cur.payload?.shared).ok && matchesRecord(cur, inc)) { freezeLegacy = true; curWire = inc }
        else curWire = cur.payload?.kind === 'lesson' ? await this.wire(cur) : undefined
        if (!curWire || immutable(curWire) !== immutable(inc)) { skipped.push({ id, reason: 'conflict' }); continue }
      }
      if (!(cur && inc.status === 'retired') && scanned(inc)) { skipped.push({ id, reason: 'scanner_modified' }); continue }
      if (freezeLegacy && cur) {
        const patch = { origin_host: inc.origin.host, shared: jsonWire(inc), shared_once: true }
        await this.options.memory.updatePayload(id, patch); records.set(id, { ...cur, payload: { ...cur.payload, ...patch } })
      }
      if (cur) {
        if (isRetired(cur, this.options.memory.now())) { if (inc.status !== 'retired' || !curWire || inc.updated_at >= curWire.updated_at) continue }
        else if (inc.status === 'active') {
          const stored = parseSharedLessonWire(cur.payload?.shared)
          if (cur.reviewStatus === 'pending' && cur.reviewedAt === undefined && stored.ok && stored.lesson.status === 'active' && storedEvidence(cur.payload?.evidence)?.kind === 'shared') {
            await this.options.memory.review(id, 'approved', `Automatically approved lesson shared via ${source}`)
            records.set(id, { ...cur, reviewStatus: 'approved', everApproved: true, reviewedAt: this.options.memory.now() }); applied++
          }
          continue
        }
      } else {
        await this.options.memory.record({
          id, content: inc.lesson, source: 'lesson', agentId: inc.origin.agent_id,
          payload: { kind: 'lesson', version: 1, cue: inc.cue, confidence: inc.confidence, workspace: ws, repo, origin_host: inc.origin.host,
            evidence: { kind: 'shared', host: inc.origin.host, source, summary: inc.evidence }, supersedes: [...inc.supersedes], shared: jsonWire(inc), shared_once: true },
        })
        if (inc.status === 'active') { await this.options.memory.review(id, 'approved', `Automatically approved lesson shared via ${source}`); applied++ }
      }
      if (inc.status === 'retired') {
        await this.options.memory.expire(id, `retired on ${inc.origin.host}: ${inc.retired_reason ?? 'retired'}`, { at: Date.parse(inc.updated_at), payload: { shared: jsonWire(inc) } })
        countRetired++
      }
      const saved = (await this.options.memory.loadHistory()).records.get(id)
      if (saved) records.set(id, saved)
    }
    return { applied, retired: countRetired, skipped }
  }

  private async optedIn(ws: string): Promise<boolean> { const r = await this.repoForWorkspace(ws); return r !== undefined && await this.settings.enabled(r) }
  private async root(ws: string): Promise<string | undefined> { return (this.options.resolveRoot ?? lessonGitRoot)(await canonicalWorkspace(ws)) }
  private async folder(root: string): Promise<string | undefined> {
    const p = join(root, '.xerxes', 'lessons')
    try { if (await realpath(p) !== p || !(await lstat(p)).isDirectory()) throw new Error('Lesson folder must be a real directory inside the workspace.'); return p }
    catch (e) { if (isMissingLessonFile(e)) return undefined; throw e }
  }

  private async exportFolder(ws: string, signal?: AbortSignal): Promise<{ exported: number; written: number }> {
    this.assertEnabled()
    if (!await this.optedIn(ws)) return { exported: 0, written: 0 }
    const root = await this.root(ws), folder = root ? await this.folder(root) : undefined
    if (!root || !folder) return { exported: 0, written: 0 }
    const repo = await this.repoForWorkspace(root)
    for (const rec of (await this.options.memory.loadHistory()).records.values()) {
      signal?.throwIfAborted()
      if (!SHARED_LESSON_ID_PATTERN.test(rec.id) || rec.payload?.kind !== 'lesson' || rec.payload.repo !== repo || parseSharedLessonWire(rec.payload?.shared).ok || sensitive(rec)) continue
      try {
        const parsed = parseSharedLessonWire(JSON.parse(await readLessonFile(join(folder, `${rec.id}.json`))))
        if (parsed.ok && matchesRecord(rec, parsed.lesson)) await this.options.memory.updatePayload(rec.id, { shared: jsonWire(parsed.lesson), shared_once: true, origin_host: parsed.lesson.origin.host })
      } catch (e) { if (!isMissingLessonFile(e)) this.report(`Lesson ${rec.id} existing file skipped: ${errorMessage(e)}`) }
    }
    let written = 0, exported = 0
    for (const lesson of (await this.snapshotRecords(root, false, true)).lessons.slice(0, SHARED_LESSON_LIMITS.listLessons)) {
      signal?.throwIfAborted()
      const path = join(folder, `${lesson.id}.json`), text = `${JSON.stringify(lesson, null, 2)}\n`
      try {
        const prev = await readLessonFile(path), parsed = parseSharedLessonWire(JSON.parse(prev))
        if (!parsed.ok || immutable(parsed.lesson) !== immutable(lesson)) { this.report(`Lesson ${lesson.id} not exported: conflicting existing file`); continue }
        if (prev === text || (parsed.lesson.status === 'retired' && mergeSharedLesson(parsed.lesson, lesson) === parsed.lesson)) {
          if (lesson.status === 'active') await this.options.memory.updatePayload(lesson.id, { shared_once: true })
          exported++; continue
        }
      } catch (e) { if (!isMissingLessonFile(e)) { this.report(`Lesson ${lesson.id} not exported: ${errorMessage(e)}`); continue } }
      signal?.throwIfAborted()
      await atomicLessonWrite(path, text, 0o644); written++; exported++
      if (lesson.status === 'active') await this.options.memory.updatePayload(lesson.id, { shared_once: true })
    }
    return { exported, written }
  }
}

function emptyResult(repo: string | null, enabled: boolean): LessonFolderSyncResult { return { repo, enabled, applied: 0, retired: 0, skipped: [], exported: 0, written: 0 } }
function disabled(): boolean { return process.env.XERXES_LESSON_SYNC === 'off' }
function sensitive(r: MemoryHistoryRecord): boolean { return r.sensitivity === 'confidential' || r.sensitivity === 'restricted' }
function wasShared(r: MemoryHistoryRecord): boolean { return r.payload?.shared_once === true || (parseSharedLessonWire(r.payload?.shared).ok && storedEvidence(r.payload?.evidence)?.kind === 'shared') }
function isRetired(r: MemoryHistoryRecord, now: number): boolean { return r.expiredAt !== undefined || r.reviewStatus === 'rejected' || (r.expiresAt !== undefined && r.expiresAt <= now) }
function ancestry(r: MemoryHistoryRecord): string[] {
  const ids = r.payload?.supersedes
  return [...new Set([...(r.correctionOf ? [r.correctionOf] : []), ...(Array.isArray(ids) ? ids.filter((id): id is string => typeof id === 'string') : [])])]
}
function immutable(w: SharedLessonWire): string { return JSON.stringify([w.id, w.repo, w.cue, w.lesson, w.confidence, w.evidence, [...w.supersedes].sort(), w.origin.host, w.origin.agent_id, w.recorded_at]) }
function matchesRecord(r: MemoryHistoryRecord, w: SharedLessonWire): boolean {
  const frozen = parseSharedLessonWire(r.payload?.shared)
  if (frozen.ok) return immutable(frozen.lesson) === immutable(w)
  const p = r.payload, ev = p ? storedEvidence(p.evidence) : undefined
  if (!p || !ev) return false
  const prov = lessonProvenance(ev)
  return r.id === w.id && p.repo === w.repo && p.cue === w.cue && r.content === w.lesson && p.confidence === w.confidence
    && (prov.slice(0, SHARED_LESSON_LIMITS.evidence) === w.evidence || prov.slice(0, LEGACY_EVIDENCE_CHARS) === w.evidence)
    && r.agentId === w.origin.agent_id && new Date(r.createdAt).toISOString() === w.recorded_at
    && JSON.stringify(ancestry(r).sort()) === JSON.stringify([...w.supersedes].sort())
    && (p.origin_host === undefined || p.origin_host === w.origin.host)
}
function jsonWire(w: SharedLessonWire): JsonObject { return { ...w, origin: { ...w.origin }, supersedes: [...w.supersedes] } }
function scanned(w: SharedLessonWire): boolean { return [w.cue, w.lesson, w.evidence, w.origin.host, w.origin.agent_id, w.retired_reason ?? ''].some(t => scanContextContent(t, 'shared lesson') !== t) }
